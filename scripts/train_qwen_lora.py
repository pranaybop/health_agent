"""
Train a Qwen LoRA adapter from health SFT JSONL examples.

This mirrors the article's three-mode setup:
- default    -> 400 steps, rank 8
- overnight  -> 1200 steps, rank 16
- low_memory -> 400 steps, rank 4

Usage
-----
    python scripts/train_qwen_lora.py --mode default
"""

from __future__ import annotations

import argparse
import inspect
import json
import logging
import sys
from dataclasses import dataclass
from pathlib import Path

import torch
from datasets import load_dataset
from peft import LoraConfig
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

try:
    from trl import SFTConfig, SFTTrainer
except Exception as exc:  # pragma: no cover
    raise ImportError(
        "Could not import SFTTrainer/SFTConfig from trl. "
        "Install/update training dependencies first (see requirements-finetune.txt)."
    ) from exc

try:
    from utils.config import DATA_DIR, MODELS_DIR
except ImportError:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from utils.config import DATA_DIR, MODELS_DIR

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class TrainMode:
    name: str
    max_steps: int
    lora_rank: int
    lora_alpha: int
    batch_size: int
    grad_accum: int


TRAIN_MODES: dict[str, TrainMode] = {
    "default": TrainMode(
        name="default",
        max_steps=400,
        lora_rank=8,
        lora_alpha=16,
        batch_size=1,
        grad_accum=8,
    ),
    "overnight": TrainMode(
        name="overnight",
        max_steps=1200,
        lora_rank=16,
        lora_alpha=32,
        batch_size=1,
        grad_accum=8,
    ),
    "low_memory": TrainMode(
        name="low_memory",
        max_steps=400,
        lora_rank=4,
        lora_alpha=8,
        batch_size=1,
        grad_accum=16,
    ),
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train Qwen LoRA on local health SFT data.")
    parser.add_argument(
        "--dataset-path",
        type=Path,
        default=DATA_DIR / "finetune" / "health_sft.jsonl",
        help="Path to chat-format JSONL training data.",
    )
    parser.add_argument(
        "--base-model",
        default="Qwen/Qwen2.5-3B-Instruct",
        help="Hugging Face base model id.",
    )
    parser.add_argument(
        "--mode",
        choices=("default", "overnight", "low_memory"),
        default="default",
        help="Training mode profile.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=MODELS_DIR / "qwen2_5_3b_health_lora",
        help="Directory to save LoRA adapter.",
    )
    parser.add_argument("--max-seq-length", type=int, default=1024, help="Max token length.")
    parser.add_argument("--learning-rate", type=float, default=2e-4, help="LoRA learning rate.")
    parser.add_argument("--max-steps", type=int, default=0, help="Override mode max steps (0 = mode default).")
    parser.add_argument("--save-steps", type=int, default=100, help="Checkpoint interval steps.")
    parser.add_argument(
        "--resume-from-checkpoint",
        default="",
        help="Checkpoint path to resume from, or 'latest' to auto-pick latest checkpoint in output-dir.",
    )
    return parser.parse_args()


def load_chat_dataset(dataset_path: Path, tokenizer, max_seq_length: int):
    if not dataset_path.exists():
        raise FileNotFoundError(
            f"SFT dataset not found at {dataset_path}. "
            "Run annotate_finetune_examples.py first."
        )

    ds = load_dataset("json", data_files=str(dataset_path), split="train")
    if "messages" not in ds.column_names:
        raise ValueError("Dataset must contain a 'messages' column.")

    def to_text(batch):
        texts = []
        for messages in batch["messages"]:
            text = tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=False,
            )
            texts.append(text)
        return {"text": texts}

    keep_cols = ["messages", "text"]
    remove_cols = [c for c in ds.column_names if c not in keep_cols]
    ds = ds.map(to_text, batched=True, remove_columns=remove_cols)

    # Optional hard truncation for very long prompts.
    def clip_text(batch):
        clipped = []
        for text in batch["text"]:
            toks = tokenizer(text, truncation=True, max_length=max_seq_length)
            clipped.append(tokenizer.decode(toks["input_ids"], skip_special_tokens=False))
        return {"text": clipped}

    ds = ds.map(clip_text, batched=True)
    return ds


def configure_model(base_model: str):
    bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    compute_dtype = torch.bfloat16 if bf16 else torch.float16

    quant_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_use_double_quant=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=compute_dtype,
    )

    tokenizer = AutoTokenizer.from_pretrained(base_model, use_fast=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    model = AutoModelForCausalLM.from_pretrained(
        base_model,
        quantization_config=quant_config,
        device_map="auto",
        trust_remote_code=True,
    )
    model.config.use_cache = False
    return model, tokenizer, bf16


def resolve_resume_checkpoint(resume_arg: str, output_dir: Path) -> str | None:
    raw = (resume_arg or "").strip()
    if not raw:
        return None

    if raw.lower() == "latest":
        checkpoints: list[tuple[int, Path]] = []
        for path in output_dir.glob("checkpoint-*"):
            if not path.is_dir():
                continue
            try:
                step = int(path.name.split("-")[-1])
            except (ValueError, IndexError):
                continue
            checkpoints.append((step, path))

        if not checkpoints:
            raise FileNotFoundError(
                f"No checkpoint-* directories found in {output_dir}. "
                "Run without --resume-from-checkpoint first or pass an explicit checkpoint path."
            )

        checkpoints.sort(key=lambda x: x[0])
        return str(checkpoints[-1][1])

    resume_path = Path(raw)
    if not resume_path.exists():
        raise FileNotFoundError(f"Checkpoint path does not exist: {resume_path}")
    return str(resume_path)


def main() -> None:
    args = parse_args()
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    mode = TRAIN_MODES[args.mode]
    max_steps = args.max_steps if args.max_steps > 0 else mode.max_steps

    logger.info("Loading model/tokenizer: %s", args.base_model)
    model, tokenizer, use_bf16 = configure_model(args.base_model)

    logger.info("Loading chat dataset from %s", args.dataset_path)
    train_ds = load_chat_dataset(args.dataset_path, tokenizer, args.max_seq_length)
    logger.info("Training rows: %d", len(train_ds))

    peft_config = LoraConfig(
        r=mode.lora_rank,
        lora_alpha=mode.lora_alpha,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=[
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ],
    )

    args.output_dir.mkdir(parents=True, exist_ok=True)

    # Keep compatibility across TRL versions where arg names changed.
    sft_config_kwargs = {
        "output_dir": str(args.output_dir),
        "max_steps": max_steps,
        "per_device_train_batch_size": mode.batch_size,
        "gradient_accumulation_steps": mode.grad_accum,
        "learning_rate": args.learning_rate,
        "lr_scheduler_type": "cosine",
        "warmup_ratio": 0.03,
        "logging_steps": 10,
        "save_steps": args.save_steps,
        "save_total_limit": 2,
        "gradient_checkpointing": True,
        "optim": "paged_adamw_8bit",
        "bf16": use_bf16,
        "fp16": not use_bf16,
        "report_to": [],
        "dataset_text_field": "text",
        "max_length": args.max_seq_length,
        "packing": False,
    }
    sft_config_params = set(inspect.signature(SFTConfig.__init__).parameters)
    if "max_length" not in sft_config_params and "max_seq_length" in sft_config_params:
        sft_config_kwargs["max_seq_length"] = sft_config_kwargs.pop("max_length")
    training_args = SFTConfig(**{k: v for k, v in sft_config_kwargs.items() if k in sft_config_params})

    trainer_kwargs = {
        "model": model,
        "args": training_args,
        "train_dataset": train_ds,
        "peft_config": peft_config,
    }
    trainer_params = set(inspect.signature(SFTTrainer.__init__).parameters)
    if "processing_class" in trainer_params:
        trainer_kwargs["processing_class"] = tokenizer
    elif "tokenizer" in trainer_params:
        trainer_kwargs["tokenizer"] = tokenizer

    if "dataset_text_field" in trainer_params:
        trainer_kwargs["dataset_text_field"] = "text"
    if "max_seq_length" in trainer_params:
        trainer_kwargs["max_seq_length"] = args.max_seq_length
    if "packing" in trainer_params:
        trainer_kwargs["packing"] = False

    trainer = SFTTrainer(**trainer_kwargs)

    resume_checkpoint = resolve_resume_checkpoint(args.resume_from_checkpoint, args.output_dir)
    if resume_checkpoint:
        logger.info(
            "Starting training: mode=%s, steps=%d, rank=%d, grad_accum=%d, resume=%s",
            mode.name,
            max_steps,
            mode.lora_rank,
            mode.grad_accum,
            resume_checkpoint,
        )
        trainer.train(resume_from_checkpoint=resume_checkpoint)
    else:
        logger.info(
            "Starting training: mode=%s, steps=%d, rank=%d, grad_accum=%d",
            mode.name,
            max_steps,
            mode.lora_rank,
            mode.grad_accum,
        )
        trainer.train()

    logger.info("Saving LoRA adapter to %s", args.output_dir)
    trainer.model.save_pretrained(str(args.output_dir))
    tokenizer.save_pretrained(str(args.output_dir))

    meta = {
        "base_model": args.base_model,
        "mode": mode.name,
        "max_steps": max_steps,
        "lora_rank": mode.lora_rank,
        "lora_alpha": mode.lora_alpha,
        "batch_size": mode.batch_size,
        "gradient_accumulation_steps": mode.grad_accum,
        "learning_rate": args.learning_rate,
        "max_seq_length": args.max_seq_length,
        "dataset_path": str(args.dataset_path),
    }
    with (args.output_dir / "training_meta.json").open("w", encoding="utf-8") as fh:
        json.dump(meta, fh, indent=2)

    logger.info("Training complete.")


if __name__ == "__main__":
    main()
