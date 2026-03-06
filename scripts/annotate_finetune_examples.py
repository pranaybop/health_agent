"""
Phase 2: annotate raw examples with gold answers and build SFT dataset.

Input:  data/finetune/raw_examples.jsonl
Output: data/finetune/annotated_examples.jsonl
        data/finetune/health_sft.jsonl

Providers:
- anthropic (one-time cloud annotation, article-style)
- lmstudio  (local annotation)
- template  (deterministic fallback)
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import requests

try:
    from agent.qwen_interface import call_llm, check_llm_availability
    from utils.config import DATA_DIR
except ImportError:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from agent.qwen_interface import call_llm, check_llm_availability
    from utils.config import DATA_DIR

logger = logging.getLogger(__name__)


SYSTEM_PROMPT = (
    "You are an evidence-based personal health coach. "
    "Write concise answers using ONLY the provided rows. "
    "Use this exact 3-part structure with headings: "
    "1) What the data shows "
    "2) What it means "
    "3) One actionable suggestion. "
    "Do not invent values."
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Annotate raw examples and produce SFT data.")
    parser.add_argument(
        "--input-path",
        type=Path,
        default=DATA_DIR / "finetune" / "raw_examples.jsonl",
        help="Raw examples JSONL path.",
    )
    parser.add_argument(
        "--annotated-output-path",
        type=Path,
        default=DATA_DIR / "finetune" / "annotated_examples.jsonl",
        help="Annotated JSONL path.",
    )
    parser.add_argument(
        "--sft-output-path",
        type=Path,
        default=DATA_DIR / "finetune" / "health_sft.jsonl",
        help="Final chat-format SFT JSONL path.",
    )
    parser.add_argument(
        "--provider",
        choices=("anthropic", "lmstudio", "template"),
        default="template",
        help="Provider used for gold-answer annotation.",
    )
    parser.add_argument(
        "--anthropic-model",
        default="claude-sonnet-4-5",
        help="Anthropic model id when provider=anthropic.",
    )
    parser.add_argument("--max-new", type=int, default=0, help="Stop after N new annotations (0 = no limit).")
    return parser.parse_args()


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    if not path.exists():
        return out
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            out.append(json.loads(line))
    return out


def load_existing_ids(path: Path) -> set[str]:
    ids: set[str] = set()
    if not path.exists():
        return ids
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                item = json.loads(line)
            except json.JSONDecodeError:
                continue
            item_id = item.get("id")
            if isinstance(item_id, str):
                ids.add(item_id)
    return ids


def compact_rows(rows: list[dict[str, Any]], max_rows: int = 10) -> list[dict[str, Any]]:
    """Keep prompts small and deterministic."""
    return rows[:max_rows]


def build_user_prompt(example: dict[str, Any]) -> str:
    return (
        "Question:\n"
        f"{example['question']}\n\n"
        "Primary SQL:\n"
        f"{example['primary_sql']}\n\n"
        "Primary rows:\n"
        f"{json.dumps(compact_rows(example.get('primary_rows', [])), ensure_ascii=True)}\n\n"
        "Context rows:\n"
        f"{json.dumps(example.get('context_rows', {}), ensure_ascii=True)}\n\n"
        "Write a response with the exact three headings requested."
    )


def _column_stats(rows: list[dict[str, Any]], key: str) -> tuple[float, float, float] | None:
    vals = []
    for row in rows:
        value = row.get(key)
        if isinstance(value, (int, float)):
            vals.append(float(value))
    if not vals:
        return None
    arr = np.array(vals, dtype=float)
    return float(np.nanmean(arr)), float(arr[-1]), float(arr[0])


def template_answer(example: dict[str, Any]) -> str:
    """Deterministic fallback when no model provider is configured."""
    primary_rows = example.get("primary_rows", [])
    context_rows = example.get("context_rows", {})

    flat_rows: list[dict[str, Any]] = []
    flat_rows.extend(primary_rows)
    for rows in context_rows.values():
        if isinstance(rows, list):
            flat_rows.extend(rows)

    metrics = []
    for key, label in (
        ("sleep_hours", "Sleep"),
        ("hrv", "HRV"),
        ("resting_hr", "Resting HR"),
        ("steps", "Steps"),
        ("workout_minutes", "Workout minutes"),
        ("active_calories", "Active calories"),
        ("weight_lb", "Weight"),
    ):
        stats = _column_stats(flat_rows, key)
        if not stats:
            continue
        avg, latest, oldest = stats
        delta = latest - oldest
        metrics.append(f"- {label}: avg {avg:.1f}, change {delta:+.1f}")

    if not metrics:
        metrics.append("- Limited data available for this window.")

    rec = "Maintain current training intensity and keep routines consistent."
    sleep_stats = _column_stats(flat_rows, "sleep_hours")
    hrv_stats = _column_stats(flat_rows, "hrv")
    rhr_stats = _column_stats(flat_rows, "resting_hr")

    if sleep_stats and sleep_stats[0] < 7.0:
        rec = "Prioritize sleep for the next 2 nights before adding intensity."
    if hrv_stats and rhr_stats and hrv_stats[1] < hrv_stats[2] and rhr_stats[1] > rhr_stats[2]:
        rec = "Shift to easy or moderate sessions for 24-48 hours and reassess."

    meaning = (
        "Signals appear mixed but usable. Focus on trend direction across sleep, HRV, and resting HR "
        "instead of one-day changes."
    )

    return (
        "What the data shows\n"
        + "\n".join(metrics[:5])
        + "\n\nWhat it means\n"
        + meaning
        + "\n\nOne actionable suggestion\n"
        + rec
    )


def annotate_with_lmstudio(example: dict[str, Any]) -> str:
    if not check_llm_availability():
        raise RuntimeError("LM Studio is not reachable.")

    return call_llm(
        system_prompt=SYSTEM_PROMPT,
        user_prompt=build_user_prompt(example),
        max_tokens=320,
        temperature=0.2,
    ).strip()


def annotate_with_anthropic(example: dict[str, Any], model: str) -> str:
    api_key = os.environ.get("ANTHROPIC_API_KEY")
    if not api_key:
        raise RuntimeError("ANTHROPIC_API_KEY is not set.")

    payload = {
        "model": model,
        "max_tokens": 350,
        "temperature": 0.2,
        "system": SYSTEM_PROMPT,
        "messages": [
            {
                "role": "user",
                "content": build_user_prompt(example),
            }
        ],
    }
    headers = {
        "x-api-key": api_key,
        "anthropic-version": "2023-06-01",
        "content-type": "application/json",
    }

    resp = requests.post(
        "https://api.anthropic.com/v1/messages",
        headers=headers,
        json=payload,
        timeout=120,
    )
    resp.raise_for_status()
    data = resp.json()

    parts = data.get("content", [])
    texts = []
    for part in parts:
        if part.get("type") == "text" and part.get("text"):
            texts.append(part["text"])

    if not texts:
        raise RuntimeError(f"Unexpected Anthropic response: {data}")
    return "\n".join(texts).strip()


def generate_gold_answer(example: dict[str, Any], provider: str, anthropic_model: str) -> str:
    if provider == "anthropic":
        return annotate_with_anthropic(example, anthropic_model)
    if provider == "lmstudio":
        return annotate_with_lmstudio(example)
    return template_answer(example)


def build_sft_record(example: dict[str, Any]) -> dict[str, Any]:
    user_prompt = build_user_prompt(example)
    return {
        "id": example["id"],
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
            {"role": "assistant", "content": example["gold_answer"]},
        ],
    }


def rebuild_sft_dataset(annotated_path: Path, sft_path: Path) -> int:
    records = read_jsonl(annotated_path)
    sft_path.parent.mkdir(parents=True, exist_ok=True)

    written = 0
    with sft_path.open("w", encoding="utf-8") as fh:
        for item in records:
            if not item.get("gold_answer"):
                continue
            sft = build_sft_record(item)
            fh.write(json.dumps(sft, ensure_ascii=True) + "\n")
            written += 1
    return written


def main() -> None:
    args = parse_args()
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    if not args.input_path.exists():
        raise FileNotFoundError(
            f"Raw examples not found at {args.input_path}. "
            "Run generate_raw_finetune_examples.py first."
        )

    raw_examples = read_jsonl(args.input_path)
    if not raw_examples:
        logger.warning("No raw examples found at %s", args.input_path)
        return

    args.annotated_output_path.parent.mkdir(parents=True, exist_ok=True)
    existing_ids = load_existing_ids(args.annotated_output_path)
    logger.info("Loaded %d existing annotations.", len(existing_ids))

    new_count = 0
    with args.annotated_output_path.open("a", encoding="utf-8") as out_fh:
        for example in raw_examples:
            example_id = example.get("id")
            if not isinstance(example_id, str):
                continue
            if example_id in existing_ids:
                continue

            if args.max_new > 0 and new_count >= args.max_new:
                break

            try:
                gold_answer = generate_gold_answer(example, args.provider, args.anthropic_model)
            except Exception as exc:
                logger.warning("Annotation failed for %s: %s. Using template fallback.", example_id, exc)
                gold_answer = template_answer(example)

            annotated = {
                **example,
                "gold_answer": gold_answer,
                "annotation_provider": args.provider,
                "annotated_at": datetime.now(UTC).isoformat(),
            }
            out_fh.write(json.dumps(annotated, ensure_ascii=True) + "\n")
            new_count += 1

            if new_count % 20 == 0:
                logger.info("Annotated %d new examples...", new_count)

    logger.info("Added %d new annotations at %s", new_count, args.annotated_output_path)

    sft_count = rebuild_sft_dataset(args.annotated_output_path, args.sft_output_path)
    logger.info("Rebuilt SFT dataset with %d examples at %s", sft_count, args.sft_output_path)


if __name__ == "__main__":
    main()
