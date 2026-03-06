# Health Agent

A local autonomous health assistant that processes Apple Health data, runs ML predictions, generates daily plans via a local LLM, and sends notifications — all running entirely on your machine.

## Architecture

```
export.xml → parse → aggregate → features → predict → LLM plan → notify
```


| Stage     | Script                         | Output                                         |
| --------- | ------------------------------ | ---------------------------------------------- |
| Parse     | `scripts/parse_health_data.py` | `data/raw_*.csv`                               |
| Aggregate | `scripts/aggregate_metrics.py` | `database/health.db`, `data/daily_metrics.csv` |
| Features  | `scripts/build_features.py`    | In-memory DataFrame                            |
| Train     | `scripts/train_models.py`      | `models/*.pkl`                                 |
| Daily run | `scripts/run_health_agent.py`  | Pushover notification + log                    |


## Requirements

- Python 3.11+
- [LM Studio](https://lmstudio.ai/) with Qwen3.5-27B (quantized) loaded
- GPU: RTX 5070 Ti (16 GB VRAM) or equivalent
- [Pushover](https://pushover.net/) account (for notifications)

## Setup

```bash
# 1. Clone and enter the project
cd health_agent

# 2. Create a virtual environment
python3.11 -m venv .venv
source .venv/bin/activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Set Pushover credentials
export PUSHOVER_USER_KEY="your_user_key"
export PUSHOVER_API_TOKEN="your_api_token"

# 5. Place your Apple Health export
#    Export from iPhone: Health app → profile icon → Export All Health Data
#    Unzip and copy export.xml into the data/ directory:
cp /path/to/apple_health_export/export.xml data/export.xml

# 6. Start LM Studio
#    Load Qwen3.5-27B (quantized) and start the local server on port 1234.
#    The agent calls http://localhost:1234/v1/chat/completions.
```

## Usage

### First run (parse + aggregate + train)

```bash
# Parse Apple Health XML (may take a few minutes for large exports)
python scripts/parse_health_data.py

# Aggregate into daily metrics and SQLite
python scripts/aggregate_metrics.py

# Train ML models (requires ≥30 days of data)
python scripts/train_models.py
```

### Daily run (full pipeline)

```bash
python scripts/run_health_agent.py
```

This will:

1. Re-parse export.xml if it has changed (skips otherwise)
2. Aggregate new data into SQLite
3. Compute features (sleep debt, training load, recovery score, etc.)
4. Run weight and fatigue predictions
5. Call the local LLM for a personalized daily plan
6. Send the plan via Pushover
7. Save the plan to `logs/plans/`

### Automate with launchd (macOS)

Create `~/Library/LaunchAgents/com.healthagent.daily.plist`:

```xml
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN"
  "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
    <key>Label</key>
    <string>com.healthagent.daily</string>
    <key>ProgramArguments</key>
    <array>
        <string>/path/to/health_agent/.venv/bin/python</string>
        <string>/path/to/health_agent/scripts/run_health_agent.py</string>
    </array>
    <key>StartCalendarInterval</key>
    <dict>
        <key>Hour</key>
        <integer>7</integer>
        <key>Minute</key>
        <integer>0</integer>
    </dict>
    <key>EnvironmentVariables</key>
    <dict>
        <key>PUSHOVER_USER_KEY</key>
        <string>YOUR_KEY</string>
        <key>PUSHOVER_API_TOKEN</key>
        <string>YOUR_TOKEN</string>
    </dict>
    <key>StandardOutPath</key>
    <string>/path/to/health_agent/logs/launchd_out.log</string>
    <key>StandardErrorPath</key>
    <string>/path/to/health_agent/logs/launchd_err.log</string>
</dict>
</plist>
```

Load it:

```bash
launchctl load ~/Library/LaunchAgents/com.healthagent.daily.plist
```

## Project Structure

```
health_agent/
├── data/                        # export.xml goes here; CSVs generated
├── database/                    # SQLite database
├── models/                      # Trained .pkl model files
├── logs/                        # Daily logs and saved plans
├── scripts/
│   ├── parse_health_data.py     # Streaming XML parser
│   ├── aggregate_metrics.py     # Daily aggregation + SQLite
│   ├── build_features.py        # Derived features
│   ├── train_models.py          # ML model training
│   └── run_health_agent.py      # Daily orchestrator
├── agent/
│   ├── qwen_interface.py        # LM Studio API client
│   └── planner_prompt.py        # Prompt construction
├── notifications/
│   └── pushover.py              # Pushover notifications
├── utils/
│   └── config.py                # Configuration
├── requirements.txt
└── README.md
```

## Metrics Tracked


| Metric           | Source                      | Unit    |
| ---------------- | --------------------------- | ------- |
| Weight           | Body Mass records           | lb      |
| Sleep            | Sleep Analysis records      | hours   |
| Steps            | Step Count records          | count   |
| Resting HR       | Resting Heart Rate          | bpm     |
| HRV              | Heart Rate Variability SDNN | ms      |
| Active Calories  | Active Energy Burned        | kcal    |
| Running Distance | Walking + Running Distance  | miles   |
| Workout Minutes  | Workout records             | minutes |


## Derived Features


| Feature            | Description                                             |
| ------------------ | ------------------------------------------------------- |
| `sleep_debt`       | Rolling 7-day accumulated sleep deficit vs. 8h target   |
| `avg_7d_steps`     | 7-day rolling average of daily steps                    |
| `weight_trend_28d` | 28-day linear regression slope (lb/day)                 |
| `training_load`    | Exponentially weighted training stress                  |
| `recovery_score`   | Composite 0–1 score from sleep, HRV, RHR, training load |


## Configuration

Edit `utils/config.py` to customize:

- LLM endpoint URL and model name
- Recovery score weights
- Rolling window sizes
- Training thresholds
- User goal

User biometric data (height, age, weight) is automatically extracted from the Apple Health export — no manual configuration needed.

## LLM Fine-Tuning (Article-Style 2-Phase Flow)

This repo now supports the same pattern described in the referenced article:

1. **Phase 1 (Raw examples)**: question + SQL + returned rows + cross-metric context + baseline answer
2. **Phase 2 (Gold annotation)**: one-time high-quality annotation to create SFT chat data
3. **LoRA training**: fast adapter training in `default`, `overnight`, or `low_memory` mode

### Install Training Dependencies

```bash
# Install base deps first
pip install -r requirements.txt

# Install fine-tune deps
pip install -r requirements-finetune.txt

# Install CUDA PyTorch (example for CUDA 12.1)
pip install --index-url https://download.pytorch.org/whl/cu121 torch torchvision torchaudio
```

### Phase 0: Build Local Health Database

```bash
python scripts/parse_health_data.py
python scripts/aggregate_metrics.py
```

### Phase 1: Generate Raw Fine-Tune Examples

```bash
python scripts/generate_raw_finetune_examples.py \
  --max-examples 270 \
  --baseline-provider heuristic
```

Output: `data/finetune/raw_examples.jsonl`

### Phase 2: Annotate and Build SFT Dataset

Template (fully local fallback):

```bash
python scripts/annotate_finetune_examples.py --provider template
```

One-time cloud annotation (closest to article flow):

```bash
# Windows PowerShell
$env:ANTHROPIC_API_KEY="your_key"
python scripts/annotate_finetune_examples.py \
  --provider anthropic \
  --anthropic-model claude-sonnet-4-5
```

Output:

- `data/finetune/annotated_examples.jsonl`
- `data/finetune/health_sft.jsonl`

### Train Qwen LoRA Adapter

Default mode (quick validation):

```bash
python scripts/train_qwen_lora.py --mode default
```

Overnight mode (best quality):

```bash
python scripts/train_qwen_lora.py --mode overnight
```

Low-memory mode:

```bash
python scripts/train_qwen_lora.py --mode low_memory
```

Adapter output directory:

- `models/qwen2_5_3b_health_lora/`

### Training Modes

- `default`: 400 steps, LoRA rank 8
- `overnight`: 1200 steps, LoRA rank 16
- `low_memory`: 400 steps, LoRA rank 4 (higher gradient accumulation)

