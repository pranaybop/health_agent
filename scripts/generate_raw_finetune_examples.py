"""
Phase 1: generate raw fine-tuning examples from local health SQLite data.

This follows the same pattern as the referenced article:
- natural-language health question
- SQL query used for retrieval
- rows returned from SQLite
- cross-metric context rows
- baseline answer (heuristic or local LM Studio model)

Usage
-----
    python scripts/generate_raw_finetune_examples.py
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import sqlite3
import sys
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

try:
    from agent.qwen_interface import call_llm, check_llm_availability
    from utils.config import DATABASE_PATH, DATA_DIR
except ImportError:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from agent.qwen_interface import call_llm, check_llm_availability
    from utils.config import DATABASE_PATH, DATA_DIR

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class QuestionSpec:
    """Question template + SQL retrieval recipe."""

    spec_id: str
    templates: tuple[str, ...]
    primary_sql: str
    context_keys: tuple[str, ...]


CONTEXT_SQL: dict[str, str] = {
    "sleep_hrv_rhr_7d": """
        SELECT date, sleep_hours, hrv, resting_hr
        FROM daily_health_metrics
        WHERE date <= ?
        ORDER BY date DESC
        LIMIT 7
    """,
    "training_context_7d": """
        SELECT date, workout_minutes, active_calories, running_distance, sleep_hours, hrv, resting_hr
        FROM daily_health_metrics
        WHERE date <= ?
        ORDER BY date DESC
        LIMIT 7
    """,
    "activity_context_14d": """
        SELECT date, steps, active_calories, workout_minutes
        FROM daily_health_metrics
        WHERE date <= ?
        ORDER BY date DESC
        LIMIT 14
    """,
    "weight_context_14d": """
        SELECT date, weight_lb, sleep_hours, active_calories, steps
        FROM daily_health_metrics
        WHERE date <= ?
        ORDER BY date DESC
        LIMIT 14
    """,
}


QUESTION_SPECS: tuple[QuestionSpec, ...] = (
    QuestionSpec(
        spec_id="sleep_week",
        templates=(
            "How did my sleep look over the 7 days ending {anchor_date}?",
            "Was my sleep quality improving in the week up to {anchor_date}?",
            "Give me a sleep summary for the last week through {anchor_date}.",
        ),
        primary_sql="""
            SELECT date, sleep_hours
            FROM daily_health_metrics
            WHERE date <= ? AND sleep_hours IS NOT NULL
            ORDER BY date DESC
            LIMIT 7
        """,
        context_keys=("sleep_hrv_rhr_7d",),
    ),
    QuestionSpec(
        spec_id="hrv_week",
        templates=(
            "How was my HRV this week ending {anchor_date}?",
            "Is my HRV trend positive over the last 7 days through {anchor_date}?",
            "Summarize my weekly HRV pattern up to {anchor_date}.",
        ),
        primary_sql="""
            SELECT date, hrv
            FROM daily_health_metrics
            WHERE date <= ? AND hrv IS NOT NULL
            ORDER BY date DESC
            LIMIT 7
        """,
        context_keys=("sleep_hrv_rhr_7d",),
    ),
    QuestionSpec(
        spec_id="resting_hr_week",
        templates=(
            "How did my resting heart rate trend over the last week ending {anchor_date}?",
            "Is my resting HR elevated this week up to {anchor_date}?",
            "Give me a weekly resting-HR summary through {anchor_date}.",
        ),
        primary_sql="""
            SELECT date, resting_hr
            FROM daily_health_metrics
            WHERE date <= ? AND resting_hr IS NOT NULL
            ORDER BY date DESC
            LIMIT 7
        """,
        context_keys=("sleep_hrv_rhr_7d",),
    ),
    QuestionSpec(
        spec_id="weight_2week",
        templates=(
            "What was my weight trend over the 14 days ending {anchor_date}?",
            "Am I moving in the right weight direction by {anchor_date}?",
            "Summarize my two-week weight pattern through {anchor_date}.",
        ),
        primary_sql="""
            SELECT date, weight_lb
            FROM daily_health_metrics
            WHERE date <= ? AND weight_lb IS NOT NULL
            ORDER BY date DESC
            LIMIT 14
        """,
        context_keys=("weight_context_14d",),
    ),
    QuestionSpec(
        spec_id="steps_week",
        templates=(
            "How consistent were my steps in the 7 days ending {anchor_date}?",
            "Did my step count drop this week through {anchor_date}?",
            "Give me a weekly steps summary up to {anchor_date}.",
        ),
        primary_sql="""
            SELECT date, steps
            FROM daily_health_metrics
            WHERE date <= ? AND steps IS NOT NULL
            ORDER BY date DESC
            LIMIT 7
        """,
        context_keys=("activity_context_14d",),
    ),
    QuestionSpec(
        spec_id="workout_load_week",
        templates=(
            "How heavy was my training load over the last week ending {anchor_date}?",
            "Did I train too hard this week through {anchor_date}?",
            "Summarize workout load and recovery for the week ending {anchor_date}.",
        ),
        primary_sql="""
            SELECT date, workout_minutes, active_calories, running_distance
            FROM daily_health_metrics
            WHERE date <= ?
            ORDER BY date DESC
            LIMIT 7
        """,
        context_keys=("training_context_7d", "sleep_hrv_rhr_7d"),
    ),
    QuestionSpec(
        spec_id="recovery_readiness",
        templates=(
            "Based on recent metrics through {anchor_date}, am I recovered enough for a hard workout?",
            "Do my last 7 days through {anchor_date} suggest high fatigue risk?",
            "Should I push or deload based on my recent data ending {anchor_date}?",
        ),
        primary_sql="""
            SELECT date, sleep_hours, hrv, resting_hr, workout_minutes, active_calories
            FROM daily_health_metrics
            WHERE date <= ?
            ORDER BY date DESC
            LIMIT 7
        """,
        context_keys=("training_context_7d", "sleep_hrv_rhr_7d"),
    ),
    QuestionSpec(
        spec_id="running_volume_week",
        templates=(
            "How did my running volume change over the last week ending {anchor_date}?",
            "Was my running distance sustainable this week through {anchor_date}?",
            "Summarize my recent running distance trend up to {anchor_date}.",
        ),
        primary_sql="""
            SELECT date, running_distance, workout_minutes
            FROM daily_health_metrics
            WHERE date <= ?
            ORDER BY date DESC
            LIMIT 7
        """,
        context_keys=("training_context_7d",),
    ),
    QuestionSpec(
        spec_id="metabolic_activity",
        templates=(
            "How active was I metabolically over the 7 days ending {anchor_date}?",
            "Were my calories and movement aligned this week through {anchor_date}?",
            "Give me a weekly activity-burn summary up to {anchor_date}.",
        ),
        primary_sql="""
            SELECT date, active_calories, steps, workout_minutes
            FROM daily_health_metrics
            WHERE date <= ?
            ORDER BY date DESC
            LIMIT 7
        """,
        context_keys=("activity_context_14d",),
    ),
    QuestionSpec(
        spec_id="cross_metric_signal",
        templates=(
            "Do my recent sleep, HRV, and resting HR signals agree with each other by {anchor_date}?",
            "What do the last 7 days through {anchor_date} suggest about my recovery trend?",
            "Summarize cross-metric recovery signals ending {anchor_date}.",
        ),
        primary_sql="""
            SELECT date, sleep_hours, hrv, resting_hr, workout_minutes
            FROM daily_health_metrics
            WHERE date <= ?
            ORDER BY date DESC
            LIMIT 7
        """,
        context_keys=("sleep_hrv_rhr_7d", "training_context_7d"),
    ),
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate raw fine-tuning examples from health data.")
    parser.add_argument("--db-path", type=Path, default=DATABASE_PATH, help="Path to SQLite database.")
    parser.add_argument(
        "--output-path",
        type=Path,
        default=DATA_DIR / "finetune" / "raw_examples.jsonl",
        help="Output JSONL path for raw examples.",
    )
    parser.add_argument("--max-examples", type=int, default=270, help="Total examples target.")
    parser.add_argument("--min-history-days", type=int, default=35, help="Skip earliest dates with limited context.")
    parser.add_argument(
        "--baseline-provider",
        choices=("heuristic", "lmstudio", "none"),
        default="heuristic",
        help="How to generate baseline answers.",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed for template selection.")
    return parser.parse_args()


def fetch_rows(conn: sqlite3.Connection, sql: str, params: tuple[Any, ...]) -> list[dict[str, Any]]:
    """Execute SQL and return rows as dictionaries."""
    cur = conn.execute(sql, params)
    columns = [desc[0] for desc in cur.description]
    out = []
    for row in cur.fetchall():
        out.append({col: row[idx] for idx, col in enumerate(columns)})
    return out


def load_anchor_dates(conn: sqlite3.Connection, min_history_days: int) -> list[str]:
    """Get anchor dates while preserving history for rolling questions."""
    rows = fetch_rows(
        conn,
        """
        SELECT date
        FROM daily_health_metrics
        ORDER BY date ASC
        """,
        (),
    )
    dates = [r["date"] for r in rows]
    if len(dates) <= min_history_days:
        return []
    return dates[min_history_days:]


def stable_template_choice(templates: tuple[str, ...], seed: int, key: str) -> str:
    """Deterministically select one template for a given key."""
    digest = hashlib.sha256(f"{seed}:{key}".encode("utf-8")).hexdigest()
    idx = int(digest[:8], 16) % len(templates)
    return templates[idx]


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


def build_heuristic_baseline(
    question: str,
    primary_rows: list[dict[str, Any]],
    context: dict[str, list[dict[str, Any]]],
) -> str:
    """Lightweight baseline answer used for phase-1 capture."""
    if not primary_rows:
        return (
            "I do not have enough records for this window yet. "
            "Collect a few more days of data and re-run."
        )

    all_rows: list[dict[str, Any]] = list(primary_rows)
    for rows in context.values():
        all_rows.extend(rows)

    snippets: list[str] = []
    stats_map = {
        "sleep_hours": "sleep",
        "hrv": "HRV",
        "resting_hr": "resting HR",
        "steps": "steps",
        "workout_minutes": "workout minutes",
        "active_calories": "active calories",
        "running_distance": "running distance",
        "weight_lb": "weight",
    }

    for key, label in stats_map.items():
        stats = _column_stats(all_rows, key)
        if not stats:
            continue
        avg, latest, oldest = stats
        trend = latest - oldest
        snippets.append(f"{label} avg={avg:.1f}, change={trend:+.1f}")

    recommendation = "Maintain your current plan."
    sleep_stats = _column_stats(all_rows, "sleep_hours")
    hrv_stats = _column_stats(all_rows, "hrv")
    rhr_stats = _column_stats(all_rows, "resting_hr")

    if sleep_stats and sleep_stats[0] < 7.0:
        recommendation = "Prioritize sleep consistency over the next 48 hours."
    if hrv_stats and rhr_stats and (hrv_stats[1] < hrv_stats[2]) and (rhr_stats[1] > rhr_stats[2]):
        recommendation = "Recovery looks strained; reduce workout intensity for 1-2 days."

    joined = "; ".join(snippets[:4])
    return f"{question} Summary: {joined}. Recommendation: {recommendation}"


def build_lmstudio_baseline(
    question: str,
    primary_rows: list[dict[str, Any]],
    context: dict[str, list[dict[str, Any]]],
) -> str:
    """Baseline answer using local LM Studio model."""
    system_prompt = (
        "You are a baseline health assistant. "
        "Use only the provided table rows. "
        "Keep your answer concise (<=120 words)."
    )
    user_prompt = (
        f"Question: {question}\n\n"
        f"Primary rows:\n{json.dumps(primary_rows, ensure_ascii=True)}\n\n"
        f"Context rows:\n{json.dumps(context, ensure_ascii=True)}\n"
    )
    return call_llm(
        system_prompt=system_prompt,
        user_prompt=user_prompt,
        max_tokens=220,
        temperature=0.2,
    ).strip()


def generate_baseline_answer(
    provider: str,
    question: str,
    primary_rows: list[dict[str, Any]],
    context: dict[str, list[dict[str, Any]]],
) -> str:
    """Select baseline answer provider with safe fallback."""
    if provider == "none":
        return ""

    if provider == "lmstudio":
        if not check_llm_availability():
            logger.warning("LM Studio not reachable. Falling back to heuristic baseline.")
            return build_heuristic_baseline(question, primary_rows, context)
        try:
            return build_lmstudio_baseline(question, primary_rows, context)
        except Exception as exc:
            logger.warning("LM Studio baseline failed: %s; falling back to heuristic.", exc)
            return build_heuristic_baseline(question, primary_rows, context)

    return build_heuristic_baseline(question, primary_rows, context)


def load_existing_ids(output_path: Path) -> set[str]:
    """Read existing JSONL file and return example IDs for resumable writes."""
    if not output_path.exists():
        return set()

    existing_ids: set[str] = set()
    with output_path.open("r", encoding="utf-8") as fh:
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
                existing_ids.add(item_id)
    return existing_ids


def main() -> None:
    args = parse_args()
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    if not args.db_path.exists():
        raise FileNotFoundError(
            f"Database not found at {args.db_path}. "
            "Run parse_health_data.py and aggregate_metrics.py first."
        )

    args.output_path.parent.mkdir(parents=True, exist_ok=True)
    existing_ids = load_existing_ids(args.output_path)
    logger.info("Loaded %d existing examples from %s", len(existing_ids), args.output_path)

    conn = sqlite3.connect(str(args.db_path))
    try:
        anchor_dates = load_anchor_dates(conn, min_history_days=args.min_history_days)
        if not anchor_dates:
            logger.warning("No eligible anchor dates. Add more data and retry.")
            return

        # Deterministic pass over anchors/specs ensures resumable generation.
        generated = 0
        with args.output_path.open("a", encoding="utf-8") as out_fh:
            for anchor_date in anchor_dates:
                for spec in QUESTION_SPECS:
                    if len(existing_ids) + generated >= args.max_examples:
                        logger.info("Reached max_examples=%d", args.max_examples)
                        return

                    example_id = f"{spec.spec_id}:{anchor_date}"
                    if example_id in existing_ids:
                        continue

                    template = stable_template_choice(spec.templates, args.seed, example_id)
                    question = template.format(anchor_date=anchor_date)

                    primary_rows = fetch_rows(conn, spec.primary_sql, (anchor_date,))
                    context_rows = {
                        key: fetch_rows(conn, CONTEXT_SQL[key], (anchor_date,))
                        for key in spec.context_keys
                    }

                    baseline_answer = generate_baseline_answer(
                        args.baseline_provider,
                        question,
                        primary_rows,
                        context_rows,
                    )

                    example = {
                        "id": example_id,
                        "anchor_date": anchor_date,
                        "question_type": spec.spec_id,
                        "question": question,
                        "primary_sql": " ".join(spec.primary_sql.split()),
                        "primary_rows": primary_rows,
                        "context_sql": {
                            key: " ".join(CONTEXT_SQL[key].split()) for key in spec.context_keys
                        },
                        "context_rows": context_rows,
                        "baseline_answer": baseline_answer,
                        "created_at": datetime.now(UTC).isoformat(),
                    }

                    out_fh.write(json.dumps(example, ensure_ascii=True) + "\n")
                    generated += 1

                    if generated % 25 == 0:
                        logger.info("Generated %d new examples...", generated)

        logger.info("Done. Generated %d new raw examples at %s", generated, args.output_path)
    finally:
        conn.close()


if __name__ == "__main__":
    main()
