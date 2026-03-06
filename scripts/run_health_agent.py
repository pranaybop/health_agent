#!/usr/bin/env python3
"""
Daily health agent orchestrator.

Executes the full pipeline:
  1. Parse Apple Health export.xml (skip if already up-to-date)
  2. Aggregate daily metrics into SQLite
  3. Compute derived features
  4. Run ML prediction models
  5. Call local LLM for a personalized daily plan
  6. Send the plan via Pushover notification

Designed to be invoked each morning by launchd / cron.

Usage
-----
    python scripts/run_health_agent.py
"""

from __future__ import annotations

import logging
import os
import sys
from datetime import date
from pathlib import Path

# Ensure project root is on sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from utils.config import (
    BASE_DIR,
    DATABASE_DIR,
    DATABASE_PATH,
    DAILY_METRICS_CSV,
    DATA_DIR,
    EXPORT_XML_PATH,
    FATIGUE_MODEL_PATH,
    MODELS_DIR,
    RAW_RECORDS_CSV,
    WEIGHT_MODEL_PATH,
    load_user_profile,
)


# ──────────────────────────────────────────────
# Logging setup
# ──────────────────────────────────────────────

def setup_logging() -> logging.Logger:
    """Configure root logger to stdout and a daily log file."""
    log_dir = BASE_DIR / "logs"
    log_dir.mkdir(exist_ok=True)
    log_file = log_dir / f"agent_{date.today().isoformat()}.log"

    fmt = "%(asctime)s [%(levelname)s] %(name)s: %(message)s"
    logging.basicConfig(
        level=logging.INFO,
        format=fmt,
        handlers=[
            logging.StreamHandler(sys.stdout),
            logging.FileHandler(log_file, encoding="utf-8"),
        ],
    )
    return logging.getLogger("health_agent")


# ──────────────────────────────────────────────
# Directory setup
# ──────────────────────────────────────────────

def ensure_directories() -> None:
    """Create required directories if they don't exist."""
    for d in [DATA_DIR, DATABASE_DIR, MODELS_DIR]:
        d.mkdir(parents=True, exist_ok=True)


# ──────────────────────────────────────────────
# Step 1: Parse
# ──────────────────────────────────────────────

def step_parse(logger: logging.Logger) -> bool:
    """Parse export.xml into raw CSVs.

    Skips re-parsing if the raw CSV is newer than the XML file
    (the XML doesn't change unless the user re-exports from Health).
    """
    if not EXPORT_XML_PATH.exists():
        logger.error("export.xml not found at %s", EXPORT_XML_PATH)
        return False

    # Skip if raw CSV exists and is newer than export.xml
    if RAW_RECORDS_CSV.exists():
        xml_mtime = os.path.getmtime(EXPORT_XML_PATH)
        csv_mtime = os.path.getmtime(RAW_RECORDS_CSV)
        if csv_mtime > xml_mtime:
            logger.info("Raw CSVs are up-to-date; skipping XML parse.")
            return True

    logger.info("Parsing export.xml...")
    from scripts.parse_health_data import parse_health_export
    try:
        counts = parse_health_export(EXPORT_XML_PATH)
        logger.info(
            "Parsed %d records, %d workouts, %d activity summaries.",
            counts["records"], counts["workouts"], counts["activities"],
        )
        return True
    except Exception as exc:
        logger.error("Parse failed: %s", exc, exc_info=True)
        return False


# ──────────────────────────────────────────────
# Step 2: Aggregate
# ──────────────────────────────────────────────

def step_aggregate(logger: logging.Logger) -> bool:
    """Aggregate raw CSVs into SQLite and daily_metrics.csv."""
    logger.info("Aggregating daily metrics...")
    from scripts.aggregate_metrics import run_aggregation
    try:
        df = run_aggregation()
        logger.info("Aggregated %d daily rows.", len(df))
        return True
    except Exception as exc:
        logger.error("Aggregation failed: %s", exc, exc_info=True)
        return False


# ──────────────────────────────────────────────
# Step 3: Build features
# ──────────────────────────────────────────────

def step_build_features(logger: logging.Logger):
    """Compute derived features. Returns the feature DataFrame or None."""
    logger.info("Building features...")
    from scripts.build_features import build_feature_dataframe
    try:
        features_df = build_feature_dataframe(DATABASE_PATH)
        if features_df.empty:
            logger.error("Feature DataFrame is empty.")
            return None
        logger.info("Feature DataFrame: %d rows.", len(features_df))
        return features_df
    except Exception as exc:
        logger.error("Feature build failed: %s", exc, exc_info=True)
        return None


# ──────────────────────────────────────────────
# Step 4: Predict
# ──────────────────────────────────────────────

def step_predict(features_df, logger: logging.Logger) -> dict:
    """Load models and generate predictions for the most recent day.

    Returns dict with ``predicted_weight_7d`` and ``fatigue_risk_score``
    (None if models are unavailable).
    """
    from scripts.train_models import FATIGUE_FEATURES, WEIGHT_FEATURES, load_model

    predictions = {"predicted_weight_7d": None, "fatigue_risk_score": None}
    latest = features_df.iloc[[-1]]

    # Weight model
    try:
        weight_model = load_model(WEIGHT_MODEL_PATH)
        X = latest[WEIGHT_FEATURES].fillna(0)
        predictions["predicted_weight_7d"] = float(weight_model.predict(X)[0])
        logger.info("Predicted weight (7d): %.1f lb", predictions["predicted_weight_7d"])
    except FileNotFoundError:
        logger.warning("Weight model not found at %s. Run train_models.py.", WEIGHT_MODEL_PATH)
    except Exception as exc:
        logger.error("Weight prediction failed: %s", exc)

    # Fatigue model
    try:
        fatigue_model = load_model(FATIGUE_MODEL_PATH)
        X = latest[FATIGUE_FEATURES].fillna(0)
        raw_score = float(fatigue_model.predict(X)[0])
        predictions["fatigue_risk_score"] = max(0.0, min(1.0, raw_score))
        logger.info("Fatigue risk score: %.2f", predictions["fatigue_risk_score"])
    except FileNotFoundError:
        logger.warning("Fatigue model not found at %s. Run train_models.py.", FATIGUE_MODEL_PATH)
    except Exception as exc:
        logger.error("Fatigue prediction failed: %s", exc)

    return predictions


# ──────────────────────────────────────────────
# Step 5: LLM plan
# ──────────────────────────────────────────────

def step_plan(
    today_metrics: dict,
    trends: dict,
    predictions: dict,
    logger: logging.Logger,
) -> str | None:
    """Build prompt, call LLM, return the generated plan text (or None)."""
    from agent.qwen_interface import call_llm, check_llm_availability
    from agent.planner_prompt import build_system_prompt, build_user_prompt

    if not check_llm_availability():
        logger.warning("LM Studio is not reachable.")
        return None

    user_profile = load_user_profile()

    system_prompt = build_system_prompt()
    user_prompt = build_user_prompt(today_metrics, trends, predictions, user_profile)

    logger.info("Calling LLM for daily plan...")
    try:
        plan = call_llm(system_prompt, user_prompt)
        return plan
    except (ConnectionError, TimeoutError, RuntimeError) as exc:
        logger.error("LLM call failed: %s", exc)
        return None


# ──────────────────────────────────────────────
# Step 6: Notify
# ──────────────────────────────────────────────

def step_notify(plan: str, logger: logging.Logger) -> None:
    """Send the plan via Pushover. Logs but does not raise on failure."""
    from notifications.pushover import send_notification
    success = send_notification(plan)
    if success:
        logger.info("Notification sent successfully.")
    else:
        logger.warning("Notification delivery failed; see logs above.")


# ──────────────────────────────────────────────
# Fallback plan
# ──────────────────────────────────────────────

def _build_fallback_plan(today_metrics: dict, predictions: dict) -> str:
    """Plain-text fallback when the LLM is unavailable."""
    lines = [
        f"Health Summary — {today_metrics.get('date', date.today())}",
        "",
        f"Recovery Score: {today_metrics.get('recovery_score', 'N/A')}",
        f"Sleep:          {today_metrics.get('sleep_hours', 'N/A')} h",
        f"HRV:            {today_metrics.get('hrv', 'N/A')} ms",
        f"Resting HR:     {today_metrics.get('resting_hr', 'N/A')} bpm",
        f"Steps:          {today_metrics.get('steps', 'N/A')}",
        f"Weight:         {today_metrics.get('weight_lb', 'N/A')} lb",
    ]
    if predictions.get("fatigue_risk_score") is not None:
        lines.append(f"Fatigue Risk:   {predictions['fatigue_risk_score']:.2f}")
    if predictions.get("predicted_weight_7d") is not None:
        lines.append(f"Weight (7d):    {predictions['predicted_weight_7d']:.1f} lb")
    lines.append("")
    lines.append("(LLM unavailable — raw metrics only)")
    return "\n".join(lines)


# ──────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────

def main() -> None:
    """Execute the full health agent pipeline."""
    logger = setup_logging()
    logger.info("=" * 50)
    logger.info("Health Agent Starting — %s", date.today())
    logger.info("=" * 50)

    # 1. Directories
    ensure_directories()

    # 2. Parse
    if not step_parse(logger):
        logger.error("Parse step failed. Aborting.")
        sys.exit(1)

    # 3. Aggregate
    if not step_aggregate(logger):
        logger.error("Aggregate step failed. Aborting.")
        sys.exit(1)

    # 4. Build features
    features_df = step_build_features(logger)
    if features_df is None or features_df.empty:
        logger.error("Feature build step failed. Aborting.")
        sys.exit(1)

    # 5. Extract today's data
    today_row = features_df.iloc[-1]
    today_metrics = {
        "date": str(today_row["date"].date()) if hasattr(today_row["date"], "date") else str(today_row["date"]),
        "weight_lb": today_row.get("weight_lb"),
        "sleep_hours": today_row.get("sleep_hours"),
        "steps": today_row.get("steps"),
        "resting_hr": today_row.get("resting_hr"),
        "hrv": today_row.get("hrv"),
        "active_calories": today_row.get("active_calories"),
        "running_distance": today_row.get("running_distance"),
        "workout_minutes": today_row.get("workout_minutes"),
        "recovery_score": today_row.get("recovery_score"),
    }
    trends = {
        "sleep_debt": today_row.get("sleep_debt"),
        "avg_7d_steps": today_row.get("avg_7d_steps"),
        "weight_trend_28d": today_row.get("weight_trend_28d"),
        "training_load": today_row.get("training_load"),
    }

    # 6. Predictions
    predictions = step_predict(features_df, logger)

    # 7. LLM plan
    plan = step_plan(today_metrics, trends, predictions, logger)
    if plan is None:
        logger.warning("Using fallback plan (LLM unavailable).")
        plan = _build_fallback_plan(today_metrics, predictions)

    logger.info("Generated plan:\n%s", plan)

    # 8. Notify
    step_notify(plan, logger)

    # 9. Save plan to file
    plans_dir = BASE_DIR / "logs" / "plans"
    plans_dir.mkdir(parents=True, exist_ok=True)
    plan_file = plans_dir / f"plan_{date.today().isoformat()}.txt"
    plan_file.write_text(plan, encoding="utf-8")
    logger.info("Plan saved to %s", plan_file)

    logger.info("=" * 50)
    logger.info("Health Agent Complete")
    logger.info("=" * 50)


if __name__ == "__main__":
    main()
