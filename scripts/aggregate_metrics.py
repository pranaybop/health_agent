"""
Aggregate raw parsed health records into daily metrics.

Reads the CSVs produced by ``parse_health_data.py``, applies deduplication
and aggregation logic, and writes the result to both SQLite and a CSV.

Usage
-----
    python scripts/aggregate_metrics.py
"""

from __future__ import annotations

import csv
import logging
import sqlite3
import sys
from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd

try:
    from utils.config import (
        DATABASE_DIR,
        DATABASE_PATH,
        DAILY_METRICS_CSV,
        RAW_ACTIVITY_CSV,
        RAW_RECORDS_CSV,
        RAW_WORKOUTS_CSV,
        USER_INFO_CSV,
    )
except ImportError:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from utils.config import (
        DATABASE_DIR,
        DATABASE_PATH,
        DAILY_METRICS_CSV,
        RAW_ACTIVITY_CSV,
        RAW_RECORDS_CSV,
        RAW_WORKOUTS_CSV,
        USER_INFO_CSV,
    )

logger = logging.getLogger(__name__)


# ──────────────────────────────────────────────
# Date helpers
# ──────────────────────────────────────────────

def _parse_date_col(s: str) -> datetime | None:
    """Parse an Apple Health date string into a tz-aware datetime."""
    if not s or pd.isna(s):
        return None
    try:
        return datetime.strptime(str(s).strip(), "%Y-%m-%d %H:%M:%S %z")
    except ValueError:
        return None


def _to_local_date(dt: datetime | None) -> str | None:
    """Extract the local calendar date (YYYY-MM-DD) from a tz-aware dt."""
    if dt is None:
        return None
    # The offset already reflects the device's local time at recording
    return dt.strftime("%Y-%m-%d")


# ──────────────────────────────────────────────
# Sleep interval merging
# ──────────────────────────────────────────────

def _merge_intervals(intervals: list[tuple[datetime, datetime]]) -> list[tuple[datetime, datetime]]:
    """Merge overlapping (start, end) intervals. Returns sorted, non-overlapping list."""
    if not intervals:
        return []
    sorted_iv = sorted(intervals, key=lambda x: x[0])
    merged = [sorted_iv[0]]
    for start, end in sorted_iv[1:]:
        if start <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))
        else:
            merged.append((start, end))
    return merged


# ──────────────────────────────────────────────
# Loading raw CSVs
# ──────────────────────────────────────────────

def load_raw_records(csv_path: Path = RAW_RECORDS_CSV) -> pd.DataFrame:
    """Load the raw records CSV into a DataFrame."""
    if not csv_path.exists():
        raise FileNotFoundError(f"Raw records CSV not found: {csv_path}")
    df = pd.read_csv(csv_path, dtype={"value": str})
    return df


def load_workouts(csv_path: Path = RAW_WORKOUTS_CSV) -> pd.DataFrame:
    """Load the raw workouts CSV."""
    if not csv_path.exists():
        logger.warning("Workouts CSV not found: %s", csv_path)
        return pd.DataFrame(columns=["workout_type", "start_date", "end_date",
                                      "duration_minutes", "source_name"])
    return pd.read_csv(csv_path)


def load_activity_summaries(csv_path: Path = RAW_ACTIVITY_CSV) -> pd.DataFrame:
    """Load ActivitySummary CSV."""
    if not csv_path.exists():
        logger.warning("Activity summaries CSV not found: %s", csv_path)
        return pd.DataFrame(columns=["date", "active_energy_burned",
                                      "apple_exercise_time"])
    return pd.read_csv(csv_path)


# ──────────────────────────────────────────────
# Per-metric aggregation functions
# ──────────────────────────────────────────────

def aggregate_weight(records: pd.DataFrame) -> pd.DataFrame:
    """Daily median weight (lb)."""
    mask = records["record_type"] == "HKQuantityTypeIdentifierBodyMass"
    df = records.loc[mask].copy()
    if df.empty:
        return pd.DataFrame(columns=["date", "weight_lb"])

    df["value_num"] = pd.to_numeric(df["value"], errors="coerce")
    df["start_dt"] = df["start_date"].apply(_parse_date_col)
    df["date"] = df["start_dt"].apply(_to_local_date)
    df = df.dropna(subset=["date", "value_num"])

    daily = df.groupby("date")["value_num"].median().reset_index()
    daily.columns = ["date", "weight_lb"]
    daily["weight_lb"] = daily["weight_lb"].round(1)
    return daily


def aggregate_sleep(records: pd.DataFrame) -> pd.DataFrame:
    """Total sleep hours per night, attributed to start date.

    Merges overlapping intervals across sources to avoid double-counting.
    """
    mask = records["record_type"] == "HKCategoryTypeIdentifierSleepAnalysis"
    df = records.loc[mask].copy()
    if df.empty:
        return pd.DataFrame(columns=["date", "sleep_hours"])

    df["start_dt"] = df["start_date"].apply(_parse_date_col)
    df["end_dt"] = df["end_date"].apply(_parse_date_col)
    df = df.dropna(subset=["start_dt", "end_dt"])
    df["date"] = df["start_dt"].apply(_to_local_date)

    results = []
    for date_key, group in df.groupby("date"):
        intervals = list(zip(group["start_dt"], group["end_dt"]))
        merged = _merge_intervals(intervals)
        total_hours = sum(
            (end - start).total_seconds() / 3600 for start, end in merged
        )
        results.append({"date": date_key, "sleep_hours": round(total_hours, 2)})

    return pd.DataFrame(results)


def aggregate_steps(
    records: pd.DataFrame,
    activity_summaries: pd.DataFrame,
) -> pd.DataFrame:
    """Daily step count.

    Prefers ActivitySummary data when available. Falls back to record-level
    aggregation with source deduplication (keeps the source with the highest
    daily total).
    """
    # Start with record-level aggregation
    mask = records["record_type"] == "HKQuantityTypeIdentifierStepCount"
    df = records.loc[mask].copy()

    record_steps = pd.DataFrame(columns=["date", "steps"])
    if not df.empty:
        df["value_num"] = pd.to_numeric(df["value"], errors="coerce")
        df["start_dt"] = df["start_date"].apply(_parse_date_col)
        df["date"] = df["start_dt"].apply(_to_local_date)
        df = df.dropna(subset=["date", "value_num"])

        # Source dedup: keep source with the highest daily total
        source_totals = (
            df.groupby(["date", "source_name"])["value_num"]
            .sum()
            .reset_index()
        )
        idx = source_totals.groupby("date")["value_num"].idxmax()
        record_steps = source_totals.loc[idx, ["date", "value_num"]].copy()
        record_steps.columns = ["date", "steps"]
        record_steps["steps"] = record_steps["steps"].astype(int)

    # Note: ActivitySummary doesn't contain steps directly,
    # so we use record-level data for steps
    return record_steps


def aggregate_resting_hr(records: pd.DataFrame) -> pd.DataFrame:
    """Daily mean resting heart rate (bpm)."""
    mask = records["record_type"] == "HKQuantityTypeIdentifierRestingHeartRate"
    df = records.loc[mask].copy()
    if df.empty:
        return pd.DataFrame(columns=["date", "resting_hr"])

    df["value_num"] = pd.to_numeric(df["value"], errors="coerce")
    df["start_dt"] = df["start_date"].apply(_parse_date_col)
    df["date"] = df["start_dt"].apply(_to_local_date)
    df = df.dropna(subset=["date", "value_num"])

    daily = df.groupby("date")["value_num"].mean().reset_index()
    daily.columns = ["date", "resting_hr"]
    daily["resting_hr"] = daily["resting_hr"].round(1)
    return daily


def aggregate_hrv(records: pd.DataFrame) -> pd.DataFrame:
    """Daily mean HRV SDNN (ms)."""
    mask = records["record_type"] == "HKQuantityTypeIdentifierHeartRateVariabilitySDNN"
    df = records.loc[mask].copy()
    if df.empty:
        return pd.DataFrame(columns=["date", "hrv"])

    df["value_num"] = pd.to_numeric(df["value"], errors="coerce")
    df["start_dt"] = df["start_date"].apply(_parse_date_col)
    df["date"] = df["start_dt"].apply(_to_local_date)
    df = df.dropna(subset=["date", "value_num"])

    daily = df.groupby("date")["value_num"].mean().reset_index()
    daily.columns = ["date", "hrv"]
    daily["hrv"] = daily["hrv"].round(1)
    return daily


def aggregate_active_calories(
    records: pd.DataFrame,
    activity_summaries: pd.DataFrame,
) -> pd.DataFrame:
    """Daily active calories (kcal).

    Prefers ActivitySummary (pre-aggregated by Apple, already deduplicated).
    Falls back to record-level summing with source dedup.
    """
    # ActivitySummary approach
    if not activity_summaries.empty and "active_energy_burned" in activity_summaries.columns:
        act = activity_summaries[["date", "active_energy_burned"]].copy()
        act.columns = ["date", "active_calories"]
        act["active_calories"] = pd.to_numeric(act["active_calories"], errors="coerce")
        act = act.dropna(subset=["active_calories"])
        if not act.empty:
            return act

    # Record-level fallback
    mask = records["record_type"] == "HKQuantityTypeIdentifierActiveEnergyBurned"
    df = records.loc[mask].copy()
    if df.empty:
        return pd.DataFrame(columns=["date", "active_calories"])

    df["value_num"] = pd.to_numeric(df["value"], errors="coerce")
    df["start_dt"] = df["start_date"].apply(_parse_date_col)
    df["date"] = df["start_dt"].apply(_to_local_date)
    df = df.dropna(subset=["date", "value_num"])

    # Source dedup
    source_totals = (
        df.groupby(["date", "source_name"])["value_num"].sum().reset_index()
    )
    idx = source_totals.groupby("date")["value_num"].idxmax()
    result = source_totals.loc[idx, ["date", "value_num"]].copy()
    result.columns = ["date", "active_calories"]
    result["active_calories"] = result["active_calories"].round(0)
    return result


def aggregate_distance(records: pd.DataFrame) -> pd.DataFrame:
    """Daily running/walking distance (miles).

    Source dedup: keep source with the highest daily total.
    """
    mask = records["record_type"] == "HKQuantityTypeIdentifierDistanceWalkingRunning"
    df = records.loc[mask].copy()
    if df.empty:
        return pd.DataFrame(columns=["date", "running_distance"])

    df["value_num"] = pd.to_numeric(df["value"], errors="coerce")
    df["start_dt"] = df["start_date"].apply(_parse_date_col)
    df["date"] = df["start_dt"].apply(_to_local_date)
    df = df.dropna(subset=["date", "value_num"])

    # Source dedup
    source_totals = (
        df.groupby(["date", "source_name"])["value_num"].sum().reset_index()
    )
    idx = source_totals.groupby("date")["value_num"].idxmax()
    result = source_totals.loc[idx, ["date", "value_num"]].copy()
    result.columns = ["date", "running_distance"]
    result["running_distance"] = result["running_distance"].round(2)
    return result


def aggregate_workout_minutes(workouts: pd.DataFrame) -> pd.DataFrame:
    """Daily total workout minutes."""
    if workouts.empty:
        return pd.DataFrame(columns=["date", "workout_minutes"])

    df = workouts.copy()
    df["start_dt"] = df["start_date"].apply(_parse_date_col)
    df["date"] = df["start_dt"].apply(_to_local_date)
    df["duration_minutes"] = pd.to_numeric(df["duration_minutes"], errors="coerce")
    df = df.dropna(subset=["date", "duration_minutes"])

    daily = df.groupby("date")["duration_minutes"].sum().reset_index()
    daily.columns = ["date", "workout_minutes"]
    daily["workout_minutes"] = daily["workout_minutes"].round(1)
    return daily


# ──────────────────────────────────────────────
# Build full daily DataFrame
# ──────────────────────────────────────────────

def build_daily_dataframe(
    records: pd.DataFrame,
    workouts: pd.DataFrame,
    activity_summaries: pd.DataFrame,
) -> pd.DataFrame:
    """Combine all per-metric aggregations into a single daily DataFrame.

    Returns a DataFrame with columns:
        date, weight_lb, sleep_hours, steps, resting_hr, hrv,
        active_calories, running_distance, workout_minutes
    """
    weight = aggregate_weight(records)
    sleep = aggregate_sleep(records)
    steps = aggregate_steps(records, activity_summaries)
    rhr = aggregate_resting_hr(records)
    hrv = aggregate_hrv(records)
    cals = aggregate_active_calories(records, activity_summaries)
    dist = aggregate_distance(records)
    wk_min = aggregate_workout_minutes(workouts)

    # Collect all unique dates
    all_dates: set[str] = set()
    for df in [weight, sleep, steps, rhr, hrv, cals, dist, wk_min]:
        if not df.empty and "date" in df.columns:
            all_dates.update(df["date"].dropna().unique())

    if not all_dates:
        logger.warning("No data found to aggregate.")
        return pd.DataFrame(
            columns=[
                "date", "weight_lb", "sleep_hours", "steps", "resting_hr",
                "hrv", "active_calories", "running_distance", "workout_minutes",
            ]
        )

    daily = pd.DataFrame({"date": sorted(all_dates)})

    for metric_df in [weight, sleep, steps, rhr, hrv, cals, dist, wk_min]:
        if not metric_df.empty:
            daily = daily.merge(metric_df, on="date", how="left")

    # Ensure all expected columns exist
    for col in [
        "weight_lb", "sleep_hours", "steps", "resting_hr",
        "hrv", "active_calories", "running_distance", "workout_minutes",
    ]:
        if col not in daily.columns:
            daily[col] = None

    daily = daily.sort_values("date").reset_index(drop=True)
    return daily


# ──────────────────────────────────────────────
# Database operations
# ──────────────────────────────────────────────

_CREATE_METRICS_TABLE = """
CREATE TABLE IF NOT EXISTS daily_health_metrics (
    date              TEXT PRIMARY KEY,
    weight_lb         REAL,
    sleep_hours       REAL,
    steps             INTEGER,
    resting_hr        REAL,
    hrv               REAL,
    active_calories   REAL,
    running_distance  REAL,
    workout_minutes   REAL
)
"""

_CREATE_USER_INFO_TABLE = """
CREATE TABLE IF NOT EXISTS user_info (
    key   TEXT PRIMARY KEY,
    value TEXT
)
"""

_UPSERT_METRICS = """
INSERT OR REPLACE INTO daily_health_metrics
    (date, weight_lb, sleep_hours, steps, resting_hr, hrv,
     active_calories, running_distance, workout_minutes)
VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
"""

_UPSERT_USER_INFO = """
INSERT OR REPLACE INTO user_info (key, value) VALUES (?, ?)
"""


def upsert_to_database(
    daily_df: pd.DataFrame,
    db_path: Path = DATABASE_PATH,
) -> None:
    """Write daily metrics to SQLite, creating the table if needed."""
    DATABASE_DIR.mkdir(parents=True, exist_ok=True)

    conn = sqlite3.connect(str(db_path))
    try:
        cursor = conn.cursor()
        cursor.execute(_CREATE_METRICS_TABLE)

        for _, row in daily_df.iterrows():
            cursor.execute(
                _UPSERT_METRICS,
                (
                    row["date"],
                    row.get("weight_lb"),
                    row.get("sleep_hours"),
                    int(row["steps"]) if pd.notna(row.get("steps")) else None,
                    row.get("resting_hr"),
                    row.get("hrv"),
                    row.get("active_calories"),
                    row.get("running_distance"),
                    row.get("workout_minutes"),
                ),
            )
        conn.commit()
        logger.info("Upserted %d rows into daily_health_metrics.", len(daily_df))
    finally:
        conn.close()


def upsert_user_info(db_path: Path = DATABASE_PATH) -> None:
    """Read user_info.csv and upsert into user_info table."""
    if not USER_INFO_CSV.exists():
        logger.info("No user_info.csv found; skipping user info upsert.")
        return

    DATABASE_DIR.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path))
    try:
        cursor = conn.cursor()
        cursor.execute(_CREATE_USER_INFO_TABLE)

        with open(USER_INFO_CSV, newline="", encoding="utf-8") as fh:
            reader = csv.DictReader(fh)
            for row in reader:
                cursor.execute(_UPSERT_USER_INFO, (row["key"], row["value"]))
        conn.commit()
        logger.info("Upserted user info into database.")
    finally:
        conn.close()


# ──────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────

def run_aggregation() -> pd.DataFrame:
    """Full aggregation pipeline. Returns the daily DataFrame."""
    records = load_raw_records()
    workouts = load_workouts()
    activity_summaries = load_activity_summaries()

    daily_df = build_daily_dataframe(records, workouts, activity_summaries)

    # Save CSV
    daily_df.to_csv(DAILY_METRICS_CSV, index=False)
    logger.info("Wrote %d rows to %s", len(daily_df), DAILY_METRICS_CSV)

    # Save to SQLite
    upsert_to_database(daily_df)

    # Save user info
    upsert_user_info()

    return daily_df


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    df = run_aggregation()
    print(f"Aggregated {len(df)} daily rows.")
    print(df.tail())
