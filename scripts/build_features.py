"""
Feature engineering pipeline.

Loads daily health metrics from SQLite, computes derived features
(sleep debt, rolling averages, weight trend, training load, recovery score),
and returns a wide DataFrame used by both model training and the daily agent.

Usage
-----
    python scripts/build_features.py
"""

from __future__ import annotations

import logging
import sqlite3
import sys
from pathlib import Path

import numpy as np
import pandas as pd

try:
    from utils.config import (
        DATABASE_PATH,
        RECOVERY_WEIGHTS,
        SLEEP_DEBT_WINDOW_DAYS,
        STEPS_ROLLING_WINDOW,
        TARGET_SLEEP_HOURS,
        TRAINING_LOAD_WINDOW,
        WEIGHT_TREND_WINDOW,
    )
except ImportError:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from utils.config import (
        DATABASE_PATH,
        RECOVERY_WEIGHTS,
        SLEEP_DEBT_WINDOW_DAYS,
        STEPS_ROLLING_WINDOW,
        TARGET_SLEEP_HOURS,
        TRAINING_LOAD_WINDOW,
        WEIGHT_TREND_WINDOW,
    )

logger = logging.getLogger(__name__)


# ──────────────────────────────────────────────
# Data loading
# ──────────────────────────────────────────────

def load_metrics_from_db(
    db_path: Path = DATABASE_PATH,
    days: int | None = None,
) -> pd.DataFrame:
    """Load daily_health_metrics from SQLite, ordered by date ascending.

    Parameters
    ----------
    db_path : Path
        Path to the SQLite database.
    days : int or None
        If set, limit to the most recent *days* rows.

    Returns
    -------
    pd.DataFrame with a ``date`` column (datetime64) and all metric columns.
    """
    if not db_path.exists():
        raise FileNotFoundError(f"Database not found: {db_path}")

    conn = sqlite3.connect(str(db_path))
    try:
        query = "SELECT * FROM daily_health_metrics ORDER BY date ASC"
        df = pd.read_sql_query(query, conn)
    finally:
        conn.close()

    df["date"] = pd.to_datetime(df["date"])

    if days is not None and len(df) > days:
        df = df.tail(days).reset_index(drop=True)

    # Forward-fill weight to handle days without weigh-ins
    df["weight_lb"] = df["weight_lb"].ffill()

    return df


# ──────────────────────────────────────────────
# Derived features
# ──────────────────────────────────────────────

def compute_sleep_debt(
    df: pd.DataFrame,
    target_hours: float = TARGET_SLEEP_HOURS,
    window: int = SLEEP_DEBT_WINDOW_DAYS,
) -> pd.Series:
    """Rolling sleep debt over *window* days.

    Positive values indicate accumulated deficit (slept less than target).
    """
    deficit = target_hours - df["sleep_hours"].fillna(target_hours)
    return deficit.rolling(window=window, min_periods=1).sum().round(2)


def compute_rolling_steps(
    df: pd.DataFrame,
    window: int = STEPS_ROLLING_WINDOW,
) -> pd.Series:
    """7-day rolling mean of daily steps."""
    return (
        df["steps"]
        .fillna(0)
        .rolling(window=window, min_periods=1)
        .mean()
        .round(0)
    )


def compute_weight_trend(
    df: pd.DataFrame,
    window: int = WEIGHT_TREND_WINDOW,
) -> pd.Series:
    """28-day weight trend slope (lb/day) via linear regression.

    Returns NaN where fewer than ``window // 2`` non-null weight values
    exist in the lookback window.
    """
    weights = df["weight_lb"].values
    # Numeric day index from the start of the DataFrame
    day_index = (df["date"] - df["date"].iloc[0]).dt.days.values.astype(float)
    min_points = max(7, window // 2)

    slopes = np.full(len(df), np.nan)
    for i in range(len(df)):
        start = max(0, i - window + 1)
        w_slice = weights[start: i + 1]
        d_slice = day_index[start: i + 1]

        valid = ~np.isnan(w_slice)
        if valid.sum() < min_points:
            continue

        # numpy polyfit degree-1 (linear)
        try:
            slope, _ = np.polyfit(d_slice[valid], w_slice[valid], 1)
            slopes[i] = round(slope, 4)
        except (np.linalg.LinAlgError, ValueError):
            continue

    return pd.Series(slopes, index=df.index)


def compute_training_load(
    df: pd.DataFrame,
    window: int = TRAINING_LOAD_WINDOW,
) -> pd.Series:
    """Exponentially weighted training load.

    Composite of workout minutes and active calories, giving more weight
    to recent sessions (analogous to Acute Training Load).

    ``training_load = ewm(span=window).mean(workout_minutes + active_calories / 10)``
    """
    raw = (
        df["workout_minutes"].fillna(0)
        + df["active_calories"].fillna(0) / 10.0
    )
    return raw.ewm(span=window, min_periods=1).mean().round(2)


def _normalize(
    s: pd.Series,
    lower_is_better: bool = False,
) -> pd.Series:
    """Min-max normalize a Series to [0, 1].

    If *lower_is_better* is True, inverts so that the lowest raw value
    maps to 1.0 and the highest to 0.0.
    """
    smin = s.min()
    smax = s.max()
    if smax == smin:
        return pd.Series(0.5, index=s.index)
    normed = (s - smin) / (smax - smin)
    if lower_is_better:
        normed = 1.0 - normed
    return normed


def compute_recovery_score(df: pd.DataFrame) -> pd.Series:
    """Composite recovery score in [0, 1].

    ``recovery = 0.35 * norm(sleep) + 0.25 * norm(hrv)
                + 0.20 * inv_norm(resting_hr) + 0.20 * inv_norm(training_load)``
    """
    norm_sleep = _normalize(df["sleep_hours"].fillna(0))
    norm_hrv = _normalize(df["hrv"].fillna(0))
    inv_rhr = _normalize(df["resting_hr"].fillna(df["resting_hr"].median()), lower_is_better=True)
    inv_tl = _normalize(df["training_load"].fillna(0), lower_is_better=True)

    score = (
        RECOVERY_WEIGHTS["sleep"] * norm_sleep
        + RECOVERY_WEIGHTS["hrv"] * norm_hrv
        + RECOVERY_WEIGHTS["resting_hr"] * inv_rhr
        + RECOVERY_WEIGHTS["training_load"] * inv_tl
    )
    return score.round(3)


# ──────────────────────────────────────────────
# Master function
# ──────────────────────────────────────────────

def build_feature_dataframe(
    db_path: Path = DATABASE_PATH,
    days: int | None = None,
) -> pd.DataFrame:
    """Load metrics, compute all derived features, return a wide DataFrame.

    Output columns (in addition to raw metrics):
        sleep_debt, avg_7d_steps, weight_trend_28d,
        training_load, recovery_score
    """
    df = load_metrics_from_db(db_path, days=days)
    if df.empty:
        logger.warning("No data in database; returning empty feature DataFrame.")
        return df

    # Compute training_load first since recovery_score depends on it
    df["training_load"] = compute_training_load(df)
    df["sleep_debt"] = compute_sleep_debt(df)
    df["avg_7d_steps"] = compute_rolling_steps(df)
    df["weight_trend_28d"] = compute_weight_trend(df)
    df["recovery_score"] = compute_recovery_score(df)

    logger.info(
        "Built features for %d days (%s to %s).",
        len(df),
        df["date"].iloc[0].date(),
        df["date"].iloc[-1].date(),
    )
    return df


# ──────────────────────────────────────────────
# CLI
# ──────────────────────────────────────────────

if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    features = build_feature_dataframe()
    print(f"Feature DataFrame: {features.shape}")
    print(features.tail())
    print("\nDerived columns sample:")
    for col in ["sleep_debt", "avg_7d_steps", "weight_trend_28d",
                 "training_load", "recovery_score"]:
        if col in features.columns:
            print(f"  {col}: {features[col].iloc[-1]}")
