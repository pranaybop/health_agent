"""
Train and persist weight prediction and fatigue risk models.

Run this manually (or weekly via cron) whenever sufficient new data is
available.  The daily agent (run_health_agent.py) loads the saved .pkl
files at prediction time — it does not retrain.

Usage
-----
    python scripts/train_models.py
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

try:
    from scripts.build_features import build_feature_dataframe
    from utils.config import (
        DATABASE_PATH,
        FATIGUE_MODEL_PATH,
        MIN_TRAINING_ROWS,
        MODELS_DIR,
        RANDOM_STATE,
        TRAIN_TEST_SPLIT_RATIO,
        WEIGHT_MODEL_PATH,
    )
except ImportError:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from scripts.build_features import build_feature_dataframe
    from utils.config import (
        DATABASE_PATH,
        FATIGUE_MODEL_PATH,
        MIN_TRAINING_ROWS,
        MODELS_DIR,
        RANDOM_STATE,
        TRAIN_TEST_SPLIT_RATIO,
        WEIGHT_MODEL_PATH,
    )

logger = logging.getLogger(__name__)


# ──────────────────────────────────────────────
# Model I/O
# ──────────────────────────────────────────────

def save_model(model, path: Path) -> None:
    """Serialize a fitted model/pipeline to disk."""
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, path)
    logger.info("Model saved to %s", path)


def load_model(path: Path):
    """Deserialize a model from disk.

    Raises FileNotFoundError if the file does not exist.
    """
    if not path.exists():
        raise FileNotFoundError(f"Model file not found: {path}")
    return joblib.load(path)


# ──────────────────────────────────────────────
# Evaluation
# ──────────────────────────────────────────────

def evaluate_model(
    model,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    model_name: str,
) -> dict:
    """Compute and log evaluation metrics."""
    preds = model.predict(X_test)
    rmse = float(np.sqrt(mean_squared_error(y_test, preds)))
    mae = float(mean_absolute_error(y_test, preds))
    r2 = float(r2_score(y_test, preds))

    metrics = {"rmse": round(rmse, 4), "mae": round(mae, 4), "r2": round(r2, 4)}
    logger.info(
        "%s — RMSE: %.4f | MAE: %.4f | R2: %.4f",
        model_name, rmse, mae, r2,
    )
    return metrics


# ──────────────────────────────────────────────
# Weight prediction model
# ──────────────────────────────────────────────

WEIGHT_FEATURES = [
    "steps",
    "active_calories",
    "sleep_hours",
    "workout_minutes",
    "training_load",
    "weight_trend_28d",
]


def train_weight_model(features_df: pd.DataFrame) -> tuple:
    """Train a model to predict weight 7 days into the future.

    Target: weight_lb shifted −7 rows (i.e., the weight recorded 7 days
    later than the feature row).

    Returns
    -------
    (fitted_pipeline, eval_metrics_dict)
    """
    df = features_df.copy()
    df["target_weight"] = df["weight_lb"].shift(-7)

    # Drop rows where target or any feature is NaN
    required_cols = WEIGHT_FEATURES + ["target_weight"]
    df = df.dropna(subset=required_cols)

    if len(df) < MIN_TRAINING_ROWS:
        raise ValueError(
            f"Insufficient data for weight model: {len(df)} rows "
            f"(minimum {MIN_TRAINING_ROWS})."
        )

    X = df[WEIGHT_FEATURES]
    y = df["target_weight"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TRAIN_TEST_SPLIT_RATIO, random_state=RANDOM_STATE,
    )

    pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("model", GradientBoostingRegressor(
            n_estimators=200,
            max_depth=3,
            learning_rate=0.05,
            subsample=0.8,
            random_state=RANDOM_STATE,
        )),
    ])

    pipeline.fit(X_train, y_train)
    metrics = evaluate_model(pipeline, X_test, y_test, "Weight Model")
    return pipeline, metrics


# ──────────────────────────────────────────────
# Fatigue risk model
# ──────────────────────────────────────────────

FATIGUE_FEATURES = [
    "hrv",
    "sleep_hours",
    "training_load",
    "resting_hr",
    "sleep_debt",
]


def train_fatigue_model(features_df: pd.DataFrame) -> tuple:
    """Train a model to predict fatigue risk score.

    Target: ``1 - recovery_score`` (derived from our composite recovery
    formula).  This is a regression in [0, 1] — not classification.

    Returns
    -------
    (fitted_pipeline, eval_metrics_dict)
    """
    df = features_df.copy()
    df["fatigue_target"] = 1.0 - df["recovery_score"]

    required_cols = FATIGUE_FEATURES + ["fatigue_target"]
    df = df.dropna(subset=required_cols)

    if len(df) < MIN_TRAINING_ROWS:
        raise ValueError(
            f"Insufficient data for fatigue model: {len(df)} rows "
            f"(minimum {MIN_TRAINING_ROWS})."
        )

    X = df[FATIGUE_FEATURES]
    y = df["fatigue_target"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TRAIN_TEST_SPLIT_RATIO, random_state=RANDOM_STATE,
    )

    pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("model", GradientBoostingRegressor(
            n_estimators=200,
            max_depth=3,
            learning_rate=0.05,
            subsample=0.8,
            random_state=RANDOM_STATE,
        )),
    ])

    pipeline.fit(X_train, y_train)
    metrics = evaluate_model(pipeline, X_test, y_test, "Fatigue Model")
    return pipeline, metrics


# ──────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────

def main() -> None:
    """Train both models and save to disk."""
    logger.info("Loading feature data...")
    features_df = build_feature_dataframe(DATABASE_PATH)

    if features_df.empty:
        logger.error("No feature data available. Run parse + aggregate first.")
        sys.exit(1)

    logger.info("Feature DataFrame shape: %s", features_df.shape)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    # ── Weight model ──
    try:
        weight_pipeline, weight_metrics = train_weight_model(features_df)
        save_model(weight_pipeline, WEIGHT_MODEL_PATH)
        print(f"Weight model metrics: {weight_metrics}")
    except ValueError as e:
        logger.warning("Skipping weight model: %s", e)

    # ── Fatigue model ──
    try:
        fatigue_pipeline, fatigue_metrics = train_fatigue_model(features_df)
        save_model(fatigue_pipeline, FATIGUE_MODEL_PATH)
        print(f"Fatigue model metrics: {fatigue_metrics}")
    except ValueError as e:
        logger.warning("Skipping fatigue model: %s", e)


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    main()
