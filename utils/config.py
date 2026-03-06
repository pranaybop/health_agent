"""
Central configuration for the health agent.

All paths, constants, credentials, and tunable parameters live here.
Every other module imports from this file — no hardcoded values elsewhere.
"""

import os
import sqlite3
from datetime import date, datetime
from pathlib import Path

# ──────────────────────────────────────────────
# Directory layout
# ──────────────────────────────────────────────
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
DATABASE_DIR = BASE_DIR / "database"
MODELS_DIR = BASE_DIR / "models"

# ──────────────────────────────────────────────
# File paths
# ──────────────────────────────────────────────
EXPORT_XML_PATH = DATA_DIR / "export.xml"
RAW_RECORDS_CSV = DATA_DIR / "raw_records.csv"
RAW_WORKOUTS_CSV = DATA_DIR / "raw_workouts.csv"
RAW_ACTIVITY_CSV = DATA_DIR / "raw_activity_summaries.csv"
USER_INFO_CSV = DATA_DIR / "user_info.csv"
DAILY_METRICS_CSV = DATA_DIR / "daily_metrics.csv"
DATABASE_PATH = DATABASE_DIR / "health.db"
WEIGHT_MODEL_PATH = MODELS_DIR / "weight_model.pkl"
FATIGUE_MODEL_PATH = MODELS_DIR / "fatigue_model.pkl"

# ──────────────────────────────────────────────
# LLM (LM Studio)
# ──────────────────────────────────────────────
LLM_BASE_URL = "http://localhost:1234/v1"
LLM_ENDPOINT = f"{LLM_BASE_URL}/chat/completions"
LLM_MODEL = "qwen3.5-27b"
LLM_TIMEOUT = 120  # seconds
LLM_MAX_TOKENS = 1024

# ──────────────────────────────────────────────
# User goals (intent, not biometric data)
# ──────────────────────────────────────────────
USER_GOAL = "fat loss + half marathon training"
TARGET_SLEEP_HOURS = 8.0

# ──────────────────────────────────────────────
# Recovery score weights
# ──────────────────────────────────────────────
RECOVERY_WEIGHTS = {
    "sleep": 0.35,
    "hrv": 0.25,
    "resting_hr": 0.20,
    "training_load": 0.20,
}

# ──────────────────────────────────────────────
# Feature engineering windows
# ──────────────────────────────────────────────
SLEEP_DEBT_WINDOW_DAYS = 7
STEPS_ROLLING_WINDOW = 7
WEIGHT_TREND_WINDOW = 28
TRAINING_LOAD_WINDOW = 7

# ──────────────────────────────────────────────
# ML training
# ──────────────────────────────────────────────
MIN_TRAINING_ROWS = 30
TRAIN_TEST_SPLIT_RATIO = 0.2
RANDOM_STATE = 42

# ──────────────────────────────────────────────
# Pushover
# ──────────────────────────────────────────────
PUSHOVER_API_URL = "https://api.pushover.net/1/messages.json"


def get_pushover_credentials() -> dict:
    """Load Pushover credentials from environment variables.

    Returns
    -------
    dict with keys 'user_key' and 'api_token'.

    Raises
    ------
    EnvironmentError if either variable is missing.
    """
    user_key = os.environ.get("PUSHOVER_USER_KEY")
    api_token = os.environ.get("PUSHOVER_API_TOKEN")
    if not user_key or not api_token:
        raise EnvironmentError(
            "PUSHOVER_USER_KEY and PUSHOVER_API_TOKEN must be set "
            "as environment variables."
        )
    return {"user_key": user_key, "api_token": api_token}


def load_user_profile(db_path: Path = DATABASE_PATH) -> dict:
    """Load user profile from the database.

    Reads date of birth, sex, and latest height from the ``user_info``
    table, and the most recent weight from ``daily_health_metrics``.
    Computes age from DOB.

    Returns
    -------
    dict with keys: age, sex, height_cm, current_weight_lb, goal.
    Missing fields default to None.
    """
    profile: dict = {
        "age": None,
        "sex": None,
        "height_cm": None,
        "current_weight_lb": None,
        "goal": USER_GOAL,
    }

    if not db_path.exists():
        return profile

    conn = sqlite3.connect(str(db_path))
    try:
        cursor = conn.cursor()

        # User info table
        cursor.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name='user_info'"
        )
        if cursor.fetchone():
            cursor.execute("SELECT key, value FROM user_info")
            info = dict(cursor.fetchall())
            if "date_of_birth" in info and info["date_of_birth"]:
                try:
                    dob = datetime.strptime(info["date_of_birth"], "%Y-%m-%d").date()
                    today = date.today()
                    age = (
                        today.year
                        - dob.year
                        - ((today.month, today.day) < (dob.month, dob.day))
                    )
                    profile["age"] = age
                except ValueError:
                    pass
            if "biological_sex" in info:
                profile["sex"] = info["biological_sex"]
            if "height_cm" in info:
                try:
                    profile["height_cm"] = float(info["height_cm"])
                except (ValueError, TypeError):
                    pass

        # Latest weight
        cursor.execute(
            "SELECT name FROM sqlite_master WHERE type='table' "
            "AND name='daily_health_metrics'"
        )
        if cursor.fetchone():
            cursor.execute(
                "SELECT weight_lb FROM daily_health_metrics "
                "WHERE weight_lb IS NOT NULL ORDER BY date DESC LIMIT 1"
            )
            row = cursor.fetchone()
            if row:
                profile["current_weight_lb"] = row[0]
    finally:
        conn.close()

    return profile
