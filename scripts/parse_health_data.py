"""
Apple Health export.xml streaming parser.

Performs a single pass through the (potentially multi-GB) export.xml using
iterparse, extracting Records, Workouts, ActivitySummaries, and the <Me>
user-info element.  Outputs separate CSVs for each data type.

Usage
-----
    python scripts/parse_health_data.py                # uses default paths
    python scripts/parse_health_data.py /path/to/export.xml
"""

from __future__ import annotations

import csv
import logging
import sys
import xml.etree.ElementTree as ET
from datetime import datetime, timedelta, timezone
from pathlib import Path

# Allow running as script or as imported module
try:
    from utils.config import (
        DATA_DIR,
        EXPORT_XML_PATH,
        RAW_ACTIVITY_CSV,
        RAW_RECORDS_CSV,
        RAW_WORKOUTS_CSV,
        USER_INFO_CSV,
    )
except ImportError:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from utils.config import (
        DATA_DIR,
        EXPORT_XML_PATH,
        RAW_ACTIVITY_CSV,
        RAW_RECORDS_CSV,
        RAW_WORKOUTS_CSV,
        USER_INFO_CSV,
    )

logger = logging.getLogger(__name__)

# ──────────────────────────────────────────────
# Constants
# ──────────────────────────────────────────────

TARGET_RECORD_TYPES = {
    "HKQuantityTypeIdentifierBodyMass",
    "HKQuantityTypeIdentifierStepCount",
    "HKQuantityTypeIdentifierRestingHeartRate",
    "HKQuantityTypeIdentifierHeartRateVariabilitySDNN",
    "HKQuantityTypeIdentifierActiveEnergyBurned",
    "HKQuantityTypeIdentifierDistanceWalkingRunning",
    "HKCategoryTypeIdentifierSleepAnalysis",
    "HKQuantityTypeIdentifierHeight",
}

SLEEP_ASLEEP_VALUES = {
    "HKCategoryValueSleepAnalysisAsleepCore",
    "HKCategoryValueSleepAnalysisAsleepREM",
    "HKCategoryValueSleepAnalysisAsleepDeep",
    "HKCategoryValueSleepAnalysisAsleep",  # legacy
}

RECORD_FIELDS = [
    "record_type",
    "start_date",
    "end_date",
    "value",
    "unit",
    "source_name",
]
WORKOUT_FIELDS = [
    "workout_type",
    "start_date",
    "end_date",
    "duration_minutes",
    "total_distance",
    "distance_unit",
    "total_energy_kcal",
    "source_name",
]
ACTIVITY_FIELDS = [
    "date",
    "active_energy_burned",
    "apple_exercise_time",
]

FLUSH_THRESHOLD = 50_000

KG_TO_LB = 2.20462
KM_TO_MI = 0.621371


# ──────────────────────────────────────────────
# Date parsing
# ──────────────────────────────────────────────

def parse_apple_date(date_str: str) -> datetime | None:
    """Parse Apple Health date string into a timezone-aware datetime.

    Format: ``2024-01-15 06:30:00 -0500``
    """
    if not date_str:
        return None
    try:
        return datetime.strptime(date_str, "%Y-%m-%d %H:%M:%S %z")
    except ValueError:
        logger.debug("Could not parse date: %s", date_str)
        return None


# ──────────────────────────────────────────────
# CSV flush helpers
# ──────────────────────────────────────────────

def _flush_csv(
    rows: list[dict],
    path: Path,
    fieldnames: list[str],
    *,
    append: bool = False,
) -> None:
    """Write *rows* to a CSV, optionally appending."""
    if not rows:
        return
    mode = "a" if append else "w"
    write_header = not append
    with open(path, mode, newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        if write_header:
            writer.writeheader()
        writer.writerows(rows)


# ──────────────────────────────────────────────
# Main parser
# ──────────────────────────────────────────────

def parse_health_export(xml_path: Path = EXPORT_XML_PATH) -> dict:
    """Stream-parse *xml_path* and write CSVs for records, workouts,
    activity summaries, and user info.

    Returns
    -------
    dict with counts: ``{"records": int, "workouts": int,
    "activities": int}``.
    """
    if not xml_path.exists():
        raise FileNotFoundError(f"Export file not found: {xml_path}")

    DATA_DIR.mkdir(parents=True, exist_ok=True)

    record_rows: list[dict] = []
    workout_rows: list[dict] = []
    activity_rows: list[dict] = []
    user_info: dict[str, str] = {}

    records_written = 0
    workouts_written = 0
    first_flush = True

    context = ET.iterparse(str(xml_path), events=("end",))

    for _, elem in context:
        tag = elem.tag

        # ── <Me> element (user demographics) ──
        if tag == "Me":
            dob = elem.get("HKCharacteristicTypeIdentifierDateOfBirth", "")
            sex = elem.get("HKCharacteristicTypeIdentifierBiologicalSex", "")
            # Clean up the sex string
            sex = sex.replace("HKBiologicalSex", "") if sex else ""
            user_info["date_of_birth"] = dob
            user_info["biological_sex"] = sex
            elem.clear()
            continue

        # ── <Record> element ──
        if tag == "Record":
            rec_type = elem.get("type", "")
            if rec_type not in TARGET_RECORD_TYPES:
                elem.clear()
                continue

            start_str = elem.get("startDate", "")
            end_str = elem.get("endDate", "")
            raw_value = elem.get("value", "")
            unit = elem.get("unit", "")
            source = elem.get("sourceName", "")

            # Sleep: keep only actual sleep categories
            if rec_type == "HKCategoryTypeIdentifierSleepAnalysis":
                if raw_value not in SLEEP_ASLEEP_VALUES:
                    elem.clear()
                    continue
                # For sleep, store the enum as value; duration computed later
                value = raw_value
            else:
                try:
                    value = float(raw_value)
                except (ValueError, TypeError):
                    elem.clear()
                    continue

                # Unit conversions
                if rec_type == "HKQuantityTypeIdentifierBodyMass" and unit == "kg":
                    value = round(value * KG_TO_LB, 2)
                    unit = "lb"
                elif (
                    rec_type == "HKQuantityTypeIdentifierDistanceWalkingRunning"
                    and unit == "km"
                ):
                    value = round(value * KM_TO_MI, 4)
                    unit = "mi"
                elif rec_type == "HKQuantityTypeIdentifierHeight":
                    # Store height; keep in cm
                    if unit == "in":
                        value = round(value * 2.54, 1)
                        unit = "cm"
                    elif unit == "ft":
                        value = round(value * 30.48, 1)
                        unit = "cm"
                    elif unit == "m":
                        value = round(value * 100, 1)
                        unit = "cm"
                    # Store latest height in user_info
                    user_info["height_cm"] = str(value)

            record_rows.append(
                {
                    "record_type": rec_type,
                    "start_date": start_str,
                    "end_date": end_str,
                    "value": value,
                    "unit": unit,
                    "source_name": source,
                }
            )

            # Periodic flush
            if len(record_rows) >= FLUSH_THRESHOLD:
                _flush_csv(
                    record_rows,
                    RAW_RECORDS_CSV,
                    RECORD_FIELDS,
                    append=not first_flush,
                )
                records_written += len(record_rows)
                record_rows.clear()
                first_flush = False

            elem.clear()
            continue

        # ── <Workout> element ──
        if tag == "Workout":
            workout_type = elem.get("workoutActivityType", "")
            start_str = elem.get("startDate", "")
            end_str = elem.get("endDate", "")
            duration = elem.get("duration", "0")
            duration_unit = elem.get("durationUnit", "min")
            total_dist = elem.get("totalDistance", "")
            dist_unit = elem.get("totalDistanceUnit", "")
            total_energy = elem.get("totalEnergyBurned", "")
            source = elem.get("sourceName", "")

            try:
                dur_min = float(duration)
                if duration_unit != "min":
                    dur_min = dur_min / 60.0
            except (ValueError, TypeError):
                dur_min = 0.0

            # Convert distance to miles
            try:
                dist_val = float(total_dist) if total_dist else 0.0
                if dist_unit == "km":
                    dist_val = round(dist_val * KM_TO_MI, 4)
                    dist_unit = "mi"
            except (ValueError, TypeError):
                dist_val = 0.0

            try:
                energy_val = float(total_energy) if total_energy else 0.0
            except (ValueError, TypeError):
                energy_val = 0.0

            workout_rows.append(
                {
                    "workout_type": workout_type,
                    "start_date": start_str,
                    "end_date": end_str,
                    "duration_minutes": round(dur_min, 2),
                    "total_distance": dist_val,
                    "distance_unit": dist_unit or "mi",
                    "total_energy_kcal": round(energy_val, 2),
                    "source_name": source,
                }
            )
            elem.clear()
            continue

        # ── <ActivitySummary> element ──
        if tag == "ActivitySummary":
            date_comp = elem.get("dateComponents", "")
            energy = elem.get("activeEnergyBurned", "0")
            exercise = elem.get("appleExerciseTime", "0")

            try:
                activity_rows.append(
                    {
                        "date": date_comp,
                        "active_energy_burned": float(energy),
                        "apple_exercise_time": float(exercise),
                    }
                )
            except (ValueError, TypeError):
                pass
            elem.clear()
            continue

        # Clear any other elements to free memory
        elem.clear()

    # ── Final flush ──
    _flush_csv(
        record_rows,
        RAW_RECORDS_CSV,
        RECORD_FIELDS,
        append=not first_flush,
    )
    records_written += len(record_rows)

    _flush_csv(workout_rows, RAW_WORKOUTS_CSV, WORKOUT_FIELDS)
    _flush_csv(activity_rows, RAW_ACTIVITY_CSV, ACTIVITY_FIELDS)

    # Write user info
    if user_info:
        with open(USER_INFO_CSV, "w", newline="", encoding="utf-8") as fh:
            writer = csv.writer(fh)
            writer.writerow(["key", "value"])
            for k, v in user_info.items():
                writer.writerow([k, v])

    counts = {
        "records": records_written,
        "workouts": len(workout_rows),
        "activities": len(activity_rows),
    }
    logger.info(
        "Parse complete — records: %d, workouts: %d, activity summaries: %d",
        counts["records"],
        counts["workouts"],
        counts["activities"],
    )
    return counts


# ──────────────────────────────────────────────
# CLI entry point
# ──────────────────────────────────────────────

if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    xml_path = Path(sys.argv[1]) if len(sys.argv) > 1 else EXPORT_XML_PATH
    counts = parse_health_export(xml_path)
    print(f"Parsed {counts['records']} records, "
          f"{counts['workouts']} workouts, "
          f"{counts['activities']} activity summaries.")
