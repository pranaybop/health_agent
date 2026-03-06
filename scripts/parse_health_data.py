"""
Apple Health export.xml parser.

Primary path: strict XML iterparse for speed and correctness.
Fallback path: if XML is malformed/corrupted, sanitize and use a relaxed
line-based extractor for Record/Workout/ActivitySummary/Me tags.

Usage
-----
    python scripts/parse_health_data.py
    python scripts/parse_health_data.py /path/to/export.xml
"""

from __future__ import annotations

import csv
import html
import logging
import re
import sys
import xml.etree.ElementTree as ET
from datetime import datetime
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

SANITIZED_EXPORT_XML_PATH = DATA_DIR / "export.sanitized.xml"
_ALLOWED_XML_CONTROL_BYTES = {0x09, 0x0A, 0x0D}

_ATTR_RE = re.compile(r'([A-Za-z0-9_:-]+)="([^"]*)"')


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


def _flush_csv(
    rows: list[dict],
    path: Path,
    fieldnames: list[str],
    *,
    append: bool = False,
) -> None:
    """Write rows to CSV, optionally appending."""
    if not rows:
        return
    mode = "a" if append else "w"
    write_header = not append
    with open(path, mode, newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        if write_header:
            writer.writeheader()
        writer.writerows(rows)


def create_sanitized_xml_copy(
    src_path: Path,
    dst_path: Path = SANITIZED_EXPORT_XML_PATH,
) -> tuple[Path, int]:
    """Create a sanitized XML copy by removing invalid control bytes."""
    dst_path.parent.mkdir(parents=True, exist_ok=True)

    removed = 0
    with open(src_path, "rb") as src, open(dst_path, "wb") as dst:
        while True:
            chunk = src.read(4 * 1024 * 1024)
            if not chunk:
                break
            clean = bytearray()
            for b in chunk:
                if b < 0x20 and b not in _ALLOWED_XML_CONTROL_BYTES:
                    removed += 1
                    continue
                clean.append(b)
            dst.write(clean)

    return dst_path, removed


def _to_float(raw: str | float | int | None) -> float | None:
    if raw is None:
        return None
    try:
        return float(raw)
    except (TypeError, ValueError):
        return None


def _extract_attrs_from_line(line: str) -> dict[str, str]:
    return {k: html.unescape(v) for k, v in _ATTR_RE.findall(line)}


def _handle_me_attrs(attrs: dict[str, str], user_info: dict[str, str]) -> None:
    dob = attrs.get("HKCharacteristicTypeIdentifierDateOfBirth", "")
    sex = attrs.get("HKCharacteristicTypeIdentifierBiologicalSex", "")
    sex = sex.replace("HKBiologicalSex", "") if sex else ""
    user_info["date_of_birth"] = dob
    user_info["biological_sex"] = sex


def _handle_record_attrs(
    attrs: dict[str, str],
    record_rows: list[dict],
    user_info: dict[str, str],
) -> bool:
    """Process a Record tag's attributes. Returns True if row appended."""
    rec_type = attrs.get("type", "")
    if rec_type not in TARGET_RECORD_TYPES:
        return False

    start_str = attrs.get("startDate", "")
    end_str = attrs.get("endDate", "")
    raw_value = attrs.get("value", "")
    unit = attrs.get("unit", "")
    source = attrs.get("sourceName", "")

    if rec_type == "HKCategoryTypeIdentifierSleepAnalysis":
        if raw_value not in SLEEP_ASLEEP_VALUES:
            return False
        value: str | float = raw_value
    else:
        val = _to_float(raw_value)
        if val is None:
            return False

        if rec_type == "HKQuantityTypeIdentifierBodyMass" and unit == "kg":
            val = round(val * KG_TO_LB, 2)
            unit = "lb"
        elif rec_type == "HKQuantityTypeIdentifierDistanceWalkingRunning" and unit == "km":
            val = round(val * KM_TO_MI, 4)
            unit = "mi"
        elif rec_type == "HKQuantityTypeIdentifierHeight":
            if unit == "in":
                val = round(val * 2.54, 1)
                unit = "cm"
            elif unit == "ft":
                val = round(val * 30.48, 1)
                unit = "cm"
            elif unit == "m":
                val = round(val * 100, 1)
                unit = "cm"
            user_info["height_cm"] = str(val)

        value = val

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
    return True


def _handle_workout_attrs(attrs: dict[str, str], workout_rows: list[dict]) -> bool:
    workout_type = attrs.get("workoutActivityType", "")
    start_str = attrs.get("startDate", "")
    end_str = attrs.get("endDate", "")
    duration = attrs.get("duration", "0")
    duration_unit = attrs.get("durationUnit", "min")
    total_dist = attrs.get("totalDistance", "")
    dist_unit = attrs.get("totalDistanceUnit", "")
    total_energy = attrs.get("totalEnergyBurned", "")
    source = attrs.get("sourceName", "")

    dur_min = _to_float(duration)
    if dur_min is None:
        dur_min = 0.0
    if duration_unit != "min":
        dur_min = dur_min / 60.0

    dist_val = _to_float(total_dist)
    if dist_val is None:
        dist_val = 0.0
    if dist_unit == "km":
        dist_val = round(dist_val * KM_TO_MI, 4)
        dist_unit = "mi"

    energy_val = _to_float(total_energy)
    if energy_val is None:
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
    return True


def _handle_activity_attrs(attrs: dict[str, str], activity_rows: list[dict]) -> bool:
    date_comp = attrs.get("dateComponents", "")
    energy = _to_float(attrs.get("activeEnergyBurned", "0"))
    exercise = _to_float(attrs.get("appleExerciseTime", "0"))
    if energy is None or exercise is None:
        return False

    activity_rows.append(
        {
            "date": date_comp,
            "active_energy_burned": energy,
            "apple_exercise_time": exercise,
        }
    )
    return True


def _finalize_outputs(
    *,
    record_rows: list[dict],
    workout_rows: list[dict],
    activity_rows: list[dict],
    user_info: dict[str, str],
    records_written: int,
    first_flush: bool,
) -> dict:
    _flush_csv(
        record_rows,
        RAW_RECORDS_CSV,
        RECORD_FIELDS,
        append=not first_flush,
    )
    records_written += len(record_rows)

    _flush_csv(workout_rows, RAW_WORKOUTS_CSV, WORKOUT_FIELDS)
    _flush_csv(activity_rows, RAW_ACTIVITY_CSV, ACTIVITY_FIELDS)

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
        "Parse complete - records: %d, workouts: %d, activity summaries: %d",
        counts["records"],
        counts["workouts"],
        counts["activities"],
    )
    return counts


def parse_health_export_relaxed(xml_path: Path) -> dict:
    """Relaxed parser for malformed XML.

    Reads file line-by-line and extracts attributes from start tags.
    This intentionally ignores full XML tree validity.
    """
    logger.warning("Using relaxed line-based parser for malformed XML: %s", xml_path)

    record_rows: list[dict] = []
    workout_rows: list[dict] = []
    activity_rows: list[dict] = []
    user_info: dict[str, str] = {}

    records_written = 0
    first_flush = True

    with open(xml_path, "r", encoding="utf-8", errors="ignore") as fh:
        for raw_line in fh:
            line = raw_line.lstrip()
            if not line.startswith("<"):
                continue

            if line.startswith("<Me "):
                attrs = _extract_attrs_from_line(line)
                _handle_me_attrs(attrs, user_info)
                continue

            if line.startswith("<Record "):
                attrs = _extract_attrs_from_line(line)
                appended = _handle_record_attrs(attrs, record_rows, user_info)
                if appended and len(record_rows) >= FLUSH_THRESHOLD:
                    _flush_csv(
                        record_rows,
                        RAW_RECORDS_CSV,
                        RECORD_FIELDS,
                        append=not first_flush,
                    )
                    records_written += len(record_rows)
                    record_rows.clear()
                    first_flush = False
                continue

            if line.startswith("<Workout "):
                attrs = _extract_attrs_from_line(line)
                _handle_workout_attrs(attrs, workout_rows)
                continue

            if line.startswith("<ActivitySummary "):
                attrs = _extract_attrs_from_line(line)
                _handle_activity_attrs(attrs, activity_rows)
                continue

    return _finalize_outputs(
        record_rows=record_rows,
        workout_rows=workout_rows,
        activity_rows=activity_rows,
        user_info=user_info,
        records_written=records_written,
        first_flush=first_flush,
    )


def parse_health_export(
    xml_path: Path = EXPORT_XML_PATH,
    *,
    _sanitized_retry: bool = False,
) -> dict:
    """Parse XML using strict parser, with sanitize + relaxed fallback."""
    if not xml_path.exists():
        raise FileNotFoundError(f"Export file not found: {xml_path}")

    DATA_DIR.mkdir(parents=True, exist_ok=True)

    record_rows: list[dict] = []
    workout_rows: list[dict] = []
    activity_rows: list[dict] = []
    user_info: dict[str, str] = {}

    records_written = 0
    first_flush = True

    context = ET.iterparse(str(xml_path), events=("end",))

    try:
        for _, elem in context:
            tag = elem.tag
            attrs = elem.attrib

            if tag == "Me":
                _handle_me_attrs(attrs, user_info)
                elem.clear()
                continue

            if tag == "Record":
                appended = _handle_record_attrs(attrs, record_rows, user_info)
                if appended and len(record_rows) >= FLUSH_THRESHOLD:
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

            if tag == "Workout":
                _handle_workout_attrs(attrs, workout_rows)
                elem.clear()
                continue

            if tag == "ActivitySummary":
                _handle_activity_attrs(attrs, activity_rows)
                elem.clear()
                continue

            elem.clear()

    except ET.ParseError as exc:
        line = None
        col = None
        if hasattr(exc, "position") and exc.position:
            line, col = exc.position

        if not _sanitized_retry:
            logger.warning(
                "XML parse failed at line %s, column %s (%s). Retrying with sanitized copy.",
                line,
                col,
                exc,
            )
            sanitized_path, removed = create_sanitized_xml_copy(xml_path)
            logger.info(
                "Sanitized XML written to %s (removed %d invalid control bytes).",
                sanitized_path,
                removed,
            )
            return parse_health_export(sanitized_path, _sanitized_retry=True)

        logger.warning(
            "Sanitized XML still malformed at line %s, column %s (%s). "
            "Switching to relaxed parser.",
            line,
            col,
            exc,
        )
        return parse_health_export_relaxed(xml_path)

    return _finalize_outputs(
        record_rows=record_rows,
        workout_rows=workout_rows,
        activity_rows=activity_rows,
        user_info=user_info,
        records_written=records_written,
        first_flush=first_flush,
    )


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    xml_path = Path(sys.argv[1]) if len(sys.argv) > 1 else EXPORT_XML_PATH
    counts = parse_health_export(xml_path)
    print(
        f"Parsed {counts['records']} records, "
        f"{counts['workouts']} workouts, "
        f"{counts['activities']} activity summaries."
    )
