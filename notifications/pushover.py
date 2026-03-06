"""
Pushover notification sender.

Sends the daily health plan to the user's device via the Pushover API.
Credentials are loaded from environment variables at call time.
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path

import requests

try:
    from utils.config import PUSHOVER_API_URL, get_pushover_credentials
except ImportError:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from utils.config import PUSHOVER_API_URL, get_pushover_credentials

logger = logging.getLogger(__name__)

MAX_MESSAGE_LENGTH = 1024


def truncate_message(message: str, max_chars: int = MAX_MESSAGE_LENGTH) -> str:
    """Truncate *message* to Pushover's character limit.

    Appends ``...[truncated]`` if truncation occurs.
    """
    if len(message) <= max_chars:
        return message
    suffix = "...[truncated]"
    return message[: max_chars - len(suffix)] + suffix


def send_notification(
    message: str,
    title: str = "Daily Health Plan",
    priority: int = 0,
) -> bool:
    """Send a Pushover notification.

    Parameters
    ----------
    message : str
        The notification body (will be truncated to 1024 chars).
    title : str
        Notification title.
    priority : int
        Pushover priority (-2 to 2).  0 = normal.

    Returns
    -------
    bool — True on success, False on failure.  Logs errors without raising.
    """
    try:
        creds = get_pushover_credentials()
    except EnvironmentError as exc:
        logger.error("Pushover credentials missing: %s", exc)
        return False

    payload = {
        "token": creds["api_token"],
        "user": creds["user_key"],
        "title": title,
        "message": truncate_message(message),
        "priority": priority,
    }

    try:
        resp = requests.post(PUSHOVER_API_URL, data=payload, timeout=10)
        if resp.status_code == 200:
            logger.info("Pushover notification sent successfully.")
            return True
        else:
            logger.error(
                "Pushover API error %s: %s", resp.status_code, resp.text,
            )
            return False
    except requests.exceptions.RequestException as exc:
        logger.error("Failed to send Pushover notification: %s", exc)
        return False
