"""
LM Studio API client.

Communicates with a locally hosted LLM (Qwen3.5-27B) via the
OpenAI-compatible ``/v1/chat/completions`` endpoint exposed by LM Studio.
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path

import requests

try:
    from utils.config import LLM_BASE_URL, LLM_ENDPOINT, LLM_MAX_TOKENS, LLM_MODEL, LLM_TIMEOUT
except ImportError:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from utils.config import LLM_BASE_URL, LLM_ENDPOINT, LLM_MAX_TOKENS, LLM_MODEL, LLM_TIMEOUT

logger = logging.getLogger(__name__)


def check_llm_availability(base_url: str = LLM_BASE_URL) -> bool:
    """Ping ``/v1/models`` to verify LM Studio is reachable.

    Returns True if the server responds, False otherwise.
    """
    try:
        resp = requests.get(f"{base_url}/models", timeout=5)
        return resp.status_code == 200
    except requests.exceptions.RequestException:
        return False


def call_llm(
    system_prompt: str,
    user_prompt: str,
    *,
    model: str = LLM_MODEL,
    max_tokens: int = LLM_MAX_TOKENS,
    temperature: float = 0.7,
    timeout: int = LLM_TIMEOUT,
) -> str:
    """Send a chat-completion request to LM Studio.

    Parameters
    ----------
    system_prompt : str
        The system message establishing the assistant's role.
    user_prompt : str
        The user message containing today's data and plan request.
    model : str
        Model identifier recognized by LM Studio.
    max_tokens : int
        Maximum tokens in the response.
    temperature : float
        Sampling temperature.
    timeout : int
        HTTP request timeout in seconds.

    Returns
    -------
    str — the assistant's reply content.

    Raises
    ------
    ConnectionError
        If LM Studio is not reachable.
    TimeoutError
        If the request exceeds *timeout*.
    RuntimeError
        If the response format is unexpected.
    """
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        "max_tokens": max_tokens,
        "temperature": temperature,
        "stream": False,
    }

    try:
        response = requests.post(
            LLM_ENDPOINT,
            json=payload,
            timeout=timeout,
            headers={"Content-Type": "application/json"},
        )
        response.raise_for_status()
    except requests.exceptions.ConnectionError as exc:
        raise ConnectionError(
            f"Cannot reach LM Studio at {LLM_ENDPOINT}. "
            "Ensure LM Studio is running and a model is loaded."
        ) from exc
    except requests.exceptions.Timeout as exc:
        raise TimeoutError(
            f"LLM request timed out after {timeout}s. "
            "Consider increasing LLM_TIMEOUT in config.py or using a smaller model."
        ) from exc
    except requests.exceptions.HTTPError as exc:
        raise RuntimeError(
            f"LM Studio returned HTTP {response.status_code}: {response.text}"
        ) from exc

    data = response.json()
    try:
        return data["choices"][0]["message"]["content"]
    except (KeyError, IndexError) as exc:
        raise RuntimeError(f"Unexpected LLM response format: {data}") from exc
