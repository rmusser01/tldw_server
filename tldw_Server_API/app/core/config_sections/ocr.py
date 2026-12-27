"""Local OCR command configuration, read when a page is submitted."""

from collections.abc import Mapping
from typing import Literal

from .precedence import resolve

_CLI_TIMEOUT_KEYS = {
    "tesseract": "TESSERACT_OCR_TIMEOUT_SEC",
    "dots": "DOTS_OCR_TIMEOUT_SEC",
    "chatllm": "CHATLLM_OCR_TIMEOUT_SEC",
}


def ocr_cli_timeout(provider: Literal["tesseract", "dots", "chatllm"], env: Mapping[str, str] | None = None) -> float:
    """Return a positive page deadline safe for OS polling, including millisecond conversions."""
    raw = resolve((_CLI_TIMEOUT_KEYS[provider],), env=env).value
    try:
        seconds = float(raw or "60")
    except ValueError:
        return 60.0
    return seconds if 0 < seconds <= 86400 else 60.0
