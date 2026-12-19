"""Deployment settings shared by OCR page consumers."""

from __future__ import annotations

from .precedence import resolve


def ocr_page_concurrency() -> int:
    """Prefer the environment over loaded OCR page settings, defaulting to serial work."""
    from tldw_Server_API.app.core.config import loaded_config_data

    section = (loaded_config_data.get("OCR") if loaded_config_data else None) or {}
    value = resolve(("OCR_PAGE_CONCURRENCY",), default=str(section.get("page_concurrency_default", 1)), blank_env=True)
    try:
        return max(1, int(value.value or "1"))
    except ValueError:
        return 1
