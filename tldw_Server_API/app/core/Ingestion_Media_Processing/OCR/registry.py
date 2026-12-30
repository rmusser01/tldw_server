from __future__ import annotations

import json
import os

from tldw_Server_API.app.core.Ingestion_Media_Processing.OCR.backends.chatllm_ocr import (
    ChatLLMOCRBackend,
)
from tldw_Server_API.app.core.Ingestion_Media_Processing.OCR.backends.deepseek_ocr import (
    DeepSeekOCRBackend,
)
from tldw_Server_API.app.core.Ingestion_Media_Processing.OCR.backends.dolphin_ocr import (
    DolphinOCRBackend,
)
from tldw_Server_API.app.core.Ingestion_Media_Processing.OCR.backends.dots_ocr import (
    DotsOCRBackend,
)
from tldw_Server_API.app.core.Ingestion_Media_Processing.OCR.backends.hunyuan_ocr import (
    HunyuanOCRBackend,
)
from tldw_Server_API.app.core.Ingestion_Media_Processing.OCR.backends.llamacpp_ocr import (
    LlamaCppOCRBackend,
)
from tldw_Server_API.app.core.Ingestion_Media_Processing.OCR.backends.nemotron_parse import (
    NemotronParseBackend,
)
from tldw_Server_API.app.core.Ingestion_Media_Processing.OCR.backends.points_reader import (
    PointsReaderBackend,
)
from tldw_Server_API.app.core.Ingestion_Media_Processing.OCR.backends.tesseract_cli import (
    TesseractCLIBackend,
)
from tldw_Server_API.app.core.Ingestion_Media_Processing.OCR.base import OCRBackend

try:
    # Optional config override
    from tldw_Server_API.app.core.config import loaded_config_data as _loaded_cfg
except Exception:
    _loaded_cfg = None

_BACKENDS: dict[str, type[OCRBackend]] = {
    # Auto-detection priority is the dictionary order below
    # Keep Tesseract first for a lightweight default, but users can force 'dots'
    TesseractCLIBackend.name: TesseractCLIBackend,
    NemotronParseBackend.name: NemotronParseBackend,
    PointsReaderBackend.name: PointsReaderBackend,
    DeepSeekOCRBackend.name: DeepSeekOCRBackend,
    HunyuanOCRBackend.name: HunyuanOCRBackend,
    DotsOCRBackend.name: DotsOCRBackend,
    DolphinOCRBackend.name: DolphinOCRBackend,
    LlamaCppOCRBackend.name: LlamaCppOCRBackend,
    ChatLLMOCRBackend.name: ChatLLMOCRBackend,
}

_AUTO_EXCLUDE = {
    # Opt-in only unless explicitly selected or in backend_priority
    "dolphin",
}


def _resolve_priority_from_config() -> list[str] | None:
    try:
        if not _loaded_cfg:
            return None
        ocr_cfg = _loaded_cfg.get("OCR") or {}
        pr = ocr_cfg.get("backend_priority")
        if not pr:
            return None
        if isinstance(pr, str):
            # Never treat a broken JSON array as CSV. That could opt in a
            # provider named between the commas in a malformed setting.
            if pr.lstrip().startswith("["):
                try:
                    pr = json.loads(pr)
                except (ValueError, RecursionError):
                    return None
            else:
                pr = pr.split(",")
        if not isinstance(pr, list) or not all(isinstance(key, str) for key in pr):
            return None
        return [key.strip() for key in pr if key.strip()] or None
    except Exception:
        return None


def _env_flag(name: str) -> bool:
    value = os.getenv(name)
    if value is None:
        return False
    return str(value).strip().lower() in {"1", "true", "yes", "on"}


def _is_auto_eligible(backend_name: str, *, high_quality: bool) -> bool:
    if backend_name == "llamacpp":
        if high_quality:
            return _env_flag("LLAMACPP_OCR_AUTO_HIGH_QUALITY_ELIGIBLE")
        return _env_flag("LLAMACPP_OCR_AUTO_ELIGIBLE")
    if backend_name == "chatllm":
        if high_quality:
            return _env_flag("CHATLLM_OCR_AUTO_HIGH_QUALITY_ELIGIBLE")
        return _env_flag("CHATLLM_OCR_AUTO_ELIGIBLE")
    return True


def get_backend(name: str | None = None) -> OCRBackend | None:
    """
    Resolve an OCR backend instance by name or choose the first available.

    name = None         -> auto-detect first available backend
    name = "auto"       -> same as None
    name = "tesseract"  -> Tesseract CLI backend, if available
    name = "dots"       -> dots.ocr CLI backend, if available
    name = "points"     -> POINTS-Reader backend, if available
    name = "deepseek"   -> DeepSeek OCR backend, if available
    name = "dolphin"    -> Dolphin backend, if available
    """
    if name and name not in ("auto", "auto_high_quality"):
        cls = _BACKENDS.get(name)
        if cls and cls.available():
            return cls()
        return None

    high_quality = name == "auto_high_quality"
    configured = _resolve_priority_from_config()
    if configured:
        preferred = configured
    elif high_quality:
        preferred = [
            "llamacpp",
            "chatllm",
            "nemotron_parse",
            "hunyuan",
            "deepseek",
            "points",
            "dots",
            "tesseract",
        ]
    else:
        preferred = [
            "tesseract",
            "nemotron_parse",
            "points",
            "deepseek",
            "hunyuan",
            "dots",
            "llamacpp",
            "chatllm",
        ]

    # Check each candidate once, then try remaining registered providers.
    for key in dict.fromkeys([*preferred, *_BACKENDS]):
        if key in _AUTO_EXCLUDE and key not in (configured or ()):
            continue
        cls = _BACKENDS.get(key)
        if cls and _is_auto_eligible(key, high_quality=high_quality) and cls.available():
            return cls()
    return None


def list_backends() -> dict[str, dict[str, bool]]:
    """Return a simple availability map for known backends."""
    out: dict[str, dict[str, bool]] = {}
    for k, cls in _BACKENDS.items():
        ok = False
        try:
            ok = bool(cls.available())
        except Exception:
            ok = False
        out[k] = {"available": ok}
        if k in _AUTO_EXCLUDE:
            opted_in = k in (_resolve_priority_from_config() or ())
            out[k].update(
                opt_in_only=True,
                auto_eligible=opted_in,
                auto_high_quality_eligible=opted_in,
            )
    return out
