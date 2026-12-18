"""
Helpers for Visual RAG ingestion.

This module loads Visual RAG configuration from environment and config files,
then persists visual detections (currently from PDF VLM summaries) into the
Media DB as VisualDocuments rows for downstream retrieval and analysis.
"""

from __future__ import annotations

import json
import os
from collections import Counter
from contextlib import nullcontext
from functools import lru_cache
from typing import Any

from loguru import logger

from tldw_Server_API.app.core.config import load_comprehensive_config
from tldw_Server_API.app.core.DB_Management.media_db.api import MediaDbLike, managed_media_database
from tldw_Server_API.app.core.DB_Management.media_db.runtime.visual_document_ops import reconcile_pdf_visual_documents
from tldw_Server_API.app.core.Utils.common import parse_boolean


@lru_cache(maxsize=1)
def _visual_rag_settings() -> dict[str, Any]:
    """
    Load Visual RAG settings from env/config.

    Env takes precedence; falls back to [Visual-RAG] in config.txt when present.
    """
    settings: dict[str, Any] = {
        "enable_visual_rag": False,
        "max_images_per_media": 32,
    }

    # Env overrides
    env_enable = os.getenv("VISUAL_RAG_ENABLE")
    if env_enable is not None:
        settings["enable_visual_rag"] = parse_boolean(env_enable, default=False)

    env_max_images = os.getenv("VISUAL_RAG_MAX_IMAGES_PER_MEDIA")
    if env_max_images is not None:
        try:
            settings["max_images_per_media"] = max(1, int(env_max_images))
        except (ValueError, TypeError) as e:
            logger.debug(f"Invalid VISUAL_RAG_MAX_IMAGES_PER_MEDIA value, using default: {e}")

    # Config [Visual-RAG] section (only if env didn't override)
    try:
        cfg = load_comprehensive_config()
        if cfg is not None and cfg.has_section("Visual-RAG"):
            section = dict(cfg.items("Visual-RAG"))
            if env_enable is None:
                raw_enable = section.get("enable_visual_rag")
                if raw_enable is not None:
                    settings["enable_visual_rag"] = parse_boolean(str(raw_enable), default=False)
            if env_max_images is None:
                raw_max = section.get("max_images_per_media")
                if raw_max is not None:
                    try:
                        settings["max_images_per_media"] = max(1, int(str(raw_max)))
                    except (ValueError, TypeError) as exc:
                        logger.debug(
                            f"Invalid max_images_per_media in [Visual-RAG] section, using default: {exc}"
                        )
    except Exception as exc:
        logger.debug(f"visual_ingestion: config load skipped/failed: {exc}")

    return settings


def visual_rag_enabled() -> bool:
    """Whether PDF ingestion should run visual analysis and save its detections."""
    return bool(_visual_rag_settings()["enable_visual_rag"])


def persist_visual_documents_from_analysis(
    *,
    db_path: str,
    client_id: str,
    media_id: int,
    analysis_details: dict[str, Any] | None,
    db: MediaDbLike | None = None,
) -> int:
    """Reconcile a completed PDF scan in the caller's session, or open an owner-scoped session."""
    if not visual_rag_enabled() or not isinstance(analysis_details, dict):
        return 0
    vlm = analysis_details.get("vlm")
    if not isinstance(vlm, dict) or not isinstance(vlm.get("by_page"), list):
        return 0
    if vlm.get("complete") is False or (not vlm["by_page"] and vlm.get("complete") is not True):
        return 0

    limit = int(_visual_rag_settings()["max_images_per_media"])
    candidates = {}
    occurrences: Counter[str] = Counter()
    for entry in vlm["by_page"]:
        if not isinstance(entry, dict) or not isinstance(entry.get("detections"), list):
            return 0
        page = entry.get("page")
        for det in entry["detections"]:
            if not isinstance(det, dict):
                return 0
            try:
                label = str(det.get("label") or "")
                fields = {
                    "source": "pdf_vlm",
                    "page": page,
                    "label": label,
                    "score": float(det.get("score") or 0),
                    "bbox": det.get("bbox") or [0.0, 0.0, 0.0, 0.0],
                }
                metadata = json.dumps(fields, sort_keys=True, allow_nan=False)
                occurrences[metadata] += 1
                if occurrences[metadata] > 1:
                    # Several regions can share the backend's unknown bounding box.
                    fields["occurrence"] = occurrences[metadata]
                    metadata = json.dumps(fields, sort_keys=True)
                candidates[metadata] = {
                    "caption": f"Detected {label}" if label else "Detected region",
                    "tags": label or None,
                    "location": f"page:{page}" if page is not None else None,
                    "page_number": int(page) if isinstance(page, (int, float)) else None,
                    "extra_metadata": metadata,
                }
            except (TypeError, ValueError, OverflowError):
                return 0
            if len(candidates) >= limit:
                break
        if len(candidates) >= limit:
            break

    session = (
        nullcontext(db) if db is not None else managed_media_database(client_id, db_path=db_path, initialize=False)
    )
    with session as owner_db:
        return reconcile_pdf_visual_documents(owner_db, media_id, candidates, limit)
