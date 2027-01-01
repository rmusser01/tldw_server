"""Canonical identities and generation settings for RAG answer candidates."""

from collections.abc import Mapping
from typing import Any

from tldw_Server_API.app.core.exceptions import RecipeGenerationConfigError


def _generation_config(value: Any, *, stored: bool) -> dict[str, float]:
    """Validate the settings supported by the answer-generation dispatch."""
    if value is None:
        return {}
    if not isinstance(value, Mapping):
        raise RecipeGenerationConfigError()
    if not stored and value.keys() - {"temperature"}:
        raise RecipeGenerationConfigError()
    if "temperature" not in value:
        return {}
    temperature = value["temperature"]
    if isinstance(temperature, bool) or not isinstance(temperature, (int, float)) or not 0 <= temperature <= 2:
        if stored:
            # Earlier releases admitted arbitrary settings and never dispatched them.
            return {}
        raise RecipeGenerationConfigError()
    return {"temperature": float(temperature)}


def normalize_rag_answer_candidates(value: Any, *, stored: bool = False) -> list[dict[str, Any]]:
    """Resolve shorthand and historical partial candidates before use."""
    if not isinstance(value, list) or not value:
        raise ValueError("run_config.candidates must contain at least one candidate.")
    normalized = []
    seen_ids = set()
    for index, candidate in enumerate(value, start=1):
        if not isinstance(candidate, Mapping):
            raise ValueError("run_config.candidates entries must be objects.")
        provider = str(candidate.get("provider") or "").strip()
        model = str(candidate.get("model") or "").strip()
        if not provider or not model:
            generation_model = str(candidate.get("generation_model") or "")
            qualified = generation_model if ":" in generation_model else model
            if ":" in qualified:
                provider, model = (part.strip() for part in qualified.split(":", 1))
        if not provider or not model:
            raise ValueError("Each candidate must include provider/model or generation_model.")
        variant = str(candidate.get("prompt_variant") or "").strip() or "default"
        formatting = str(candidate.get("formatting_citation_mode") or "").strip() or "plain"
        candidate_id = str(candidate.get("candidate_id") or "").strip()
        candidate_id = candidate_id or f"{provider}:{model}::{variant}::{formatting}::{index}"
        if candidate_id in seen_ids:
            raise ValueError(f"run_config.candidates candidate_id values must be unique; duplicate {candidate_id!r}.")
        seen_ids.add(candidate_id)
        normalized.append(
            {
                "candidate_id": candidate_id,
                "provider": provider,
                "model": model,
                "generation_model": f"{provider}:{model}",
                "prompt_variant": variant,
                "formatting_citation_mode": formatting,
                "is_local": bool(candidate.get("is_local")),
                "cost_usd": candidate.get("cost_usd"),
                "generation_config": _generation_config(candidate.get("generation_config"), stored=stored),
            }
        )
    return normalized
