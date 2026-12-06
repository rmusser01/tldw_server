"""Parse the input formats accepted by RAG answer-quality datasets and stored runs."""

from collections.abc import Mapping
from typing import Any


def sample_prompt(sample: Mapping[str, Any]) -> str:
    """Keep the worker's historical precedence for rows containing several prompt aliases."""
    for name in ("query", "input", "question", "prompt"):
        value = sample.get(name)
        if isinstance(value, str) and value.strip():
            return value.strip()
    return ""


def normalize_contexts(value: Any, *, run_config: bool) -> list[dict[str, str]] | None:
    """Normalize inline evidence, enforcing the stricter run-level configuration contract."""
    if value is None or (isinstance(value, str) and not value.strip()):
        return None
    if isinstance(value, (str, Mapping)):
        value = [value]
    if not isinstance(value, list):
        if run_config:
            raise ValueError("run_config.inline_contexts must be a list when provided.")
        return None

    contexts = []
    for item in value:
        if isinstance(item, Mapping):
            text = str(item.get("text") or item.get("content") or item.get("body") or "").strip()
            if text:
                # An unlabeled stored sample is numbered by the generator. Configured
                # run-level evidence historically uses the explicit "inline" label.
                source = str(item.get("source") or item.get("origin") or "").strip()
                if run_config and not source:
                    source = "inline"
                contexts.append({"source": source, "text": text})
        elif isinstance(item, str) and item.strip():
            contexts.append({"source": "inline", "text": item.strip()})
        elif run_config:
            raise ValueError("run_config.inline_contexts entries must be objects or non-empty strings.")
    return contexts


def sample_contexts(sample: Mapping[str, Any]) -> list[dict[str, str]]:
    """Take the first alias containing usable evidence, including persisted retrieval results."""
    for name in ("retrieved_contexts", "inline_contexts", "contexts", "source_contexts", "context"):
        contexts = normalize_contexts(sample.get(name), run_config=False)
        if contexts:
            return contexts
    return []
