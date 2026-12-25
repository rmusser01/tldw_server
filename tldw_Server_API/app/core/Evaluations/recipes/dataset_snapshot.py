"""Dataset snapshot helpers for recipe runs."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from tldw_Server_API.app.core.DB_Management.Evaluations_DB import EvaluationsDatabase
    from tldw_Server_API.app.core.Evaluations.evaluation_recipe_schemas import RecipeRunRecord


def build_dataset_snapshot_ref(dataset_id: str, dataset_version: str | int) -> str:
    """Build a stable dataset snapshot reference."""
    return f"{dataset_id}@v{dataset_version}"


def build_dataset_content_hash(payload: Any) -> str:
    """Build a deterministic content hash for a dataset payload."""
    serialized = json.dumps(
        _normalize_json_payload(payload),
        sort_keys=True,
        separators=(",", ":"),
    )
    return hashlib.sha256(serialized.encode("utf-8")).hexdigest()


def approved_dataset_samples(samples: Sequence[dict[str, Any]] | None) -> list[dict[str, Any]]:
    """Keep ordinary rows and synthetic rows approved and promoted for execution, in source order."""
    approved = []
    for sample in samples or ():
        synthetic = sample.get("synthetic_eval")
        metadata = sample.get("metadata")
        if synthetic is None and isinstance(metadata, dict):
            synthetic = metadata.get("synthetic_eval")
        if isinstance(synthetic, dict):
            review = str(synthetic.get("review_state") or "").strip().lower()
            promotion = str(synthetic.get("promotion_state") or "").strip().lower()
            if review != "approved" or promotion != "promoted":
                continue
        approved.append(dict(sample))
    return approved


def resolve_run_dataset(
    record: RecipeRunRecord,
    db: EvaluationsDatabase,
    user_id: str | None,
    *,
    check_work: Callable[[list[dict[str, Any]] | None], None] | None = None,
) -> list[dict[str, Any]]:
    """Resolve recipe inputs and allow admission checks before copying the raw rows."""
    rows = record.metadata.get("inline_dataset")
    if not isinstance(rows, list) and record.recipe_id == "rag_answer_quality":
        rows = record.metadata.get("dataset")  # historical answer-quality inline payload

    expected_source_hash = None
    if not isinstance(rows, list):
        expected_source_hash = record.dataset_content_hash
        dataset_id = record.metadata.get("dataset_id")
        if not dataset_id or not expected_source_hash:
            raise ValueError("Recipe dataset snapshot is unavailable and cannot be verified.")
        if not user_id:
            raise ValueError("Recipe dataset lookup requires a run owner.")
        source = db.get_dataset(str(dataset_id).strip(), created_by=user_id)
        if source is None:
            raise ValueError("Recipe dataset was not found for this owner.")
        rows = source.get("samples") or []

    if check_work is not None:
        check_work(rows)
    samples = approved_dataset_samples(rows)
    if expected_source_hash and build_dataset_content_hash(samples) != expected_source_hash:
        raise ValueError("Recipe dataset content does not match its validated snapshot.")
    return samples


def _normalize_json_payload(value: Any, *, path: str = "payload") -> Any:
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, Mapping):
        normalized: dict[str, Any] = {}
        for key, nested_value in value.items():
            if not isinstance(key, str):
                raise TypeError(f"{path} contains a non-string key, which is not JSON serializable.")
            normalized[key] = _normalize_json_payload(nested_value, path=f"{path}.{key}")
        return normalized
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray)):
        return [
            _normalize_json_payload(item, path=f"{path}[{index}]")
            for index, item in enumerate(value)
        ]
    raise TypeError(f"{path} contains a value of type {type(value).__name__}, which is not JSON serializable.")


@dataclass(frozen=True)
class DatasetSnapshot:
    """Immutable view of the dataset identity captured at run time."""

    dataset_id: str
    dataset_version: str | int
    snapshot_ref: str | None = None
    content_hash: str | None = None
