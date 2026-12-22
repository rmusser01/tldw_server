"""Service layer for synthetic evaluation draft generation."""

from __future__ import annotations

import os
import uuid
from collections.abc import Sequence
from dataclasses import dataclass, field
from itertools import islice
from typing import Any, Callable

from tldw_Server_API.app.core.DB_Management.db_path_utils import DatabasePaths
from tldw_Server_API.app.core.DB_Management.Evaluations_DB import EvaluationsDatabase
from tldw_Server_API.app.core.DB_Management.synthetic_eval_schemas import (
    SyntheticEvalDraftSampleCreate,
    SyntheticEvalProvenance,
    SyntheticEvalReviewState,
)
from tldw_Server_API.app.core.Evaluations.recipes.dataset_snapshot import (
    build_dataset_snapshot_ref,
)
from tldw_Server_API.app.core.Evaluations.synthetic_eval_generation import (
    MAX_SYNTHETIC_DRAFTS,
    SyntheticEvalCorpusScope,
    SyntheticEvalGenerationPlan,
    SyntheticEvalStructuredTuple,
    convert_structured_tuples_to_draft_samples,
    generate_structured_tuples,
    ingest_examples,
    resolve_corpus_scope,
    summarize_coverage,
    validate_generation_size,
)
from tldw_Server_API.app.core.Evaluations.synthetic_eval_repository import (
    SyntheticEvalRepository,
)


@dataclass(slots=True)
class SyntheticEvalGenerationResult:
    """Structured result for a draft generation batch."""

    generation_batch_id: str | None = None
    samples: list[dict[str, Any]] = field(default_factory=list)
    source_breakdown: dict[str, int] = field(default_factory=dict)
    coverage: dict[str, list[str]] = field(default_factory=dict)
    missing_coverage: dict[str, list[str]] = field(default_factory=dict)
    structured_tuples: list[SyntheticEvalStructuredTuple] = field(default_factory=list)
    corpus_scope: SyntheticEvalCorpusScope | None = None


@dataclass(slots=True)
class SyntheticEvalPromotionResult:
    """Result of promoting reviewed samples into a dataset."""

    dataset_id: str
    dataset_snapshot_ref: str
    promotion_ids: list[str] = field(default_factory=list)
    sample_count: int = 0


class SyntheticEvalGenerationService:
    """Orchestrate corpus scope resolution, generation, and persistence."""

    def __init__(
        self,
        *,
        repository: SyntheticEvalRepository,
        tuple_generator: Callable[..., Sequence[SyntheticEvalStructuredTuple]] | None = None,
    ) -> None:
        self.repository = repository
        self.tuple_generator = tuple_generator or generate_structured_tuples

    def generate_draft_batch(
        self,
        *,
        recipe_kind: str,
        corpus_scope: SyntheticEvalCorpusScope | Sequence[str] | None = None,
        generation_metadata: dict[str, Any] | None = None,
        context_snapshot_ref: str | None = None,
        retrieval_baseline_ref: str | None = None,
        reference_answer: str | None = None,
        real_examples: Sequence[dict[str, Any]] | None = None,
        seed_examples: Sequence[dict[str, Any]] | None = None,
        target_sample_count: int = 0,
        tuple_generator: Callable[..., Sequence[SyntheticEvalStructuredTuple]] | None = None,
        created_by: str | None = None,
    ) -> SyntheticEvalGenerationResult:
        """Generate a mixed batch using real, seed, and synthetic examples."""

        target_sample_count = int(target_sample_count)
        validate_generation_size(
            example_count=len(real_examples or ()) + len(seed_examples or ()),
            target_sample_count=target_sample_count,
        )
        resolved_scope = resolve_corpus_scope(corpus_scope)
        generation_batch_id = f"synth_gen_{uuid.uuid4().hex}"
        resolved_generation_metadata = dict(generation_metadata or {})
        context_snapshot_ref = self._resolve_generation_field(
            explicit_value=context_snapshot_ref,
            metadata=resolved_generation_metadata,
            metadata_key="context_snapshot_ref",
        )
        retrieval_baseline_ref = self._resolve_generation_field(
            explicit_value=retrieval_baseline_ref,
            metadata=resolved_generation_metadata,
            metadata_key="retrieval_baseline_ref",
        )
        reference_answer = self._resolve_generation_field(
            explicit_value=reference_answer,
            metadata=resolved_generation_metadata,
            metadata_key="reference_answer",
        )
        anchor_fields: dict[str, Any] = {}
        if context_snapshot_ref is not None:
            resolved_generation_metadata.setdefault("context_snapshot_ref", context_snapshot_ref)
            anchor_fields["context_snapshot_ref"] = context_snapshot_ref
        if retrieval_baseline_ref is not None:
            resolved_generation_metadata.setdefault("retrieval_baseline_ref", retrieval_baseline_ref)
            anchor_fields["retrieval_baseline_ref"] = retrieval_baseline_ref
        if reference_answer is not None:
            resolved_generation_metadata.setdefault("reference_answer", reference_answer)
            anchor_fields["reference_answer"] = reference_answer
        plan: SyntheticEvalGenerationPlan = ingest_examples(
            real_examples=real_examples,
            seed_examples=seed_examples,
            corpus_scope=resolved_scope,
        )
        examples = self._ordered_examples(plan.examples)
        generator = tuple_generator or self.tuple_generator
        generated = generator(
            coverage_gaps=plan.missing_coverage,
            corpus_scope=resolved_scope,
            corpus_examples=[example for example in plan.examples if example["example_category"] == "real"],
            seed_examples=[example for example in plan.examples if example["example_category"] == "seed_examples"],
            target_count=max(0, target_sample_count - len(examples)),
        )
        # An injected generator may ignore target_count. Read at most one extra item to detect overflow.
        remaining = MAX_SYNTHETIC_DRAFTS - len(examples)
        structured_tuples = list(islice(generated, remaining + 1))
        if len(structured_tuples) > remaining:
            raise ValueError(f"Synthetic generation exceeded {MAX_SYNTHETIC_DRAFTS} drafts per batch.")
        synthetic_samples = convert_structured_tuples_to_draft_samples(
            recipe_kind=recipe_kind,
            structured_tuples=structured_tuples,
            corpus_scope=resolved_scope,
            generation_batch_id=generation_batch_id,
            generation_metadata=resolved_generation_metadata,
            sample_payload_overrides=anchor_fields,
        )

        drafts: list[SyntheticEvalDraftSampleCreate] = []
        for index, example in enumerate(examples + synthetic_samples, start=1):
            provenance = self._normalize_provenance(example.get("provenance"))
            sample_id = str(example.get("sample_id") or f"{generation_batch_id}-example-{index}")
            sample_payload = dict(example.get("sample_payload") or {})
            for field_name, field_value in anchor_fields.items():
                sample_payload.setdefault(field_name, field_value)
            draft = SyntheticEvalDraftSampleCreate(
                sample_id=sample_id,
                recipe_kind=example.get("recipe_kind") or recipe_kind,
                sample_payload=sample_payload,
                provenance=SyntheticEvalProvenance(provenance),
                review_state=SyntheticEvalReviewState(example.get("review_state") or SyntheticEvalReviewState.DRAFT.value),
                sample_metadata=self._build_sample_metadata(
                    example=example,
                    recipe_kind=recipe_kind,
                    created_by=created_by,
                    corpus_scope=resolved_scope,
                    generation_batch_id=generation_batch_id,
                    generation_metadata=resolved_generation_metadata,
                ),
                source_kind=example.get("source_kind"),
                created_by=created_by,
            )
            drafts.append(draft)

        persisted_samples = self.repository.create_draft_samples(drafts)

        coverage = summarize_coverage(persisted_samples)
        source_breakdown = self._build_source_breakdown(persisted_samples)
        return SyntheticEvalGenerationResult(
            generation_batch_id=generation_batch_id,
            samples=persisted_samples,
            source_breakdown=source_breakdown,
            coverage={
                "sources": coverage.sources,
                "query_intents": coverage.query_intents,
                "difficulties": coverage.difficulties,
                "failure_modes": coverage.failure_modes,
            },
            missing_coverage=plan.missing_coverage,
            structured_tuples=structured_tuples,
            corpus_scope=resolved_scope,
        )

    def _ordered_examples(self, examples: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
        real_examples = [example for example in examples if self._normalize_provenance(example.get("provenance")) in {SyntheticEvalProvenance.REAL.value, SyntheticEvalProvenance.REAL_EDITED.value}]
        seed_examples = [example for example in examples if self._normalize_provenance(example.get("provenance")) == SyntheticEvalProvenance.SYNTHETIC_FROM_SEED_EXAMPLES.value]
        ordered = real_examples + seed_examples
        return ordered

    def _build_source_breakdown(self, samples: Sequence[dict[str, Any]]) -> dict[str, int]:
        breakdown = {
            "real": 0,
            "seed_examples": 0,
            "synthetic_from_corpus": 0,
        }
        for sample in samples:
            provenance = self._normalize_provenance(sample.get("provenance"))
            if provenance in {SyntheticEvalProvenance.REAL.value, SyntheticEvalProvenance.REAL_EDITED.value}:
                breakdown["real"] += 1
            elif provenance == SyntheticEvalProvenance.SYNTHETIC_FROM_SEED_EXAMPLES.value:
                breakdown["seed_examples"] += 1
            elif provenance == SyntheticEvalProvenance.SYNTHETIC_FROM_CORPUS.value:
                breakdown["synthetic_from_corpus"] += 1
        return breakdown

    def _build_sample_metadata(
        self,
        *,
        example: dict[str, Any],
        recipe_kind: str,
        created_by: str | None,
        corpus_scope: SyntheticEvalCorpusScope,
        generation_batch_id: str,
        generation_metadata: dict[str, Any],
    ) -> dict[str, Any]:
        metadata = dict(example.get("sample_metadata") or {})
        metadata.setdefault("recipe_kind", recipe_kind)
        metadata.setdefault("source_kind", example.get("source_kind"))
        metadata.setdefault("query_intent", example.get("query_intent"))
        metadata.setdefault("difficulty", example.get("difficulty"))
        metadata.setdefault("created_by", created_by)
        metadata.setdefault("generation_stage", "generation_service")
        metadata.setdefault("generation_batch_id", generation_batch_id)
        metadata.setdefault("corpus_scope", corpus_scope.to_metadata_dict())
        metadata.setdefault("generation_metadata", dict(generation_metadata))
        return metadata

    def _normalize_provenance(self, provenance: Any) -> str:
        if isinstance(provenance, SyntheticEvalProvenance):
            return provenance.value
        if provenance == "seed_examples":
            return SyntheticEvalProvenance.SYNTHETIC_FROM_SEED_EXAMPLES.value
        return str(provenance or SyntheticEvalProvenance.SYNTHETIC_FROM_CORPUS.value)

    def _resolve_generation_field(
        self,
        *,
        explicit_value: Any,
        metadata: dict[str, Any],
        metadata_key: str,
    ) -> Any:
        """Resolve a field from explicit input or request metadata."""

        if explicit_value is not None:
            if isinstance(explicit_value, str) and not explicit_value.strip():
                pass
            else:
                return explicit_value
        value = metadata.get(metadata_key)
        if value is not None:
            if isinstance(value, str) and not value.strip():
                return None
            return value
        return None


class SyntheticEvalWorkflowService:
    """Shared generation, review, and promotion workflow for synthetic eval data."""

    def __init__(
        self,
        *,
        db: EvaluationsDatabase,
        user_id: str | None = None,
        repository: SyntheticEvalRepository | None = None,
        generation_service: SyntheticEvalGenerationService | None = None,
    ) -> None:
        self.db = db
        self.user_id = (user_id or "").strip()
        self.repository = (repository.for_owner(self.user_id) if repository is not None
                           else SyntheticEvalRepository(db, owner_id=self.user_id))
        self.generation_service = generation_service or SyntheticEvalGenerationService(
            repository=self.repository
        )

    def _owner_scope(self) -> str:
        if not self.user_id:
            raise ValueError("user_id is required for owner-scoped synthetic eval workflow operations.")
        return self.user_id

    def generate_draft_batch(self, **kwargs: Any) -> SyntheticEvalGenerationResult:
        """Proxy through to the shared generation service."""

        owner = self._owner_scope()
        if kwargs.get("created_by", owner) != owner:
            raise ValueError("synthetic evaluation owner mismatch")
        kwargs["created_by"] = owner
        return self.generation_service.generate_draft_batch(**kwargs)

    def list_queue(
        self,
        *,
        recipe_kind: str | None = None,
        review_state: str | None = None,
        source_kind: str | None = None,
        generation_batch_id: str | None = None,
        limit: int = 50,
        offset: int = 0,
    ) -> dict[str, Any]:
        """Return a filtered synthetic review queue."""

        owner_scope = self._owner_scope()
        rows = self.repository.list_draft_samples(
            recipe_kind=recipe_kind,
            review_state=review_state,
            source_kind=source_kind,
            generation_batch_id=generation_batch_id,
            created_by=owner_scope,
            limit=limit,
            offset=offset,
        )
        total = self.repository.count_draft_samples(
            recipe_kind=recipe_kind,
            review_state=review_state,
            source_kind=source_kind,
            generation_batch_id=generation_batch_id,
            created_by=owner_scope,
        )
        return {
            "data": rows,
            "total": total,
        }

    def review_sample(
        self,
        sample_id: str,
        *,
        action: str,
        reviewer_id: str | None = None,
        notes: str | None = None,
        action_payload: dict[str, Any] | None = None,
        resulting_review_state: str | None = None,
    ) -> dict[str, Any]:
        """Apply a review action to a draft sample."""

        owner_scope = self._owner_scope()
        return self.repository.record_review_action(
            sample_id=sample_id,
            action=action,
            reviewer_id=reviewer_id or owner_scope,
            notes=notes,
            action_payload=action_payload,
            resulting_review_state=resulting_review_state,
            created_by=owner_scope,
        )

    def promote_samples(
        self,
        *,
        sample_ids: list[str],
        dataset_name: str,
        dataset_description: str | None = None,
        dataset_metadata: dict[str, Any] | None = None,
        promoted_by: str | None = None,
        promotion_reason: str | None = None,
    ) -> SyntheticEvalPromotionResult:
        """Promote approved review items into a normal dataset."""

        if not sample_ids:
            raise ValueError("sample_ids must contain at least one sample.")

        owner_scope = self._owner_scope()
        with self.repository.write_transaction() as cursor:
            samples = self.repository.approved_samples(cursor, sample_ids, created_by=owner_scope)
            recipe_kinds = {str(sample.get("recipe_kind") or "").strip() for sample in samples}
            if not all(recipe_kinds):
                raise ValueError("all promoted samples must include a recipe_kind")
            if len(recipe_kinds) != 1:
                raise ValueError("all promoted samples must share the same recipe_kind")

            promoted_samples = [self._to_dataset_sample(sample) for sample in samples]
            metadata = dict(dataset_metadata or {})
            source_metadata = metadata.get("synthetic_eval")
            metadata["synthetic_eval"] = {
                **(source_metadata if isinstance(source_metadata, dict) else {}),
                "recipe_kind": next(iter(recipe_kinds)),
                "sample_ids": list(sample_ids),
                "promotion_state": "promoted",
            }
            dataset_id, created = self.db.insert_dataset(
                cursor, name=dataset_name, description=dataset_description, samples=promoted_samples,
                created_by=owner_scope, metadata=metadata,
            )
            dataset_snapshot_ref = build_dataset_snapshot_ref(dataset_id, created)
            promotion_ids = self.repository.insert_promotions(
                cursor, sample_ids, dataset_id=dataset_id, dataset_snapshot_ref=dataset_snapshot_ref,
                promoted_by=promoted_by or owner_scope, promotion_reason=promotion_reason,
                promotion_metadata={"dataset_name": dataset_name},
            )

        return SyntheticEvalPromotionResult(
            dataset_id=dataset_id,
            dataset_snapshot_ref=dataset_snapshot_ref,
            promotion_ids=promotion_ids,
            sample_count=len(promoted_samples),
        )

    def _to_dataset_sample(self, sample: dict[str, Any]) -> dict[str, Any]:
        payload = dict(sample.get("sample_payload") or {})
        metadata = dict(sample.get("sample_metadata") or {})
        synthetic_eval_metadata = {
            "sample_id": sample.get("sample_id"),
            "recipe_kind": sample.get("recipe_kind"),
            "provenance": sample.get("provenance"),
            "review_state": sample.get("review_state"),
            "promotion_state": "promoted",
        }

        promoted_sample: dict[str, Any] = dict(payload)
        promoted_sample["sample_id"] = sample["sample_id"]

        if sample.get("recipe_kind") == "rag_retrieval_tuning":
            targets: dict[str, Any] = {}
            for key in (
                "relevant_media_ids",
                "relevant_note_ids",
                "relevant_chunk_ids",
                "relevant_spans",
            ):
                if key in promoted_sample:
                    targets[key] = promoted_sample.pop(key)
            if targets:
                promoted_sample["targets"] = targets

        sample_level_metadata = dict(promoted_sample.get("metadata") or {})
        sample_level_metadata.update({key: value for key, value in metadata.items() if value is not None})
        sample_level_metadata["synthetic_eval"] = synthetic_eval_metadata
        promoted_sample["metadata"] = sample_level_metadata
        return promoted_sample


def get_synthetic_eval_service_for_user(user_id: str | int | None) -> SyntheticEvalWorkflowService:
    """Build a synthetic-eval workflow service bound to the appropriate evaluations DB."""

    db_path = os.getenv("EVALUATIONS_TEST_DB_PATH")
    if not db_path:
        db_path = str(DatabasePaths.get_evaluations_db_path(user_id))
    db = EvaluationsDatabase(db_path)
    return SyntheticEvalWorkflowService(
        db=db,
        user_id=str(user_id) if user_id is not None else None,
    )


__all__ = [
    "SyntheticEvalGenerationResult",
    "SyntheticEvalGenerationService",
    "SyntheticEvalPromotionResult",
    "SyntheticEvalWorkflowService",
    "get_synthetic_eval_service_for_user",
]
