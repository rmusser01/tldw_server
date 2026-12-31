"""
Post-generation verification and adaptive repair for RAG answers.

This module provides a lightweight interface to verify a generated answer
against retrieved documents, and optionally attempt a targeted repair pass
when evidence is insufficient.

Design goals:
- Pluggable: accept an injected claims runner for unit tests
- Minimal coupling: reuse existing ClaimsEngine when available
- Guarded by feature flags and strict time/attempt budgets
- Export central metrics for observability
"""

from __future__ import annotations

import asyncio
import inspect
import os
import time
from collections.abc import Iterator
from copy import copy
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Callable, Optional, cast

from loguru import logger

from tldw_Server_API.app.core.Chat.bounded_daemon import await_owned_worker
from tldw_Server_API.app.core.Chat.Chat_Deps import (
    ChatAPIError,
    ChatAuthenticationError,
    ChatConfigurationError,
)
from tldw_Server_API.app.core.Claims_Extraction.output_parser import (
    ClaimsOutputParseError,
    coerce_llm_response_text,
    extract_claim_texts,
    parse_claims_llm_output,
)
from tldw_Server_API.app.core.exceptions import LLMPolicyRefusal
from tldw_Server_API.app.core.LLM_Calls.Summarization_General_Lib import (
    SummaryProviderError,
)
from tldw_Server_API.app.core.Provider_Credentials.byok_runtime import ByokResolutionError
from tldw_Server_API.app.core.testing import is_truthy
from tldw_Server_API.app.core.Utils.claims_owner_identity import is_routable_claims_owner_id_text

from .types import DataSource, Document

if TYPE_CHECKING:
    from .claims import ClaimsEngine as ClaimsEngineType
    from .database_retrievers import MultiDatabaseRetriever as MultiDatabaseRetrieverType
    from .generation import AnswerGenerator as AnswerGeneratorType
    GenerateHypoFn = Callable[[str, Optional[str], Optional[str]], str]
    GenerateHypoAsyncFn = Callable[..., Any]
    HydeEmbedFn = Callable[[str], Any]
    MultiStrategyExpansionFn = Callable[..., Any]
else:
    ClaimsEngineType = Any
    MultiDatabaseRetrieverType = Any
    AnswerGeneratorType = Any
    GenerateHypoFn = Any
    GenerateHypoAsyncFn = Any
    HydeEmbedFn = Any
    MultiStrategyExpansionFn = Any

ClaimsEngine: type[ClaimsEngineType] | None = None
MultiDatabaseRetriever: type[MultiDatabaseRetrieverType] | None = None
AnswerGenerator: type[AnswerGeneratorType] | None = None
generate_hypothetical_answer: GenerateHypoFn | None = None
generate_hypothetical_answer_async: GenerateHypoAsyncFn | None = None
hyde_embed_text: HydeEmbedFn | None = None
multi_strategy_expansion: MultiStrategyExpansionFn | None = None

try:
    from . import claims as _claims_mod
    ClaimsEngine = cast(Optional[type[ClaimsEngineType]], getattr(_claims_mod, "ClaimsEngine", None))
except ImportError:
    ClaimsEngine = None


def _resolve_claims_engine() -> type[ClaimsEngineType] | None:
    """Recover the real claims engine after an import-order cycle completes."""
    global ClaimsEngine
    if ClaimsEngine is not None:
        return ClaimsEngine
    try:
        from tldw_Server_API.app.core.Claims_Extraction.claims_engine import (
            ClaimsEngine as _RealClaimsEngine,
        )

        from .claims import ClaimsEngine as _CandidateClaimsEngine
    except ImportError:
        return None
    if _CandidateClaimsEngine is _RealClaimsEngine:
        ClaimsEngine = _RealClaimsEngine
    return _CandidateClaimsEngine


try:
    from . import database_retrievers as _db_mod
    MultiDatabaseRetriever = cast(Optional[type[MultiDatabaseRetrieverType]], getattr(_db_mod, "MultiDatabaseRetriever", None))
except ImportError:
    MultiDatabaseRetriever = None

try:
    from . import generation as _gen_mod
    AnswerGenerator = cast(Optional[type[AnswerGeneratorType]], getattr(_gen_mod, "AnswerGenerator", None))
except ImportError:
    AnswerGenerator = None

try:
    from . import hyde as _hyde_mod
    generate_hypothetical_answer = cast(Optional[GenerateHypoFn], getattr(_hyde_mod, "generate_hypothetical_answer", None))
    generate_hypothetical_answer_async = cast(
        Optional[GenerateHypoAsyncFn],
        getattr(_hyde_mod, "generate_hypothetical_answer_async", None),
    )
    hyde_embed_text = cast(Optional[HydeEmbedFn], getattr(_hyde_mod, "embed_text", None))
except ImportError:
    generate_hypothetical_answer = None
    generate_hypothetical_answer_async = None
    hyde_embed_text = None

try:
    from . import query_expansion as _qe_mod
    multi_strategy_expansion = cast(Optional[MultiStrategyExpansionFn], getattr(_qe_mod, "multi_strategy_expansion", None))
except ImportError:
    multi_strategy_expansion = None

try:
    # Central metrics registry (Prometheus/OTel)
    from tldw_Server_API.app.core.Metrics.metrics_manager import (
        increment_counter,
        observe_histogram,
    )
except Exception:  # noqa: BLE001 - metrics optional in test envs
    def increment_counter(metric_name: str, value: float = 1.0, labels: dict[str, str] | None = None) -> Any:
        return None
    def observe_histogram(metric_name: str, value: float, labels: dict[str, str] | None = None) -> Any:
        return None


@dataclass
class VerificationOutcome:
    unsupported_ratio: float
    total_claims: int
    unsupported_count: int
    fixed: bool
    reason: str = ""
    new_answer: str | None = None
    claims: list[dict[str, Any]] | None = None
    summary: dict[str, Any] | None = None
    verification_available: bool = True
    failure_code: str | None = None
    embedding_coverage: str | None = None
    embedding_failure_code: str | None = None
    original: dict[str, Any] | None = None
    documents: list[Document] | None = None

    def unavailable(self, code: str) -> VerificationOutcome:
        """Keep existing judgments while reporting a failed check."""
        self.verification_available = False
        self.failure_code = code
        self.reason = "verification_unavailable"
        return self


def _counts(summary: Any) -> tuple[int, int] | None:
    """Reject absent, partial and invalid verdict counts before computing ratios."""
    if not isinstance(summary, dict):
        return None
    counts: list[int] = []
    for key in ("supported", "refuted", "nei"):
        value = summary.get(key)
        if type(value) is not int or value < 0:
            return None
        counts.append(value)
    return sum(counts), counts[1] + counts[2]


def recheck_counts(summary: Any, judgments: Any) -> tuple[int, int] | None:
    """A positive summary must agree with the verdicts for the replacement."""
    counts = _counts(summary)
    if counts is None or not isinstance(judgments, list) or not judgments:
        return None
    observed = {"supported": 0, "refuted": 0, "nei": 0}
    for claim in judgments:
        label = claim.get("label") if isinstance(claim, dict) else None
        if not isinstance(label, str) or label not in observed:
            return None
        observed[label] += 1
    return counts if all(summary[key] == count for key, count in observed.items()) else None


@dataclass
class MediaEvidence:
    """A request-owned registry and the restrictions for each evidence lookup."""

    registry: Any
    config: Any = None
    allowed_ids: list[int] | None = None
    namespace: str | None = None
    filter_documents: Callable[[list[Document]], list[Document]] | None = None

    @property
    def backend(self) -> Any:
        return getattr(self.registry, "retrievers", {}).get(DataSource.MEDIA_DB)

    async def search(self, query: str, limit: int, mode: str, alpha: float, vector: Any = None) -> list[Document]:
        """Apply bounds before dispatch without mutating concurrent claim searches."""
        if self.backend is None or limit < 1:
            return []
        media = copy(self.backend)
        config = self.config or getattr(media, "config", None)
        if config is not None:
            media.config = copy(config)
            media.config.max_results = limit
            if hasattr(media.config, "query_vector"):
                media.config.query_vector = None
        kwargs: dict[str, Any] = {
            "query": query,
            "allowed_media_ids": self.allowed_ids,
            "index_namespace": self.namespace,
        }
        if mode == "hybrid" and hasattr(media, "retrieve_hybrid"):
            if vector is not None:
                kwargs["query_vector"] = vector
            docs = await media.retrieve_hybrid(alpha=alpha, **kwargs)
        elif mode == "vector" and hasattr(media, "_retrieve_vector"):
            if vector is not None:
                kwargs["query_vector"] = vector
            docs = await media._retrieve_vector(**kwargs)
        else:
            docs = await media.retrieve(**kwargs)
        if self.allowed_ids:
            allowed = {str(mid) for mid in self.allowed_ids}
            docs = [doc for doc in docs if str(doc.metadata.get("media_id", doc.id)) in allowed]
        if self.filter_documents:
            docs = self.filter_documents(docs)
        return sorted(docs, key=lambda doc: getattr(doc, "score", 0.0), reverse=True)[:limit]


def _check_deadline(deadline: float | None) -> None:
    """Stop even if a provider swallowed cancellation or delayed the event loop."""
    if deadline is not None and time.monotonic() >= deadline:
        raise asyncio.CancelledError


_DETACHED_VERIFICATION_TASKS: set[asyncio.Task[Any]] = set()


def _finish_cancelled(task: asyncio.Task[Any]) -> None:
    """Observe late completion while credential-owned work drains."""
    _DETACHED_VERIFICATION_TASKS.discard(task)
    if not task.cancelled() and task.exception() is not None:
        logger.debug("Post-verification cleanup failed")


def _normalized_doc_key(doc: Any) -> tuple[str, str]:
    if isinstance(doc, dict):
        src = doc.get("source")
        doc_id = doc.get("id")
    else:
        src = getattr(doc, "source", None)
        doc_id = getattr(doc, "id", None)
    return (str(getattr(src, "value", src) or ""), str(doc_id))



def _record_embedding_degradation(
    outcome: VerificationOutcome,
    exc: Exception,
) -> None:
    """Expose only bounded credential failure metadata for optional retrieval."""
    if isinstance(exc, ByokResolutionError):
        code = exc.code
    elif isinstance(exc, ChatAuthenticationError):
        code = "invalid_provider_credentials"
    elif isinstance(exc, ChatConfigurationError):
        code = str(getattr(exc, "error_code", "") or "")
        if code not in {
            "missing_provider_credentials",
            "provider_configuration_invalid",
        }:
            code = "provider_unavailable"
    elif isinstance(exc, ChatAPIError):
        code = "provider_unavailable"
    else:
        return
    outcome.embedding_coverage = "degraded"
    outcome.embedding_failure_code = code


class PostGenerationVerifier:
    """Verify a generated answer and optionally perform an adaptive repair pass."""

    def __init__(
        self,
        claims_runner: Callable[..., Any] | None = None,
        max_retries: int = 1,
        unsupported_threshold: float = 0.15,
        max_claims: int = 20,
        time_budget_sec: float | None = None,
        use_advanced_rewrites: bool | None = None,
        credential_runtime: Any = None,
    ):
        self._claims_runner = claims_runner
        self._max_retries = max(0, int(max_retries or 0))
        try:
            self._threshold = float(unsupported_threshold)
        except (TypeError, ValueError):
            self._threshold = 0.15
        self._max_claims = max(1, int(max_claims or 1))
        self._time_budget = float(time_budget_sec) if time_budget_sec is not None else None
        self._credential_runtime = credential_runtime
        # Toggle for advanced rewrites (HyDE + multi-strategy + diversity). Default enabled.
        if use_advanced_rewrites is None:
            try:
                env_val = os.getenv("RAG_ADAPTIVE_ADVANCED_REWRITES", "true").strip().lower()
                self._adv = is_truthy(env_val)
            except Exception:  # noqa: BLE001 - env parsing best-effort
                self._adv = True
        else:
            self._adv = bool(use_advanced_rewrites)

    async def _build_claims_engine(self) -> tuple[Any, Any, dict[str, bool]]:
        """Bind the synchronous claims callback to request-scoped credentials."""
        claims_engine_type = _resolve_claims_engine()
        if claims_engine_type is None:
            raise RuntimeError("Claims engine unavailable")

        import tldw_Server_API.app.core.LLM_Calls.Summarization_General_Lib as sgl

        credential_handle = None
        claims_provider = None
        claims_parse_mode = "lenient"
        if self._credential_runtime is not None:
            from tldw_Server_API.app.core.Claims_Extraction.claims_engine import (
                _resolve_claims_json_parse_mode,
                _resolve_claims_llm_config,
            )

            claims_provider, claims_model, _ = _resolve_claims_llm_config()
            claims_parse_mode = _resolve_claims_json_parse_mode()
            credential_handle = await self._credential_runtime.resolve(
                claims_provider,
                model=claims_model,
            )

        state = {"used": False}

        def _analyze(
            api_name: str,
            input_data: Any,
            custom_prompt_arg: str | None = None,
            api_key: str | None = None,
            system_message: str | None = None,
            temp: float | None = None,
            **kwargs: Any,
        ) -> Any:
            kwargs["llm_surface"] = "rag.auxiliary"
            if credential_handle is None:
                return sgl.analyze(
                    api_name,
                    input_data,
                    custom_prompt_arg,
                    api_key,
                    system_message,
                    temp,
                    **kwargs,
                )

            for key in (
                "app_config",
                "credentials_resolved",
                "provider_credentials",
                "_provider_call_credentials",
                "raise_on_error",
            ):
                kwargs.pop(key, None)
            response = sgl.analyze(
                claims_provider or credential_handle.provider,
                input_data,
                custom_prompt_arg,
                credential_handle.api_key,
                system_message,
                temp,
                app_config=credential_handle.app_config,
                credentials_resolved=True,
                provider_credentials=credential_handle,
                raise_on_error=True,
                **kwargs,
            )
            if isinstance(response, Iterator):
                from .generation import (
                    _classify_stream_content,
                    _extract_stream_text,
                )

                chunks = []
                for chunk in response:
                    chunks.append(str(chunk))
                    _has_content, has_error = _classify_stream_content(
                        _extract_stream_text(chunk)
                    )
                    if has_error:
                        raise SummaryProviderError(
                            code="provider_failure",
                            provider=claims_provider or credential_handle.provider,
                        )
                response = "".join(chunks)
            if isinstance(response, str) and response.startswith("Error:"):
                raise SummaryProviderError(
                    code="provider_failure",
                    provider=claims_provider or credential_handle.provider,
                )
            try:
                parsed = parse_claims_llm_output(
                    coerce_llm_response_text(response),
                    parse_mode=claims_parse_mode,
                    strip_think_tags=True,
                )
                if "fact-checking judge" in str(system_message or "").lower():
                    label = parsed.get("label") if isinstance(parsed, dict) else None
                    completed_valid = (
                        isinstance(label, str)
                        and label.strip().lower() in {"supported", "refuted", "nei"}
                    )
                else:
                    completed_valid = bool(
                        extract_claim_texts(
                            parsed,
                            wrapper_key="claims",
                            parse_mode=claims_parse_mode,
                        )
                    )
            except (ClaimsOutputParseError, TypeError, ValueError):
                completed_valid = False
            if completed_valid:
                state["used"] = True
            return response

        return claims_engine_type(_analyze), credential_handle, state

    async def _mark_claims_used(
        self,
        credential_handle: Any,
        state: dict[str, bool],
    ) -> None:
        if credential_handle is not None and state["used"]:
            await self._credential_runtime.mark_used(credential_handle)

    async def _run_claims_engine_owned(
        self,
        engine: Any,
        credential_handle: Any,
        state: dict[str, bool],
        **run_kwargs: Any,
    ) -> dict[str, Any]:
        """Run claims and usage marking inside one credential-owned operation."""

        async def _run_and_mark() -> dict[str, Any]:
            try:
                return await engine.run(**run_kwargs)
            finally:
                await self._mark_claims_used(credential_handle, state)

        operation = _run_and_mark()
        if credential_handle is not None:
            return await await_owned_worker(operation)
        return await operation

    async def verify_and_maybe_fix(
        self,
        query: str,
        answer: str | None,
        base_documents: list[Document],
        *,
        media_db_path: str | None = None,
        notes_db_path: str | None = None,
        character_db_path: str | None = None,
        user_id: str | None = None,
        generation_model: str | None = None,
        generation_provider: str | None = None,
        existing_claims: list[dict[str, Any]] | None = None,
        existing_summary: dict[str, Any] | None = None,
        search_mode: str = "hybrid",
        hybrid_alpha: float = 0.7,
        top_k: int = 10,
        evidence: MediaEvidence | None = None,
    ) -> VerificationOutcome:
        """Cap the entire operation, including the initial check and all retries."""
        start_ts = time.monotonic()
        deadline = None if self._time_budget is None else start_ts + self._time_budget
        if deadline is None or deadline > start_ts:
            operation = self._verify(
                query,
                answer,
                base_documents,
                media_db_path,
                user_id,
                generation_model,
                generation_provider,
                existing_claims,
                existing_summary,
                search_mode,
                hybrid_alpha,
                top_k,
                evidence,
                start_ts,
                deadline,
            )
            if deadline is None:
                return await operation
            task = asyncio.create_task(operation)
            try:
                done, _ = await asyncio.wait({task}, timeout=max(0, deadline - time.monotonic()))
                if done and time.monotonic() < deadline:
                    return task.result()
            except asyncio.CancelledError:
                # Preserve credential lifetime on caller cancellation.
                task.cancel()
                await asyncio.gather(task, return_exceptions=True)
                raise
            task.cancel()
            if self._credential_runtime is not None:
                await asyncio.gather(task, return_exceptions=True)
            else:
                _DETACHED_VERIFICATION_TASKS.add(task)
                task.add_done_callback(_finish_cancelled)

        observe_histogram("rag_postcheck_duration_seconds", time.monotonic() - start_ts, labels={"outcome": "timeout"})
        return VerificationOutcome(
            0.0,
            0,
            0,
            False,
            reason="time_budget_exhausted",
            verification_available=False,
            failure_code="verification_timeout",
        )

    async def _advanced_search(
        self,
        scoped: MediaEvidence,
        query: str,
        limit: int,
        search_mode: str,
        hybrid_alpha: float,
        generation_provider: str | None,
        generation_model: str | None,
        outcome: VerificationOutcome,
        deadline: float | None,
    ) -> list[Document]:
        """Collect bounded, diverse candidates without widening the request scope."""
        _check_deadline(deadline)
        candidate_queries: list[str] = [query]
        try:
            if multi_strategy_expansion is not None:
                expand_fn = multi_strategy_expansion
                expanded = await expand_fn(query, strategies=["acronym", "synonym", "domain"])  # light expansion
                if isinstance(expanded, list):
                    candidate_queries.extend([q for q in expanded if isinstance(q, str) and q.strip()])
        except Exception:  # noqa: BLE001 - expansion best-effort
            logger.debug("Adaptive fix query expansion failed; continuing")
        # Optional HyDE vector for the base query
        hyde_vector = None
        try:
            _check_deadline(deadline)
            if generate_hypothetical_answer is not None and hyde_embed_text is not None:
                hyde_metadata: dict[str, Any] = {}
                if self._credential_runtime is None:
                    hypo = await asyncio.to_thread(generate_hypothetical_answer, query, None, None)
                elif generate_hypothetical_answer_async is not None:
                    hypo = await generate_hypothetical_answer_async(
                        query,
                        generation_provider,
                        generation_model,
                        credential_runtime=self._credential_runtime,
                        stage_metadata=hyde_metadata,
                    )
                else:
                    raise RuntimeError("Runtime HyDE generation is unavailable")
                _check_deadline(deadline)
                vec = await hyde_embed_text(
                    hypo,
                    credential_runtime=self._credential_runtime,
                    stage_metadata=hyde_metadata,
                )
                if hyde_metadata.get("embedding_coverage") == "degraded":
                    outcome.embedding_coverage = "degraded"
                failure_code = hyde_metadata.get("failure_code")
                if failure_code in {
                    "invalid_provider_credentials",
                    "missing_provider_credentials",
                    "provider_configuration_invalid",
                    "provider_request_invalid",
                    "credential_store_unavailable",
                    "credential_scope_revoked",
                    "provider_unavailable",
                }:
                    outcome.embedding_failure_code = failure_code
                if vec:
                    hyde_vector = vec
        except Exception:  # noqa: BLE001 - HyDE best-effort
            hyde_vector = None

        # Aggregate retrieval across queries
        docs_union: dict[str, Document] = {}
        for cq in list(dict.fromkeys(candidate_queries))[:4]:  # bound rewrites
            try:
                _check_deadline(deadline)
                cur_docs = await scoped.search(
                    cq,
                    limit,
                    search_mode,
                    hybrid_alpha,
                    hyde_vector if cq == query else None,
                )
                for doc in cur_docs:
                    prev = docs_union.get(doc.id)
                    if prev is None or doc.score > prev.score:
                        docs_union[doc.id] = doc
            except (ByokResolutionError, ChatAPIError):
                raise
            except Exception as exc:  # noqa: BLE001 - per-query retrieval best-effort
                _record_embedding_degradation(outcome, exc)
                logger.debug("Adaptive per-query retrieval failed; continuing")

        merged = sorted(docs_union.values(), key=lambda doc: doc.score, reverse=True)
        return _select_diverse(merged[: limit * 2], k=limit)

    async def _recheck(
        self,
        query: str,
        new_answer: str,
        new_docs: list[Document],
        deadline: float | None,
    ) -> dict[str, Any]:
        """Judge only the replacement and the documents used to generate it."""
        # Use same runner to compute a small verification sample
        if self._claims_runner is not None:
            run2 = await _run_checker(
                self._claims_runner,
                query=query,
                answer=new_answer,
                documents=new_docs,
                claims_max=min(10, self._max_claims),
            )
            return run2 or {}
        elif _resolve_claims_engine() is not None:
            eng2, claims_handle, claims_state = await self._build_claims_engine()
            _check_deadline(deadline)
            run2 = await self._run_claims_engine_owned(
                eng2,
                claims_handle,
                claims_state,
                answer=new_answer,
                query=query,
                documents=new_docs,
                claim_extractor="auto",
                claim_verifier="hybrid",
                claims_top_k=5,
                claims_conf_threshold=0.7,
                claims_max=min(10, self._max_claims),
                retrieve_fn=None,
                nli_model=os.getenv("RAG_NLI_MODEL") or os.getenv("RAG_NLI_MODEL_PATH"),
                claims_concurrency=4,
            )
            return run2 or {}
        return {}

    async def _verify(
        self,
        query: str,
        answer: str | None,
        base_documents: list[Document],
        media_db_path: str | None,
        user_id: str | None,
        generation_model: str | None,
        generation_provider: str | None,
        existing_claims: list[dict[str, Any]] | None,
        existing_summary: dict[str, Any] | None,
        search_mode: str,
        hybrid_alpha: float,
        top_k: int,
        evidence: MediaEvidence | None,
        start_ts: float,
        deadline: float | None,
    ) -> VerificationOutcome:
        """Check original evidence and promote only positively verified repairs."""
        _check_deadline(deadline)
        outcome = VerificationOutcome(unsupported_ratio=0.0, total_claims=0, unsupported_count=0, fixed=False)

        if not isinstance(answer, str) or not answer.strip():
            observe_histogram(
                "rag_postcheck_duration_seconds", time.monotonic() - start_ts, labels={"outcome": "skipped"}
            )
            outcome.reason = "empty_answer"
            return outcome

        def scoped_media() -> MediaEvidence:
            nonlocal evidence
            if evidence is None:
                registry = None
                if MultiDatabaseRetriever is not None and media_db_path:
                    registry = MultiDatabaseRetriever(
                        {"media_db": media_db_path},
                        user_id=user_id or "0",
                        credential_runtime=self._credential_runtime,
                    )
                # Standalone callers supply only the original document selection.
                # A pipeline-owned registry carries its own, potentially wider, scope.
                selected = {_normalized_doc_key(doc) for doc in base_documents or []}
                evidence = MediaEvidence(
                    registry,
                    filter_documents=lambda docs: [doc for doc in docs if _normalized_doc_key(doc) in selected],
                )
            return evidence

        # Run or reuse claims verification
        claims_payload: list[dict[str, Any]] | None = existing_claims
        summary_payload: dict[str, Any] | None = existing_summary
        retrieval_provider_failed = False
        try:
            if claims_payload is None or summary_payload is None:
                if self._claims_runner is not None:
                    # Injectable runner (testing)
                    run = await _run_checker(
                        self._claims_runner,
                        query=query,
                        answer=answer,
                        documents=base_documents,
                        claims_max=self._max_claims,
                    )
                    claims_payload = (run or {}).get("claims")
                    summary_payload = (run or {}).get("summary")
                elif _resolve_claims_engine() is not None:
                    engine, claims_handle, claims_state = await self._build_claims_engine()

                    # Build a claim-level retrieval function
                    async def _retrieve_for_claim(
                        c_text: str, top_k: int = 5, *, top: int | None = None,
                    ) -> list[Document]:
                        nonlocal retrieval_provider_failed
                        if retrieval_provider_failed:
                            return []
                        limit = max(0, min(top if top is not None else top_k, 5))
                        try:
                            _check_deadline(deadline)
                            docs = await scoped_media().search(c_text, limit, search_mode, hybrid_alpha)
                            return docs or base_documents[:limit]
                        except (ByokResolutionError, ChatAPIError) as exc:
                            retrieval_provider_failed = True
                            _record_embedding_degradation(outcome, exc)
                            return []
                        except Exception as exc:  # noqa: BLE001 - retrieval fallback should be safe
                            _record_embedding_degradation(outcome, exc)
                            return base_documents[:limit]

                    _check_deadline(deadline)
                    run = await self._run_claims_engine_owned(
                        engine,
                        claims_handle,
                        claims_state,
                        answer=answer,
                        query=query,
                        documents=base_documents,
                        claim_extractor="auto",
                        claim_verifier="hybrid",
                        claims_top_k=5,
                        claims_conf_threshold=0.7,
                        claims_max=self._max_claims,
                        retrieve_fn=_retrieve_for_claim,
                        nli_model=os.getenv("RAG_NLI_MODEL") or os.getenv("RAG_NLI_MODEL_PATH"),
                        claims_concurrency=8,
                    )
                    claims_payload = (run or {}).get("claims")
                    summary_payload = (run or {}).get("summary")
        except LLMPolicyRefusal:
            # Moderation refused the verification call: the answer is unverified, not unsupported.
            logger.warning("Post-check claims verification refused by moderation policy")
            return outcome.unavailable("llm_policy_refused")
        except (ByokResolutionError, SummaryProviderError) as exc:
            logger.warning("Post-check claims provider unavailable")
            return outcome.unavailable(exc.code if isinstance(exc, ByokResolutionError) else "provider_unavailable")
        except Exception as e:  # noqa: BLE001 - claims verification best-effort
            if self._credential_runtime is not None:
                logger.warning("Post-check claims provider unavailable")
                return outcome.unavailable("provider_unavailable")
            logger.warning(f"Post-check claims verification failed: {_safe_exception_label(e)}")

        counts = _counts(summary_payload)
        if counts is None:
            return outcome.unavailable("invalid_verification")
        total, unsupported = counts
        if not total:
            outcome.reason = "no_claims"
            outcome.claims = claims_payload
            outcome.summary = summary_payload
            return outcome
        ratio = unsupported / total

        outcome.unsupported_ratio = ratio
        outcome.total_claims = total
        outcome.unsupported_count = unsupported
        outcome.claims = claims_payload
        outcome.summary = summary_payload

        await _record_postcheck_telemetry(user_id, total, unsupported)

        # Decide if we should attempt a repair
        if ratio <= self._threshold or self._max_retries <= 0:
            observe_histogram("rag_postcheck_duration_seconds", time.monotonic() - start_ts, labels={"outcome": "ok"})
            outcome.reason = "threshold_not_exceeded" if ratio <= self._threshold else "no_retries"
            return outcome

        # Each retry shares the original deadline.
        retries = 0
        fixed = False
        new_answer: str | None = None
        while retries < self._max_retries:
            if retrieval_provider_failed:
                outcome.reason = "retrieval_provider_unavailable"
                break

            retries += 1
            increment_counter("rag_adaptive_retries_total", 1)

            _check_deadline(deadline)
            new_docs = base_documents[:]
            limit = max(1, min(15, top_k))
            try:
                scoped = scoped_media()
                if scoped.backend is not None:
                    if not self._adv:
                        new_docs = await scoped.search(query, limit, search_mode, hybrid_alpha) or new_docs
                    else:
                        new_docs = (
                            await self._advanced_search(
                                scoped,
                                query,
                                limit,
                                search_mode,
                                hybrid_alpha,
                                generation_provider,
                                generation_model,
                                outcome,
                                deadline,
                            )
                            or new_docs
                        )
            except (ByokResolutionError, ChatAPIError) as e:
                retrieval_provider_failed = True
                _record_embedding_degradation(outcome, e)
                logger.debug("Adaptive retrieval provider unavailable; using base docs")
                new_docs = base_documents[:]
            except Exception as e:  # noqa: BLE001 - fallback to base docs
                _record_embedding_degradation(outcome, e)
                logger.debug(f"Adaptive retrieval failed; using base docs. Reason: {_safe_exception_label(e)}")
                new_docs = base_documents[:]

            if retrieval_provider_failed:
                outcome.reason = "retrieval_provider_unavailable"
                break

            _check_deadline(deadline)
            new_docs = new_docs[:5]
            # Regenerate if possible
            try:
                if AnswerGenerator is not None:
                    gen_cls = AnswerGenerator
                    gen = gen_cls(
                        model=generation_model,
                        provider=generation_provider,
                        credential_runtime=self._credential_runtime,
                    )
                    context = "\n\n".join([getattr(d, "content", "") for d in new_docs])
                    _check_deadline(deadline)
                    maybe = await gen.generate(query=query, context=context, prompt_template=None, max_tokens=500)
                    new_answer = maybe.get("answer") if isinstance(maybe, dict) else maybe
                else:
                    new_answer = None
            except LLMPolicyRefusal:
                raise  # the regenerated answer is moderated like the first: a refusal is not "regen_failed"
            except Exception as e:  # noqa: BLE001 - regeneration best-effort
                logger.debug(f"Adaptive regeneration failed: {_safe_exception_label(e)}")
                new_answer = None

            # If we couldn't regenerate, stop
            if not isinstance(new_answer, str) or not new_answer.strip():
                outcome.reason = "regen_failed"
                break

            _check_deadline(deadline)
            try:
                run2 = await self._recheck(query, new_answer, new_docs, deadline)
                sum2 = run2.get("summary")
            except LLMPolicyRefusal:
                logger.warning("Adaptive recheck refused by moderation policy")
                return outcome.unavailable("llm_policy_refused")
            except (ByokResolutionError, SummaryProviderError) as exc:
                logger.warning("Adaptive recheck provider unavailable")
                return outcome.unavailable(exc.code if isinstance(exc, ByokResolutionError) else "provider_unavailable")
            except Exception as e:  # noqa: BLE001 - recheck best-effort
                if self._credential_runtime is not None:
                    logger.warning("Adaptive recheck provider unavailable")
                    return outcome.unavailable("provider_unavailable")
                logger.debug(f"Adaptive recheck failed: {_safe_exception_label(e)}")
                return outcome.unavailable("recheck_failed")

            judgments = run2.get("claims")
            counts = recheck_counts(sum2, judgments)
            if counts is None:
                return outcome.unavailable("invalid_recheck")
            checked, rejected = counts
            if rejected < checked and rejected / checked <= self._threshold:
                outcome.original = {
                    "unsupported_ratio": ratio,
                    "total_claims": total,
                    "unsupported_count": unsupported,
                    "claims": claims_payload,
                    "summary": summary_payload,
                }
                outcome.unsupported_ratio = rejected / checked
                outcome.total_claims = checked
                outcome.unsupported_count = rejected
                outcome.claims = judgments
                outcome.summary = sum2
                outcome.documents = new_docs
                fixed = True
                break

        outcome.fixed = fixed
        if fixed and new_answer:
            outcome.new_answer = new_answer
            try:
                increment_counter("rag_adaptive_fix_success_total", 1)
            except Exception:  # noqa: BLE001 - metrics best-effort
                logger.debug("Post-generation adaptive-fix success metric failed")
            observe_histogram(
                "rag_postcheck_duration_seconds", time.monotonic() - start_ts, labels={"outcome": "fixed"}
            )
        else:
            observe_histogram(
                "rag_postcheck_duration_seconds", time.monotonic() - start_ts, labels={"outcome": "unfixed"}
            )

        return outcome


async def _record_postcheck_telemetry(user_id: str | None, total: int, unsupported: int) -> None:
    """Record post-check metrics and persist per-workspace verification counts."""
    try:
        from tldw_Server_API.app.core.Claims_Extraction.monitoring import record_postcheck_metrics

        record_postcheck_metrics(total, unsupported)
    except Exception:  # noqa: BLE001 - metrics best-effort
        logger.debug("Post-generation verifier metrics recording failed")

    if total > 0 and user_id is not None and is_routable_claims_owner_id_text(user_id):
        try:
            from tldw_Server_API.app.core.Claims_Extraction.monitoring import record_workspace_postcheck

            await asyncio.to_thread(record_workspace_postcheck, user_id, int(time.time()), total, unsupported)
        except Exception:  # noqa: BLE001 - monitoring failures must not invalidate the verification
            logger.warning("Could not persist workspace verification counts")


async def _run_checker(runner: Callable[..., Any], **kwargs: Any) -> Any:
    """Keep synchronous injected checkers off the event loop."""
    if inspect.iscoroutinefunction(runner):
        return await runner(**kwargs)
    value = await asyncio.to_thread(runner, **kwargs)
    return await value if inspect.isawaitable(value) else value


def _safe_exception_label(exc: BaseException) -> str:
    return type(exc).__name__


def _jaccard(a: str, b: str) -> float:
    try:
        sa = set((a or "").lower().split())
        sb = set((b or "").lower().split())
        if not sa or not sb:
            return 0.0
        inter = len(sa & sb)
        union = len(sa | sb)
        return float(inter) / float(union) if union else 0.0
    except Exception:  # noqa: BLE001 - best-effort similarity
        return 0.0


def _select_diverse(docs: list[Document], k: int = 10, sim_threshold: float = 0.6) -> list[Document]:
    selected: list[Document] = []
    for d in docs:
        if len(selected) >= k:
            break
        # Keep if sufficiently different from all selected
        if all(_jaccard(getattr(d, 'content', ''), getattr(s, 'content', '')) < sim_threshold for s in selected):
            selected.append(d)
    # If selection too small, pad with top docs
    if len(selected) < min(k, len(docs)):
        seen = {getattr(x, 'id', '') for x in selected}
        for d in docs:
            if len(selected) >= k:
                break
            if getattr(d, 'id', '') not in seen:
                selected.append(d)
                seen.add(getattr(d, 'id', ''))
    return selected
