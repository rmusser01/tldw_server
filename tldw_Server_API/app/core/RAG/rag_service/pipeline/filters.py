"""filters code moved from unified_pipeline.py (TASK-13950.24)."""

import asyncio
import inspect
import time
from collections import Counter
from typing import TYPE_CHECKING, Any

from tldw_Server_API.app.core.RAG.rag_service import unified_pipeline as up

from ..request_resolution import DocumentPrincipal
from .run_config import RagRunConfig, SafetyOptions
from .run_state import EarlyReturn

if TYPE_CHECKING:
    from .run_state import PipelineState


def apply_content_filters(rcfg: RagRunConfig, state: "PipelineState") -> None:
    """Instruction-injection filtering, the chunk-type filter and content policy sanitation."""
    if rcfg.safety.enable_injection_filter and state.result.documents:
        inj_start = time.time()
        try:
            if up.downweight_injection_docs:
                summary = up.downweight_injection_docs(
                    state.result.documents, strength=float(rcfg.safety.injection_filter_strength or 0.5)
                )
                state.result.metadata.setdefault("injection_filter", {})
                state.result.metadata["injection_filter"].update(
                    {
                        "affected": int(summary.get("affected", 0)),
                        "total": int(summary.get("total", len(state.result.documents))),
                        "strength": float(rcfg.safety.injection_filter_strength or 0.5),
                    }
                )
                # Optional metric
                try:
                    from tldw_Server_API.app.core.Metrics.metrics_manager import increment_counter

                    if int(summary.get("affected", 0)) > 0:
                        increment_counter(
                            "rag_injection_chunks_downweighted_total", int(summary.get("affected", 0))
                        )
                except (ImportError, RuntimeError, TypeError, ValueError):
                    pass
            else:
                state.result.errors.append("Injection filter module not available")
        except (
            AttributeError,
            ConnectionError,
            OSError,
            RuntimeError,
            TypeError,
            ValueError,
            asyncio.TimeoutError,
        ) as e:
            state.result.errors.append(f"Injection filtering failed: {str(e)}")
        finally:
            state.result.timings["injection_filter"] = time.time() - inj_start

    # ========== OPTIONAL CHUNK TYPE FILTER (metadata-based) ==========
    if rcfg.processing.chunk_type_filter and state.result.documents:
        try:
            allowed: set[str] = set()
            for t in rcfg.processing.chunk_type_filter:
                norm = up._normalize_chunk_type_value(t)
                if norm:
                    allowed.add(norm)
            before_count = len(state.result.documents)
            filtered_docs = []
            for d in state.result.documents:
                # Whole text records (notes, chats, cards) have no chunk
                # annotation. They remain text, including in the UI default
                # filter; an explicitly typed chunk still keeps its type.
                raw_type = (d.metadata or {}).get("chunk_type")
                doc_type = up._normalize_chunk_type_value(raw_type if raw_type is not None else "text")
                if doc_type and doc_type in allowed:
                    filtered_docs.append(d)
            state.result.documents = filtered_docs
            state.result.metadata["chunk_type_filter_before"] = before_count
            state.result.metadata["chunk_type_filter_after"] = len(state.result.documents)
        except (AttributeError, TypeError, ValueError):
            pass

    # ========== CONTENT POLICY FILTERS & SANITATION ==========
    if state.result.documents:
        try:
            # OCR gating
            if rcfg.safety.ocr_confidence_threshold is not None:
                try:
                    from tldw_Server_API.app.core.Metrics.metrics_manager import increment_counter

                    dropped = up.gate_docs_by_ocr_confidence(state.result.documents, float(rcfg.safety.ocr_confidence_threshold))
                    if dropped > 0:
                        increment_counter("rag_ocr_dropped_docs_total", dropped)
                except (ImportError, RuntimeError, TypeError, ValueError):
                    pass
            # HTML sanitation
            if rcfg.safety.enable_html_sanitizer:
                sanitized = 0
                for d in state.result.documents or []:
                    try:
                        before = d.content or ""
                        after = up.sanitize_html_allowlist(before, rcfg.safety.html_allowed_tags, rcfg.safety.html_allowed_attrs)
                        if after != before:
                            d.content = after
                            sanitized += 1
                    except (AttributeError, TypeError, ValueError):
                        continue
                try:
                    if sanitized > 0:
                        from tldw_Server_API.app.core.Metrics.metrics_manager import increment_counter

                        increment_counter("rag_sanitized_docs_total", sanitized)
                except (ImportError, RuntimeError, TypeError, ValueError):
                    pass
            # Content policy (PII/PHI)
            if rcfg.safety.enable_content_policy_filter:
                summary = up.apply_content_policy(
                    state.result.documents,
                    policy_types=(rcfg.safety.content_policy_types or ["pii"]),
                    mode=str(rcfg.safety.content_policy_mode or "redact"),
                )
                state.result.metadata.setdefault("content_policy", {})
                state.result.metadata["content_policy"].update(
                    {
                        "enabled": True,
                        "types": rcfg.safety.content_policy_types or ["pii"],
                        "mode": rcfg.safety.content_policy_mode,
                        "affected": int(summary.get("affected", 0)),
                        "dropped": int(summary.get("dropped", 0)),
                    }
                )
                try:
                    from tldw_Server_API.app.core.Metrics.metrics_manager import increment_counter

                    if int(summary.get("affected", 0)) > 0:
                        increment_counter(
                            "rag_policy_filtered_chunks_total",
                            int(summary.get("affected", 0)),
                            labels={"mode": str(rcfg.safety.content_policy_mode or "redact")},
                        )
                except (ImportError, RuntimeError, TypeError, ValueError):
                    pass
        except (AttributeError, RuntimeError, TypeError, ValueError):
            # Non-fatal: continue
            pass


async def _await_if_needed(value: Any) -> Any:
    """Both legacy and current security adapters may be asynchronous."""
    return await value if inspect.isawaitable(value) else value


def _safe_match(match: Any) -> dict[str, Any]:
    """Expose only the match category and positional diagnostics."""
    row = match.to_dict() if hasattr(match, "to_dict") else match
    if not isinstance(row, dict) or not isinstance(row.get("type"), str):
        raise ValueError("Invalid detection result")
    safe = {"type": row["type"]}
    for key in ("start", "end", "length", "confidence"):
        if isinstance(row.get(key), (int, float)):
            safe[key] = row[key]
    return safe


async def _visible_matches(policy: Any, texts: list[str]) -> list[list[dict[str, Any]]]:
    """Detect only in retained documents, using original text for offsets."""
    if not texts:
        return []
    batch = getattr(policy, "detect_pii_batch", None)
    if callable(batch):
        rows = list(await _await_if_needed(batch(texts)))
    else:
        detect = policy.pii_detector.detect_pii
        rows = [await _await_if_needed(detect(text)) for text in texts]
    if len(rows) != len(texts):
        raise ValueError("Incomplete detection result")
    return [[_safe_match(match) for match in row] for row in rows]


async def _filter_payloads(policy: Any, docs: list[Any], user_id: str, level: Any, mask: bool) -> list[Any]:
    """Run the payload adapter and accept only complete rows from this page."""
    filter_documents = getattr(policy, "filter_documents_async", None) or policy.filter_documents
    serialized = [
        {"id": doc.id, "content": doc.content, "metadata": dict(doc.metadata or {}), "_document_ref": doc}
        for doc in docs
    ]
    filtered = await _await_if_needed(
        filter_documents(serialized, user_id=user_id, max_sensitivity=level, mask_pii=mask)
    )
    visible = []
    allowed = {id(doc) for doc in docs}
    for payload in up._coerce_security_filter_sequence(filtered, description="payload sequence"):
        doc = payload["_document_ref"]
        if id(doc) not in allowed or not isinstance(payload["content"], str):
            raise ValueError("Invalid document from filter")
        doc.content = payload["content"]
        doc.metadata = {**(doc.metadata or {}), **(payload.get("metadata") or {})}
        for key in ("pii_masked", "pii_types"):
            if key in payload:
                doc.metadata[key] = payload[key]
        visible.append(doc)
    return visible


def _request_principal(state: "PipelineState") -> DocumentPrincipal:
    """Use a transport-bound principal or a verified ambient content scope."""
    if state.authorization_cache_error in {"malformed", "user_mismatch"}:
        raise ValueError("Invalid content scope")
    principal = state.prepared_request().document_principal
    scope = state.authorization_cache_scope
    if scope and scope["user_id"] is not None:
        actor = str(scope["user_id"])
        if principal is None:
            return DocumentPrincipal(actor, "admin" if scope["is_admin"] else "guest")
        if principal.user_id != actor:
            raise ValueError("Mismatched content scope")
    return principal or DocumentPrincipal("anonymous", "guest")


async def _visible_documents(
    policy: Any, principal: DocumentPrincipal, docs: list[Any], level: Any, mask: bool
) -> list[Any]:
    """Apply request-local RBAC and the explicit ceiling before publication."""
    legacy = getattr(policy, "filter_by_sensitivity", None)
    if not callable(legacy):
        bind = getattr(policy, "bind_document_policy", None)
        if callable(bind):
            bind(principal.user_id, principal.role, [doc.id for doc in docs])
        return await _filter_payloads(policy, docs, principal.user_id, level, mask)

    filtered = await _await_if_needed(legacy(docs, max_level=level))
    visible = up._coerce_security_filter_sequence(filtered, description="document sequence")
    if mask:
        for doc in visible:
            redacted = await _await_if_needed(policy.redact_pii(doc.content))
            if not isinstance(redacted, str):
                raise ValueError("Incomplete masking result")
            doc.content = redacted
    return visible


def _document_key(doc: Any) -> tuple[int, str, str]:
    """Only reuse a check for the same retained object, ID and already-masked text."""
    return id(doc), doc.id, doc.content


async def _check_new_documents(
    state: "PipelineState", docs: list[Any], safety: SafetyOptions
) -> dict[tuple[int, str, str], list[dict[str, Any]]]:
    """Check only additions, keeping audit writes and masking once per retained document."""
    principal = _request_principal(state)
    levels = ("public", "internal", "confidential", "restricted")
    role = ("guest", "employee", "manager", "admin").index(principal.role)
    level = levels[min(role, levels.index(safety.sensitivity_level))]
    ceiling = getattr(up.SensitivityLevel, level.upper())
    policy = up.SecurityFilter()
    originals = {id(doc): doc.content for doc in docs}
    visible = await _visible_documents(policy, principal, docs, ceiling, safety.redact_pii)
    if any(id(doc) not in originals for doc in visible):
        raise ValueError("Unexpected filter result")
    if safety.detect_pii:
        rows = await _visible_matches(policy, [originals[id(doc)] for doc in visible])
        return {_document_key(doc): row for doc, row in zip(visible, rows, strict=True)}
    return {_document_key(doc): [] for doc in visible}


async def filter_candidate_documents(
    rcfg: RagRunConfig,
    state: "PipelineState",
    docs: list[Any],
) -> list[Any]:
    """Filter secondary-retrieval candidates through workspace and security policy before LLM use."""
    safety = rcfg.safety
    if not safety.enable_security_filter or not docs:
        return list(docs)

    error = "Security filter failed"
    incoming = list(docs)
    retained: list[Any] = []
    try:
        workspace_filtered, filtered_artifact_counts = up._filter_workspace_artifacts(
            incoming,
            workspace_id=state.workspace_id,
        )
        for source, count in filtered_artifact_counts.items():
            state.cumulative_filtered_artifact_counts[source] = (
                state.cumulative_filtered_artifact_counts.get(source, 0) + count
            )
        incoming = workspace_filtered
        known = state.security_page
        additions = [doc for doc in incoming if _document_key(doc) not in known]
        if safety.sensitivity_level not in ("public", "internal", "confidential", "restricted"):
            error = "Security filter failed: Invalid sensitivity_level"
            raise ValueError(error)
        if additions:
            known.update(await _check_new_documents(state, additions, safety))
        retained = [doc for doc in incoming if _document_key(doc) in known]
        return retained
    except Exception as exc:  # noqa: BLE001 - an optional adapter must never fail open
        discarded = Counter(up._document_canonical_source(doc) for doc in state.result.documents)
        state.security_excluded_counts.update(discarded)
        state.result.documents = []
        state.result.errors.append(error)
        state.result.generated_answer = None
        if safety.detect_pii:
            state.result.security_report = {"pii_detected": []}
        else:
            state.result.security_report = None
        up.logger.warning("RAG security filter failed ({})", type(exc).__name__)
        raise EarlyReturn from None
    finally:
        counts = Counter(up._document_canonical_source(doc) for doc in incoming)
        state.security_excluded_counts.update(
            counts - Counter(up._document_canonical_source(doc) for doc in retained)
        )
        state.result.metadata["security_filter"] = {
            "excluded_count": sum(state.security_excluded_counts.values()),
            "retained_count": len(state.result.documents),
        }


async def apply_security_filter(rcfg: RagRunConfig, state: "PipelineState") -> None:
    """Publish a protected page only after every new or changed document passes."""
    safety = rcfg.safety
    if not safety.enable_security_filter:
        return
    if safety.detect_pii:
        state.result.security_report = {"pii_detected": []}
    if not state.result.documents:
        return

    start = time.time()
    error = "Security filter failed"
    incoming = state.result.documents
    try:
        state.apply_workspace_filtering_to_result()
        incoming = state.result.documents
        state.result.documents = []
        known = state.security_page
        additions = [doc for doc in incoming if _document_key(doc) not in known]
        if safety.sensitivity_level not in ("public", "internal", "confidential", "restricted"):
            error = "Security filter failed: Invalid sensitivity_level"
            raise ValueError(error)
        if additions:
            known.update(await _check_new_documents(state, additions, safety))
        visible = [doc for doc in incoming if _document_key(doc) in known]
        state.security_page = {_document_key(doc): known[_document_key(doc)] for doc in visible}
        if safety.detect_pii:
            rows = [known[_document_key(doc)] for doc in visible]
            state.result.security_report = {"pii_detected": rows}
        state.result.documents = visible
    except Exception as exc:  # noqa: BLE001 - an optional adapter must never fail open
        state.result.documents = []
        state.result.errors.append(error)
        state.result.generated_answer = None
        up.logger.warning("RAG security filter failed ({})", type(exc).__name__)
        raise EarlyReturn from None
    finally:
        counts = Counter(up._document_canonical_source(doc) for doc in incoming)
        retained = state.result.documents
        state.security_excluded_counts.update(counts - Counter(up._document_canonical_source(doc) for doc in retained))
        state.result.metadata["security_filter"] = {
            "excluded_count": sum(state.security_excluded_counts.values()),
            "retained_count": len(retained),
        }
        timings = state.result.timings
        timings["security_filter"] = timings.get("security_filter", 0.0) + (time.time() - start)
