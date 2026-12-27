"""
usage_tracker.py

Async helpers to log per-request LLM usage and compute costs.
Integrates with AuthNZ DatabasePool for both SQLite and Postgres.
"""

from __future__ import annotations

import asyncio
import hashlib
import hmac
import json
import os
import re
import threading
import uuid
from collections.abc import Mapping
from datetime import date, datetime, timezone
from sqlite3 import Error as SQLiteError
from typing import Any, Literal

from cachetools import LRUCache  # type: ignore[import-untyped]  # cachetools ships its stubs separately.
from loguru import logger

from tldw_Server_API.app.core.AuthNZ.database import DatabasePool, get_db_pool
from tldw_Server_API.app.core.AuthNZ.ip_allowlist import resolve_client_ip
from tldw_Server_API.app.core.AuthNZ.repos.usage_repo import AuthnzUsageRepo
from tldw_Server_API.app.core.AuthNZ.settings import get_settings
from tldw_Server_API.app.core.LLM_Calls.anthropic_model_ids import canonical_anthropic_model_id
from tldw_Server_API.app.core.LLM_Calls.provider_identity import canonical_provider_name
from tldw_Server_API.app.core.Metrics import increment_counter

from .llm_usage_normalizer import NormalizedLLMUsage, has_disjoint_cache_tokens, normalize_llm_usage
from .pricing_catalog import get_pricing_catalog

try:  # pragma: no cover - ledger optional during upgrades/tests
    from tldw_Server_API.app.core.DB_Management.Resource_Daily_Ledger import (  # type: ignore
        LedgerEntry,
        ResourceDailyLedger,
    )
except ImportError:  # pragma: no cover - safe fallback
    LedgerEntry = None  # type: ignore
    ResourceDailyLedger = None  # type: ignore

_USAGE_NONCRITICAL_EXCEPTIONS = (
    OSError,
    RuntimeError,
    SQLiteError,
    TimeoutError,
    TypeError,
    ValueError,
)


class _TokenBackfillCache:
    """Bound successful checks to one ledger and UTC day without locking during I/O."""

    def __init__(self, limit: int = 4096) -> None:
        self._lock = threading.Lock()
        self._owner: tuple[ResourceDailyLedger, date] | None = None
        self.completed: LRUCache[str, bool] = LRUCache(maxsize=limit)

    def contains(self, owner: tuple[ResourceDailyLedger, date], key: str) -> bool:
        """Discard stale checks when storage changes or UTC rolls over."""
        with self._lock:
            if self._owner != owner:
                self.completed.clear()
                self._owner = owner
            return bool(self.completed.get(key, False))

    def record(self, owner: tuple[ResourceDailyLedger, date], key: str) -> None:
        """Ignore late completions from an earlier day or a replaced ledger."""
        with self._lock:
            if self._owner == owner:
                self.completed[key] = True


_tokens_daily_ledger: ResourceDailyLedger | None = None  # type: ignore[name-defined]
_tokens_daily_ledger_lock = asyncio.Lock()
_token_backfills = _TokenBackfillCache()


_FailureStage = Literal["prepare", "pool", "write", "ledger"]


def _record_usage_failure(stage: _FailureStage) -> None:
    """Count failed accounting stages without request, identity or error labels."""
    try:
        increment_counter("llm_usage_failures_total", labels={"stage": stage})
    except Exception:
        # Reporting a failure must not turn it into a failed model call.
        logger.debug("LLM usage failure counter unavailable")


def _safe_exception_type(exc: BaseException) -> str:
    """Return a log-safe exception type label without exception details."""
    return type(exc).__name__


async def _get_tokens_daily_ledger() -> ResourceDailyLedger | None:
    global _tokens_daily_ledger
    if ResourceDailyLedger is None or LedgerEntry is None:
        return None
    if _tokens_daily_ledger is not None:
        return _tokens_daily_ledger
    async with _tokens_daily_ledger_lock:
        if _tokens_daily_ledger is not None:
            return _tokens_daily_ledger
        try:
            ledger = ResourceDailyLedger()  # type: ignore[call-arg]
            await ledger.initialize()
            _tokens_daily_ledger = ledger
            return ledger
        except _USAGE_NONCRITICAL_EXCEPTIONS:  # pragma: no cover - defensive
            _record_usage_failure("ledger")
            logger.debug("LLM usage ResourceDailyLedger init failed; tokens/day caps disabled")
            _tokens_daily_ledger = None
            return None


async def _backfill_token_day(ledger: ResourceDailyLedger, scope: str, value: str, day: date, now: datetime) -> None:
    """Seed only the gap for this UTC day. The ledger identity survives cache eviction."""
    key = f"{scope}:{value}:{day.isoformat()}"
    owner = (ledger, now.date())
    if _token_backfills.contains(owner, key):
        return

    repo = AuthnzUsageRepo(await get_db_pool())
    if scope == "user":
        summary = await repo.summarize_user_day(user_id=int(value), day=day)
    else:
        summary = await repo.summarize_key_day(key_id=int(value), day=day)
    legacy_total = int(summary["tokens"])
    used = await ledger.total_for_day(
        entity_scope=scope, entity_value=value, category="tokens", day_utc=day.isoformat()
    )
    delta = legacy_total - int(used)
    if delta > 0:
        # A duplicate is a successful replay of the already durable charge.
        await ledger.add(
            LedgerEntry(
                entity_scope=scope,
                entity_value=value,
                category="tokens",
                units=delta,
                op_id=f"tokens-legacy:{key}",
                occurred_at=now.replace(year=day.year, month=day.month, day=day.day),
            )
        )

    _token_backfills.record(owner, key)


async def backfill_legacy_tokens_to_ledger(
    *,
    entity_scope: str,
    entity_value: str,
    day_utc: str | None = None,
) -> None:
    """Preserve in-progress Resource Governor token caps during upgrades.

    An unavailable ledger or failed migration leaves the next request free to
    retry. Explicit historical requests affect only their specified UTC day.
    """
    if ResourceDailyLedger is None or LedgerEntry is None:
        return
    scope = str(entity_scope or "").strip()
    value = str(entity_value or "").strip()
    if scope not in {"user", "api_key"} or not value:
        return
    try:
        # Only numeric user and API key IDs map to the legacy usage log.
        int(value)
        requested = date.fromisoformat(day_utc) if day_utc is not None else None
    except (TypeError, ValueError):
        return

    try:
        ledger = await _get_tokens_daily_ledger()
        if ledger is None:
            return
        now = datetime.now(timezone.utc)
        await _backfill_token_day(ledger, scope, value, requested or now.date(), now)
        if requested is None:
            # Check once more if a live admission crossed midnight during I/O.
            finished = datetime.now(timezone.utc)
            if finished.date() != now.date():
                await _backfill_token_day(ledger, scope, value, finished.date(), finished)
    except asyncio.CancelledError:
        raise
    except Exception as exc:
        # The optional migration must not interrupt admission on either backend.
        logger.debug("Legacy token backfill unavailable; exception_type={}", _safe_exception_type(exc))


def _enabled() -> bool:
    try:
        settings = get_settings()
        val = getattr(settings, "LLM_USAGE_ENABLED", True)
        # Allow env to override
        env_val = os.getenv("LLM_USAGE_ENABLED")
        if env_val is not None:
            return str(env_val).strip().lower() in {"true", "1", "yes", "y", "on"}
        return bool(val)
    except _USAGE_NONCRITICAL_EXCEPTIONS:
        return True


def _derive_request_remote_ip(request: Any, settings: Any) -> str | None:
    try:
        resolved = resolve_client_ip(request, settings)
        if resolved:
            text = str(resolved).strip()
            return text or None
    except Exception:
        resolved = None
    try:
        peer = getattr(getattr(request, "client", None), "host", None)
        if peer:
            text = str(peer).strip()
            return text or None
    except Exception:
        peer = None
    return None


def _derive_request_user_agent(request: Any) -> str | None:
    try:
        headers = getattr(request, "headers", None)
        if headers is None:
            return None
        ua = headers.get("user-agent") or headers.get("User-Agent")
        if ua is None:
            return None
        text = str(ua).strip()
        return text or None
    except Exception:
        return None


def _apply_pii_settings_to_meta(
    *,
    remote_ip: str | None,
    user_agent: str | None,
    settings: Any,
) -> tuple[str | None, str | None]:
    if bool(getattr(settings, "USAGE_LOG_DISABLE_META", False)):
        return None, None
    if not bool(getattr(settings, "PII_REDACT_LOGS", False)):
        return remote_ip, user_agent

    ip_out: str | None
    salt = getattr(settings, "API_KEY_PEPPER", None) or getattr(settings, "JWT_SECRET_KEY", None)
    if remote_ip:
        if salt:
            try:
                digest = hmac.new(
                    str(salt).encode("utf-8"),
                    str(remote_ip).encode("utf-8"),
                    hashlib.sha256,
                ).hexdigest()
                ip_out = f"hash:{digest[:16]}"
            except Exception:
                ip_out = "redacted"
        else:
            ip_out = "redacted"
    else:
        ip_out = None
    # Preserve usage_log behavior: suppress user agent when PII redaction is enabled.
    return ip_out, ""


# Anthropic bills these request options above list price, on every token category, and they stack with each other and
# with the cache rates (platform.claude.com/docs/en/about-claude/pricing: "Fast mode pricing", "Data residency pricing").
# Fast mode trusts the usage block: the API only reports speed "fast" on a call that used it.
ANTHROPIC_FAST_MODE_MULTIPLIER = 2.0
ANTHROPIC_US_ONLY_MULTIPLIER = 1.1
# US-only costs 1.1x on Claude 4.6 and later only. platform.claude.com/docs/en/manage-claude/data-residency: requests
# with inference_geo "on Claude Opus 4.5, Claude Sonnet 4.5 (deprecated), Claude Haiku 4.5, or earlier models return
# a 400 error", "Older models: ... Standard pricing applies", and a workspace migrated from the legacy US-only opt-out
# (default_inference_geo "us") is billed standard on them ("Legacy models are unaffected"). So a usage block that
# reports "us" for one of these IDs is costed at list price. Any other model, including a new family, pays the 1.1x.
_ANTHROPIC_STANDARD_PRICED_GEO = re.compile(
    r"^claude-(?:(?:opus|sonnet|haiku)-4(?:-[0-5])?(?:-\d{8})?$|[0-3](?:[-.]|$)|instant)"
)
# Anthropic's Batch API: "a 50 percent discount on both input and output tokens", and the cache multipliers "stack
# with other pricing modifiers, including the Batch API discount and data residency" (same page). Every row of its
# batch table is half the list row, so one multiplier on every category, applied when usage.service_tier is "batch".
ANTHROPIC_BATCH_MULTIPLIER = 0.5


def compute_costs(
    provider: str,
    model: str,
    prompt_tokens: int,
    completion_tokens: int,
    *,
    cache_read_input_tokens: int = 0,
    cache_write_input_tokens: int = 0,
    billable_input_tokens: int | None = None,
    cache_write_1h_input_tokens: int = 0,
    speed: str | None = None,
    inference_geo: str | None = None,
    service_tier: str | None = None,
    reported_cost_usd: float | None = None,
) -> tuple[float, float, float, bool]:
    """
    Compute (prompt_cost, completion_cost, total_cost, estimated)
    given provider, model and token counts.

    ``cache_write_1h_input_tokens`` is the share of the cache writes made with a
    1-hour TTL; it costs the entry's ``cache_write_1h`` rate (falling back to
    ``cache_write``), the rest of the writes the ``cache_write`` rate.
    ``speed="fast"`` and ``inference_geo="us"`` (Anthropic; US-only on Claude
    4.6 and later models only) multiply every
    category by 2 and 1.1.
    ``service_tier`` is the tier the provider reports: an entry's
    ``service_tiers`` rates for it apply (OpenAI), Anthropic's ``batch`` halves
    every category, and any other tier costs the standard rates.
    ``reported_cost_usd`` (OpenRouter's own bill) is the total cost, split
    between prompt and completion in the catalog's proportions.
    """
    catalog = get_pricing_catalog()
    prompt_total = max(0, int(prompt_tokens or 0))
    tier = (service_tier or "").strip().lower()
    # The whole prompt, cache tokens included (ADR-075), picks a long-prompt price tier.
    rates, est = catalog.get_rate_details(provider, model, prompt_tokens=prompt_total, service_tier=tier)
    in_per_1k = rates["prompt"]
    out_per_1k = rates["completion"]
    completion_total = max(0, int(completion_tokens or 0))
    cache_read = min(max(0, int(cache_read_input_tokens or 0)), prompt_total)
    cache_write = min(max(0, int(cache_write_input_tokens or 0)), max(0, prompt_total - cache_read))
    cache_write_1h = min(max(0, int(cache_write_1h_input_tokens or 0)), cache_write)

    if "cache_read" not in rates and "cache_write" not in rates:
        prompt_cost = (prompt_total / 1000.0) * in_per_1k
    else:
        if billable_input_tokens is None:
            normal_input = max(0, prompt_total - cache_read - cache_write)
        else:
            max_normal_input = max(0, prompt_total - cache_read - cache_write)
            normal_input = min(max(0, int(billable_input_tokens or 0)), max_normal_input)
        cache_read_rate = rates.get("cache_read", in_per_1k)
        cache_write_rate = rates.get("cache_write", in_per_1k)
        cache_write_1h_rate = rates.get("cache_write_1h", cache_write_rate)
        prompt_cost = (
            (normal_input / 1000.0) * in_per_1k
            + (cache_read / 1000.0) * cache_read_rate
            + ((cache_write - cache_write_1h) / 1000.0) * cache_write_rate
            + (cache_write_1h / 1000.0) * cache_write_1h_rate
        )
    multiplier = 1.0
    if (speed or "").lower() == "fast":
        multiplier *= ANTHROPIC_FAST_MODE_MULTIPLIER
    if (inference_geo or "").lower() == "us" and not _ANTHROPIC_STANDARD_PRICED_GEO.match(
        canonical_anthropic_model_id((model or "").strip().lower())
    ):
        multiplier *= ANTHROPIC_US_ONLY_MULTIPLIER
    if tier == "batch" and canonical_provider_name(provider or "") == "anthropic":
        multiplier *= ANTHROPIC_BATCH_MULTIPLIER
    prompt_cost *= multiplier
    completion_cost = (completion_total / 1000.0) * out_per_1k * multiplier
    if reported_cost_usd is not None:
        # The provider's own bill wins; the catalog only splits it between prompt and completion.
        catalog_total = prompt_cost + completion_cost
        prompt_share = prompt_cost / catalog_total if catalog_total > 0 else 1.0
        total = float(reported_cost_usd)
        return total * prompt_share, total * (1.0 - prompt_share), total, False
    total_cost = prompt_cost + completion_cost
    return prompt_cost, completion_cost, total_cost, est


async def log_llm_usage(
    *,
    user_id: int | None,
    key_id: int | None,
    endpoint: str,
    operation: str,
    provider: str,
    model: str,
    status: int,
    latency_ms: int,
    prompt_tokens: int,
    completion_tokens: int,
    total_tokens: int | None = None,
    currency: str = "USD",
    operation_id: str | None = None,
    request_id: str | None = None,
    estimated: bool | None = None,
    request: Any | None = None,
    remote_ip: str | None = None,
    user_agent: str | None = None,
    token_name: str | None = None,
    conversation_id: str | None = None,
    usage_metadata: Mapping[str, Any] | None = None,
    normalized_usage: NormalizedLLMUsage | None = None,
    choice_count: int | None = None,
    estimate_source: str | None = None,
    prompt_fingerprint: str | None = None,
    prompt_fingerprint_version: str | None = None,
    world_book_fingerprint: str | None = None,
    credential_source: str | None = None,
) -> None:
    """
    Insert a single llm_usage_log row. Computes costs if needed.

    Internal callers that already measured this response may pass the trusted
    normalized_usage result alongside the corresponding usage_metadata.
    Pass a trusted server-generated ``operation_id`` only when retrying the same
    token charge. Each call still records its own usage log for tracing.

    ``credential_source`` is whose provider key the call used (``user``,
    ``team``, ``org``, ``server_default``), or None when unknown; the LLM quota
    counters leave ``user`` rows out. This function is best-effort and should
    never raise; errors are logged.
    """
    stage: _FailureStage = "prepare"
    try:
        if not _enabled():
            return
        pt = int(prompt_tokens or 0)
        ct = int(completion_tokens or 0)
        tt = int(total_tokens) if total_tokens is not None else pt + ct
        resolved_estimate_source = estimate_source
        if resolved_estimate_source is None:
            resolved_estimate_source = "provider_usage" if usage_metadata is not None else "missing_usage"
        normalized_usage = normalized_usage or normalize_llm_usage(
            provider=provider,
            usage=usage_metadata,
            prompt_tokens=pt,
            completion_tokens=ct,
            total_tokens=tt,
            choice_count=choice_count,
            estimate_source=resolved_estimate_source,
        )
        # Native Messages callers may supply the uncached input count. Use
        # the same whole prompt for pricing, persisted usage and daily totals.
        if has_disjoint_cache_tokens(usage_metadata):
            pt = normalized_usage.input_tokens
            ct = normalized_usage.output_tokens
            tt = normalized_usage.total_tokens
        raw_usage_metadata_json = None
        if usage_metadata is not None:
            raw_usage_metadata_json = json.dumps(
                dict(normalized_usage.raw_usage_metadata),
                sort_keys=True,
                separators=(",", ":"),
                default=str,
            )

        p_cost, c_cost, t_cost, est_flag = compute_costs(
            provider,
            model,
            pt,
            ct,
            cache_read_input_tokens=normalized_usage.cache_read_input_tokens,
            cache_write_input_tokens=normalized_usage.cache_write_input_tokens,
            billable_input_tokens=normalized_usage.billable_input_tokens,
            cache_write_1h_input_tokens=normalized_usage.cache_write_1h_input_tokens,
            speed=normalized_usage.speed,
            inference_geo=normalized_usage.inference_geo,
            service_tier=normalized_usage.service_tier,
            reported_cost_usd=normalized_usage.reported_cost_usd,
        )
        if estimated is None:
            estimated = est_flag or normalized_usage.estimate_source != "provider_usage"

        settings = get_settings()
        effective_remote_ip = remote_ip
        effective_user_agent = user_agent
        if request is not None:
            if effective_remote_ip is None:
                effective_remote_ip = _derive_request_remote_ip(request, settings)
            if effective_user_agent is None:
                effective_user_agent = _derive_request_user_agent(request)
        effective_remote_ip, effective_user_agent = _apply_pii_settings_to_meta(
            remote_ip=effective_remote_ip,
            user_agent=effective_user_agent,
            settings=settings,
        )

        # Record cost and tokens in Prometheus metrics (best-effort)
        try:
            increment_counter(
                "llm_cost_dollars",
                float(t_cost),
                labels={"provider": str(provider or "unknown"), "model": str(model or "unknown")},
            )
            # Per-operation breakdowns are low-cardinality enough for metrics;
            # user-level usage remains available in the durable usage log.
            if operation:
                increment_counter(
                    "llm_cost_dollars_by_operation",
                    float(t_cost),
                    labels={
                        "provider": str(provider or "unknown"),
                        "model": str(model or "unknown"),
                        "operation": str(operation or ""),
                    },
                )
            if pt:
                increment_counter(
                    "llm_tokens_used_total",
                    float(pt),
                    labels={"provider": str(provider or "unknown"), "model": str(model or "unknown"), "type": "prompt"},
                )
                if operation:
                    increment_counter(
                        "llm_tokens_used_total_by_operation",
                        float(pt),
                        labels={
                            "provider": str(provider or "unknown"),
                            "model": str(model or "unknown"),
                            "type": "prompt",
                            "operation": str(operation or ""),
                        },
                    )
            if ct:
                increment_counter(
                    "llm_tokens_used_total",
                    float(ct),
                    labels={"provider": str(provider or "unknown"), "model": str(model or "unknown"), "type": "completion"},
                )
                if operation:
                    increment_counter(
                        "llm_tokens_used_total_by_operation",
                        float(ct),
                        labels={
                            "provider": str(provider or "unknown"),
                            "model": str(model or "unknown"),
                            "type": "completion",
                            "operation": str(operation or ""),
                        },
                    )
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            # Metrics must never impact request flow
            logger.debug(f"LLM usage metrics update skipped/failed; exception_type={_safe_exception_type(exc)}")

        stage = "pool"
        db_pool: DatabasePool = await get_db_pool()
        stage = "write"
        repo = AuthnzUsageRepo(db_pool)
        effective_token_name = token_name
        try:
            if not effective_token_name and key_id is not None:
                effective_token_name = await repo.get_api_key_name(key_id=int(key_id))
        except Exception as exc:
            logger.debug(f"LLM usage API key name lookup skipped/failed; exception_type={_safe_exception_type(exc)}")
            effective_token_name = token_name
        await repo.insert_llm_usage_log(
            user_id=user_id,
            key_id=key_id,
            endpoint=endpoint,
            operation=operation,
            provider=provider,
            model=model,
            status=int(status),
            latency_ms=int(latency_ms),
            prompt_tokens=pt,
            completion_tokens=ct,
            total_tokens=tt,
            prompt_cost_usd=float(p_cost),
            completion_cost_usd=float(c_cost),
            total_cost_usd=float(t_cost),
            currency=currency,
            estimated=bool(estimated),
            request_id=request_id,
            remote_ip=effective_remote_ip,
            user_agent=effective_user_agent,
            token_name=effective_token_name,
            conversation_id=(str(conversation_id).strip() if conversation_id is not None else None),
            cached_input_tokens=normalized_usage.cached_input_tokens,
            cache_write_input_tokens=normalized_usage.cache_write_input_tokens,
            cache_read_input_tokens=normalized_usage.cache_read_input_tokens,
            billable_input_tokens=normalized_usage.billable_input_tokens,
            reasoning_tokens=normalized_usage.reasoning_tokens,
            choice_count=normalized_usage.choice_count,
            estimate_source=normalized_usage.estimate_source,
            prompt_fingerprint=prompt_fingerprint,
            prompt_fingerprint_version=prompt_fingerprint_version,
            world_book_fingerprint=world_book_fingerprint,
            raw_usage_metadata_json=raw_usage_metadata_json,
            credential_source=credential_source,
        )

        # Shadow-write daily token usage into the shared ResourceDailyLedger so
        # ResourceGovernor can enforce tokens-per-day caps cross-module.
        try:
            if tt > 0:
                ledger = await _get_tokens_daily_ledger()
                if ledger is not None and LedgerEntry is not None:
                    entity_scope = None
                    entity_value = None
                    try:
                        if user_id is not None:
                            entity_scope = "user"
                            entity_value = str(int(user_id))
                        elif key_id is not None:
                            entity_scope = "api_key"
                            entity_value = str(int(key_id))
                    except (TypeError, ValueError):
                        entity_scope = None
                        entity_value = None

                    if entity_scope and entity_value:
                        # The client-supplied request_id is tracing data only.
                        identity = [operation, provider, model, operation_id or uuid.uuid4().hex]
                        op_id = "llm:" + hashlib.sha256(json.dumps(identity).encode()).hexdigest()
                        entry = LedgerEntry(  # type: ignore[call-arg]
                            entity_scope=entity_scope,
                            entity_value=entity_value,
                            category="tokens",
                            units=int(tt),
                            op_id=str(op_id),
                            occurred_at=datetime.now(timezone.utc),
                        )
                        await ledger.add(entry)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            _record_usage_failure("ledger")
            logger.debug(f"LLM usage daily ledger write skipped/failed; exception_type={_safe_exception_type(exc)}")
    except asyncio.CancelledError:
        raise
    except Exception as exc:
        _record_usage_failure(stage)
        logger.debug(f"LLM usage logging skipped/failed; exception_type={_safe_exception_type(exc)}")
