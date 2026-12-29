"""Content-match alert evaluation for first-class Watchlists."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from typing import Any, Protocol

import regex as regex_engine
from loguru import logger

from tldw_Server_API.app.core.DB_Management.backends.base import DatabaseError
from tldw_Server_API.app.core.DB_Management.watchlist_alert_history import EvaluationCounts
from tldw_Server_API.app.core.DB_Management.Watchlists_DB import (
    ScrapedItemRow,
    SourceRow,
    WatchlistContentAlertRow,
    WatchlistContentAlertRuleRow,
    WatchlistsDatabase,
    parse_alert_expiry,
)
from tldw_Server_API.app.core.Monitoring.notification_service import get_notification_service
from tldw_Server_API.app.core.Utils.keyword_identity import normalize_keyword_identity

CONTENT_ALERT_REGEX_TIMEOUT_SECONDS = 0.05

_CONTENT_ALERT_NONCRITICAL_EXCEPTIONS = (
    DatabaseError,
    OSError,
    RuntimeError,
    ValueError,
    TypeError,
    KeyError,
    AttributeError,
    json.JSONDecodeError,
    regex_engine.error,
)


class _Notifier(Protocol):
    def notify_or_batch(self, payload: dict[str, Any]) -> str:
        """Send or batch a notification payload."""


def _loads_object(raw: str | None) -> dict[str, Any]:
    if not raw:
        return {}
    data = json.loads(raw)
    return data if isinstance(data, dict) else {}


def _item_text(item: ScrapedItemRow) -> str:
    parts = [
        item.title,
        item.summary,
        item.content,
        item.url,
        " ".join(item.tags()),
    ]
    return "\n".join(str(part) for part in parts if part)


def _match_boundary_regex(
    expr: str,
    text: str,
    *,
    rule_id: int,
    strict: bool,
) -> tuple[int, int, str] | None:
    try:
        match = regex_engine.search(
            expr,
            text,
            flags=regex_engine.IGNORECASE,
            timeout=CONTENT_ALERT_REGEX_TIMEOUT_SECONDS,
        )
    except TimeoutError:
        if strict:
            raise ValueError("content_alert_regex_timeout") from None
        logger.warning("Content alert regex timed out for rule {}", rule_id)
        return None
    except regex_engine.error:
        if strict:
            raise ValueError("invalid_content_alert_regex") from None
        logger.warning("Content alert regex failed for rule {}", rule_id)
        return None
    if not match:
        return None
    return match.start(), match.end(), match.group(0)


def _match_rule(rule: WatchlistContentAlertRuleRow, text: str, *, strict: bool = False) -> tuple[int, int, str] | None:
    if not text:
        return None
    pattern = str(rule.pattern or "").strip()
    if not pattern:
        return None
    if rule.rule_kind == "regex" or rule.match_mode == "regex":
        return _match_boundary_regex(pattern, text, rule_id=rule.id, strict=strict)
    if rule.rule_kind == "cve":
        expr = rf"(?<![A-Za-z0-9_-]){regex_engine.escape(pattern)}(?![A-Za-z0-9_-])"
        return _match_boundary_regex(expr, text, rule_id=rule.id, strict=strict)
    if rule.rule_kind == "ioc":
        expr = rf"(?<![A-Za-z0-9._-]){regex_engine.escape(pattern)}(?![A-Za-z0-9._-])"
        return _match_boundary_regex(expr, text, rule_id=rule.id, strict=strict)
    if rule.match_mode == "exact":
        if text.strip().lower() == pattern.lower():
            return 0, len(text), text
        expr = rf"(?<![A-Za-z0-9_]){regex_engine.escape(pattern)}(?![A-Za-z0-9_])"
        return _match_boundary_regex(expr, text, rule_id=rule.id, strict=strict)
    lowered_text = text.lower()
    lowered_pattern = pattern.lower()
    start = lowered_text.find(lowered_pattern)
    if start < 0:
        return None
    end = start + len(pattern)
    return start, end, text[start:end]


def _snippet(text: str, start: int, end: int, *, max_len: int = 220) -> str:
    half_window = max(0, (max_len - (end - start)) // 2)
    snippet_start = max(0, start - half_window)
    snippet_end = min(len(text), end + half_window)
    out = text[snippet_start:snippet_end].strip()
    if snippet_start > 0:
        out = f"...{out}"
    if snippet_end < len(text):
        out = f"{out}..."
    return out


def _source_constraints_match(rule: WatchlistContentAlertRuleRow, source: SourceRow) -> bool:
    constraints = _loads_object(rule.source_constraints_json)
    if not constraints:
        return True
    source_ids = constraints.get("source_ids")
    if isinstance(source_ids, list) and source_ids:
        allowed_ids = {int(value) for value in source_ids if str(value).strip().isdigit()}
        if int(source.id) not in allowed_ids:
            return False
    source_types = constraints.get("source_types")
    if isinstance(source_types, list) and source_types:
        allowed_types = {str(value).strip().lower() for value in source_types if str(value).strip()}
        if str(source.source_type or "").strip().lower() not in allowed_types:
            return False
    source_tags = constraints.get("source_tags")
    if isinstance(source_tags, list) and source_tags:
        required_tags = {normalize_keyword_identity(str(value)) for value in source_tags if str(value).strip()}
        actual_tags = {normalize_keyword_identity(str(value)) for value in source.tags}
        if not required_tags.intersection(actual_tags):
            return False
    url_contains = constraints.get("url_contains")
    if isinstance(url_contains, list) and url_contains:
        source_url = str(source.url or "").lower()
        required_fragments = [str(value).strip().lower() for value in url_contains if str(value).strip()]
        if required_fragments and not any(fragment in source_url for fragment in required_fragments):
            return False
    return True


def preview_content_alert_rule(
    db: WatchlistsDatabase,
    *,
    watchlist_id: int,
    rule_kind: str,
    match_mode: str,
    pattern: str,
    source_constraints: dict[str, Any] | None,
) -> dict[str, Any]:
    """Match a bounded recent sample without persisting rules, alerts or notifications."""
    pattern = WatchlistsDatabase._validate_content_alert_pattern(rule_kind, match_mode, pattern)
    rule = WatchlistContentAlertRuleRow(
        id=0, user_id=str(db.user_id), watchlist_id=watchlist_id, name="Preview", enabled=1,
        rule_kind=rule_kind, match_mode=match_mode, pattern=pattern, severity="medium",
        source_constraints_json=json.dumps(source_constraints), metadata_json=None, created_at="", updated_at="",
    )
    items, _ = db.list_items(watchlist_id=watchlist_id, status="ingested", limit=50)
    eligibility: dict[int, bool] = {}
    examples: list[dict[str, Any]] = []
    eligible = matched = 0
    for item in items:
        if item.source_id not in eligibility:
            try:
                source = db.get_source(item.source_id)
            except KeyError:
                eligibility[item.source_id] = False
            else:
                eligibility[item.source_id] = _source_constraints_match(rule, source)
        if not eligibility[item.source_id]:
            continue
        eligible += 1
        text = _item_text(item)
        match = _match_rule(rule, text, strict=True)
        if match is not None:
            matched += 1
            if len(examples) < 3:
                start, end, _ = match
                examples.append({
                    "item_id": item.id, "title": item.title,
                    "snippet": _snippet(text, start, min(end, start + 220)),
                })
    return {"checked": len(items), "eligible": eligible, "matched": matched, "examples": examples}


def _notifications_snoozed(metadata: dict[str, Any]) -> bool:
    """Honor timezone-aware snoozes while preserving notifications for legacy metadata."""
    value = metadata.get("notification_snooze_until")
    if not isinstance(value, str):
        return False
    try:
        until = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return False
    return until.tzinfo is not None and until > datetime.now(timezone.utc)


def _evidence_payload(
    *,
    item: ScrapedItemRow,
    source: SourceRow,
    rule: WatchlistContentAlertRuleRow,
    matched_text: str,
) -> dict[str, Any]:
    return {
        "url": item.url,
        "title": item.title,
        "summary": item.summary,
        "published_at": item.published_at,
        "source_id": int(source.id),
        "source_name": source.name,
        "source_url": source.url,
        "source_type": source.source_type,
        "source_tags": source.tags,
        "rule_kind": rule.rule_kind,
        "match_mode": rule.match_mode,
        "pattern": rule.pattern,
        "matched_text": matched_text,
    }


def _notification_payload(alert: WatchlistContentAlertRow, rule: WatchlistContentAlertRuleRow) -> dict[str, Any]:
    return {
        "type": "watchlist_content_alert",
        "user_id": alert.user_id,
        "watchlist_id": int(alert.watchlist_id),
        "rule_id": int(alert.rule_id),
        "item_id": int(alert.item_id),
        "run_id": int(alert.run_id),
        "job_id": int(alert.job_id),
        "source_id": int(alert.source_id),
        "severity": alert.severity,
        "rule_kind": rule.rule_kind,
        "route_tags": {"watchlist_id": int(alert.watchlist_id), "item_id": int(alert.item_id)},
    }


def evaluate_content_alert_rules_for_item(
    db: WatchlistsDatabase,
    *,
    watchlist_id: int,
    item: ScrapedItemRow,
    notifier: _Notifier | None = None,
    counts: EvaluationCounts | None = None,
    source: SourceRow | None = None,
    rules: tuple[WatchlistContentAlertRuleRow, ...] | None = None,
) -> list[WatchlistContentAlertRow]:
    """Evaluate enabled content alert rules for a recorded Watchlist item."""
    try:
        # Item IDs are local to a store. Never match text supplied by a different store.
        item = db.get_item(int(item.id))
        if source is None:
            source = db.get_source(int(item.source_id))
        if source.id != item.source_id or str(source.user_id) != str(db.user_id):
            return []
        if rules is None:
            job = db.get_job(int(item.job_id))
            if db.get_run(int(item.run_id)).job_id != job.id:
                return []
            # A manual refresh fans out to the source's current memberships.
            if job.watchlist_id != watchlist_id and watchlist_id not in db.list_source_watchlist_ids(source.id):
                return []
            rules = db.snapshot_content_alert_rules(watchlist_id)
    except _CONTENT_ALERT_NONCRITICAL_EXCEPTIONS as exc:
        if counts is not None:
            counts.evaluated_at = datetime.now(timezone.utc).isoformat()
            counts.errors += 1
        logger.debug("watchlist content alert setup skipped: {}", type(exc).__name__)
        return []

    text = _item_text(item)
    if not text:
        return []

    created: list[WatchlistContentAlertRow] = []
    active_notifier = notifier
    for rule in rules:
        try:
            if rule.watchlist_id != watchlist_id or str(rule.user_id) != str(db.user_id):
                continue
            metadata = _loads_object(rule.metadata_json)
            expiry = parse_alert_expiry(metadata)
            if expiry is not None and expiry <= datetime.now(timezone.utc):
                continue
            if not _source_constraints_match(rule, source):
                continue
            if counts is not None:
                counts.evaluated_at = datetime.now(timezone.utc).isoformat()
                counts.checks += 1
            match = _match_rule(rule, text, strict=counts is not None)
            if match is None:
                continue
            if counts is not None:
                counts.matches += 1
            start, end, matched_text = match
            alert = db.accept_content_alert_match(
                rule=rule,
                item=item,
                snippet=_snippet(text, start, end),
                matched_text=matched_text,
                evidence=_evidence_payload(item=item, source=source, rule=rule, matched_text=matched_text),
            )
            if alert is None:
                continue
            created.append(alert)
            if _notifications_snoozed(metadata):
                outcome = "snoozed"
            else:
                try:
                    if active_notifier is None:
                        active_notifier = get_notification_service()
                    outcome = active_notifier.notify_or_batch(_notification_payload(alert, rule))
                except _CONTENT_ALERT_NONCRITICAL_EXCEPTIONS as exc:
                    outcome = "error"
                    logger.debug("watchlist content alert notification failed: {}", type(exc).__name__)
            if counts is not None:
                counts.record_notification(outcome)
            try:
                created[-1] = db.record_content_alert_notification(
                    alert.id, watchlist_id=watchlist_id, outcome=outcome
                )
            except _CONTENT_ALERT_NONCRITICAL_EXCEPTIONS as exc:
                logger.warning("Could not record alert notification outcome: {}", type(exc).__name__)
        except _CONTENT_ALERT_NONCRITICAL_EXCEPTIONS as exc:
            if counts is not None:
                counts.evaluated_at = datetime.now(timezone.utc).isoformat()
                counts.errors += 1
            logger.debug(
                "watchlist content alert rule {} skipped: {}",
                getattr(rule, "id", "?"),
                type(exc).__name__,
            )
            continue
    return created
