from __future__ import annotations

import hashlib
import json
import secrets
from typing import Any
from urllib.parse import parse_qs, urlencode

from fastapi import APIRouter, Depends, Query, Request
from fastapi.responses import JSONResponse
from loguru import logger

import tldw_Server_API.app.api.v1.utils.chatops.slack_support as _slack_support
from tldw_Server_API.app.api.v1.API_Deps.auth_deps import RequireRole, User, get_request_user
from tldw_Server_API.app.api.v1.utils.chatops import ingress as _chatops_ingress
from tldw_Server_API.app.api.v1.utils.chatops import policy as _chatops_policy
from tldw_Server_API.app.api.v1.utils.chatops.slack_oauth_admin import (
    slack_admin_delete_installation_impl,
    slack_admin_get_policy_impl,
    slack_admin_list_installations_impl,
    slack_admin_set_installation_state_impl,
    slack_admin_set_policy_impl,
    slack_oauth_callback_impl,
    slack_oauth_start_impl,
)
from tldw_Server_API.app.api.v1.utils.chatops.slack_support import (
    _COMMAND_RECEIPTS,
    _EVENT_RECEIPTS,
    _RATE_LIMITER,
    _coerce_nonempty_string,
    _command_fingerprint,
    _dedupe_ttl_seconds,
    _error_response,
    _evaluate_slack_policy,
    _get_job_manager,
    _ingress_rate_limit_per_minute,
    _is_bot_event,
    _normalize_installations_payload,
    _oauth_auth_url,
    _oauth_client_id,
    _oauth_client_secret,
    _oauth_redirect_uri,
    _oauth_scopes,
    _oauth_state_ttl_seconds,
    _oauth_token_url,
    _parse_slack_command,
    _parse_slack_mention,
    _public_installation_record,
    _rate_limit_key_for_commands,
    _rate_limit_key_for_events,
    _resolve_slack_actor_id,
    _safe_int,
    _set_slack_policy,
    _slack_policy_error_response,
    _slack_policy_for_workspace,
    _slack_response_mode,
    _verify_slack_signature,
)
from tldw_Server_API.app.api.v1.utils.chatops.slack_support import (
    _reset_slack_state_for_tests as _reset_slack_state_for_tests,
)
from tldw_Server_API.app.api.v1.utils.chatops.slack_support import (
    _slack_oauth_token_exchange as _slack_oauth_token_exchange,
)
from tldw_Server_API.app.core.AuthNZ.orgs_teams import list_org_memberships_for_user
from tldw_Server_API.app.core.AuthNZ.repos import (
    get_workspace_provider_installations_repo as _get_workspace_provider_installations_repo_impl,
)
from tldw_Server_API.app.core.AuthNZ.settings import get_settings
from tldw_Server_API.app.core.Metrics.metrics_logger import log_counter

router = APIRouter(prefix="/slack", tags=["slack"])


def _emit_slack_counter(metric_name: str, **labels: Any) -> None:
    try:
        log_counter(metric_name, labels=_chatops_policy.metric_labels(**labels))
    except Exception:
        logger.debug("Failed to emit Slack metric")


async def _get_workspace_provider_installations_repo():
    return await _get_workspace_provider_installations_repo_impl()


async def _resolve_workspace_org_id(request: Request | None, user_id: int) -> int:
    return await _chatops_ingress.resolve_workspace_org_id(
        request,
        user_id,
        list_memberships=list_org_memberships_for_user,
        safe_int=_safe_int,
        auth_mode=str(getattr(get_settings(), "AUTH_MODE", "")),
    )


def _enqueue_slack_job(
    *,
    form_payload: dict[str, str],
    parsed_command: dict[str, Any],
    owner_user_id: str | None = None,
    policy: dict[str, Any] | None = None,
) -> dict[str, Any]:
    return _chatops_ingress.submit_job(
        _get_job_manager(),
        domain="slack",
        action=str(parsed_command.get("action") or "ask"),
        request_id=_coerce_nonempty_string(form_payload.get("trigger_id")) or secrets.token_urlsafe(12),
        owner_user_id=_coerce_nonempty_string(owner_user_id) or _coerce_nonempty_string(form_payload.get("user_id")),
        payload={
            "team_id": _coerce_nonempty_string(form_payload.get("team_id")),
            "channel_id": _coerce_nonempty_string(form_payload.get("channel_id")),
            "thread_ts": _coerce_nonempty_string(form_payload.get("thread_ts")),
            "command": parsed_command,
        },
        response_mode=_slack_response_mode(form_payload, policy),
        safe_int=_safe_int,
    )


@router.post("/events")
async def slack_events(request: Request) -> JSONResponse:
    try:
        raw_body = await _chatops_ingress.read_bounded_body(request)
    except _chatops_ingress.PayloadTooLargeError:
        _emit_slack_counter("slack_requests_total", endpoint="events", outcome="payload_too_large")
        return _chatops_ingress.payload_too_large_response()
    ok, error = _verify_slack_signature(
        raw_body,
        request.headers.get("x-slack-request-timestamp"),
        request.headers.get("x-slack-signature"),
    )
    if not ok:
        status = 503 if error == "signing_secret_not_configured" else 401
        _emit_slack_counter(
            "slack_signature_failures_total",
            endpoint="events",
            reason=error or "unknown",
        )
        return _error_response(status, str(error or "invalid_request"), "Slack request verification failed")

    try:
        payload = json.loads(raw_body.decode("utf-8") or "{}")
    except (json.JSONDecodeError, UnicodeDecodeError):
        return _error_response(400, "invalid_json", "Invalid JSON payload")

    if not isinstance(payload, dict):
        return _error_response(400, "invalid_payload", "Payload must be a JSON object")

    allowed, retry_after = _RATE_LIMITER.allow(
        _rate_limit_key_for_events(payload, request),
        _ingress_rate_limit_per_minute(),
    )
    if not allowed:
        _emit_slack_counter("slack_requests_total", endpoint="events", outcome="rate_limited")
        return _chatops_ingress.rate_limited_response(retry_after)

    event_type = str(payload.get("type") or "").strip()
    if event_type == "url_verification":
        challenge = payload.get("challenge")
        if not isinstance(challenge, str) or not challenge:
            return _error_response(400, "missing_challenge", "Missing challenge")
        return JSONResponse(status_code=200, content={"challenge": challenge})

    if event_type == "event_callback":
        event_id = str(payload.get("event_id") or "").strip()
        dedupe_key = event_id or hashlib.sha256(raw_body).hexdigest()
        is_duplicate = _EVENT_RECEIPTS.seen_or_store(dedupe_key, _dedupe_ttl_seconds())
        if is_duplicate:
            _emit_slack_counter("slack_requests_total", endpoint="events", outcome="duplicate")
            return _chatops_ingress.duplicate_response()

        if _is_bot_event(payload):
            _emit_slack_counter("slack_requests_total", endpoint="events", outcome="ignored_bot_event")
            return JSONResponse(status_code=200, content={"ok": True, "status": "ignored_bot_event"})

        mention_parsed = _parse_slack_mention(payload)
        if mention_parsed:
            event = payload.get("event") if isinstance(payload.get("event"), dict) else {}
            team_id = _coerce_nonempty_string(payload.get("team_id"))
            channel_id = _coerce_nonempty_string(event.get("channel")) if isinstance(event, dict) else None
            slack_user_id = _coerce_nonempty_string(event.get("user")) if isinstance(event, dict) else None
            policy = _slack_policy_for_workspace(team_id)
            actor_user_id, mapping_error = _resolve_slack_actor_id(policy, slack_user_id)
            if mapping_error:
                return _slack_policy_error_response(
                    mapping_error,
                    team_id=team_id,
                    action=str(mention_parsed.get("action") or ""),
                )
            locked_error = await _chatops_policy.locked_actor_error(actor_user_id)
            if locked_error:
                return _slack_policy_error_response(
                    locked_error,
                    team_id=team_id,
                    action=str(mention_parsed.get("action") or ""),
                )
            policy_error = _evaluate_slack_policy(
                policy=policy,
                team_id=team_id,
                channel_id=channel_id,
                actor_user_id=actor_user_id,
                action=str(mention_parsed.get("action") or ""),
            )
            if policy_error:
                return _slack_policy_error_response(
                    policy_error,
                    team_id=team_id,
                    action=str(mention_parsed.get("action") or ""),
                )
            _emit_slack_counter(
                "slack_requests_total",
                endpoint="events",
                outcome="accepted",
                action=str(mention_parsed.get("action") or "na"),
            )
            return JSONResponse(
                status_code=200,
                content={"ok": True, "status": "accepted", "parsed": mention_parsed},
            )
        _emit_slack_counter("slack_requests_total", endpoint="events", outcome="accepted")
        return JSONResponse(status_code=200, content={"ok": True, "status": "accepted"})

    _emit_slack_counter("slack_requests_total", endpoint="events", outcome="accepted")
    return JSONResponse(status_code=200, content={"ok": True, "status": "accepted"})


@router.post("/commands")
async def slack_commands(request: Request) -> JSONResponse:
    try:
        raw_body = await _chatops_ingress.read_bounded_body(request)
    except _chatops_ingress.PayloadTooLargeError:
        _emit_slack_counter("slack_requests_total", endpoint="commands", outcome="payload_too_large")
        return _chatops_ingress.payload_too_large_response()
    ok, error = _verify_slack_signature(
        raw_body,
        request.headers.get("x-slack-request-timestamp"),
        request.headers.get("x-slack-signature"),
    )
    if not ok:
        status = 503 if error == "signing_secret_not_configured" else 401
        _emit_slack_counter(
            "slack_signature_failures_total",
            endpoint="commands",
            reason=error or "unknown",
        )
        return _error_response(status, str(error or "invalid_request"), "Slack request verification failed")

    try:
        parsed = parse_qs(raw_body.decode("utf-8"), keep_blank_values=True)
    except UnicodeDecodeError:
        return _error_response(400, "invalid_form", "Unable to parse form body")

    form_payload = {k: (v[0] if v else "") for k, v in parsed.items()}
    allowed, retry_after = _RATE_LIMITER.allow(
        _rate_limit_key_for_commands(form_payload, request),
        _ingress_rate_limit_per_minute(),
    )
    if not allowed:
        _emit_slack_counter("slack_requests_total", endpoint="commands", outcome="rate_limited")
        return _chatops_ingress.rate_limited_response(retry_after)

    dedupe_key = _command_fingerprint(raw_body)
    is_duplicate = _COMMAND_RECEIPTS.seen_or_store(dedupe_key, _dedupe_ttl_seconds())
    if is_duplicate:
        _emit_slack_counter("slack_requests_total", endpoint="commands", outcome="duplicate")
        return _chatops_ingress.duplicate_response()

    parsed_command, parse_error = _parse_slack_command(form_payload)
    if parse_error:
        _emit_slack_counter("slack_requests_total", endpoint="commands", outcome="invalid_command")
        return JSONResponse(
            status_code=400,
            content={"ok": False, **parse_error},
        )
    action = str(parsed_command.get("action") or "")
    team_id = _coerce_nonempty_string(form_payload.get("team_id")) or _coerce_nonempty_string(
        form_payload.get("team_domain")
    )
    channel_id = _coerce_nonempty_string(form_payload.get("channel_id"))
    slack_user_id = _coerce_nonempty_string(form_payload.get("user_id"))
    policy = _slack_policy_for_workspace(team_id)
    actor_user_id, mapping_error = _resolve_slack_actor_id(policy, slack_user_id)
    if mapping_error:
        return _slack_policy_error_response(mapping_error, team_id=team_id, action=action)

    locked_error = await _chatops_policy.locked_actor_error(actor_user_id)
    if locked_error:
        return _slack_policy_error_response(locked_error, team_id=team_id, action=action)

    policy_error = _evaluate_slack_policy(
        policy=policy,
        team_id=team_id,
        channel_id=channel_id,
        actor_user_id=actor_user_id,
        action=action,
    )
    if policy_error:
        return _slack_policy_error_response(policy_error, team_id=team_id, action=action)

    logger.bind(
        integration="slack",
        workspace_id=team_id or "na",
        channel_id=channel_id or "na",
        command=action or "na",
        request_id=_coerce_nonempty_string(form_payload.get("trigger_id")) or "na",
        actor_user_id=actor_user_id or "na",
    ).info("Slack command accepted")

    if action in {"ask", "rag", "summarize"}:
        enqueued = _enqueue_slack_job(
            form_payload=form_payload,
            parsed_command=parsed_command,
            owner_user_id=actor_user_id,
            policy=policy,
        )
        _emit_slack_counter("slack_jobs_enqueued_total", action=action, team_id=team_id or "na")
        _emit_slack_counter("slack_requests_total", endpoint="commands", outcome="queued", action=action)
        return JSONResponse(
            status_code=200,
            content={
                "ok": True,
                "status": "queued",
                "parsed": parsed_command,
                **enqueued,
            },
        )

    if action == "status":
        return _chatops_ingress.status_command_response(
            _get_job_manager(),
            parsed_command=parsed_command,
            policy=policy,
            tenant_field="team_id",
            tenant_id=team_id,
            actor_user_id=actor_user_id,
            emit=_emit_slack_counter,
            requests_metric="slack_requests_total",
            endpoint="commands",
            coerce=_coerce_nonempty_string,
            safe_int=_safe_int,
        )

    _emit_slack_counter("slack_requests_total", endpoint="commands", outcome="accepted", action=action or "na")
    return JSONResponse(
        status_code=200,
        content={"ok": True, "status": "accepted", "parsed": parsed_command},
    )


@router.get("/jobs/{job_id}")
async def slack_job_status(
    job_id: int,
    user: User = Depends(get_request_user),
):
    return await _chatops_ingress.job_status_payload(
        _get_job_manager(),
        job_id,
        domain="slack",
        tenant_field="team_id",
        user_id=int(user.id),
        list_memberships=list_org_memberships_for_user,
        get_installations_repo=_get_workspace_provider_installations_repo,
        policy_for=_slack_policy_for_workspace,
        coerce=_coerce_nonempty_string,
        auth_mode=str(getattr(get_settings(), "AUTH_MODE", "")),
    )


@router.post("/oauth/start")
async def slack_oauth_start(
    request: Request,
    user: User = Depends(get_request_user),
):
    workspace_org_id = await _resolve_workspace_org_id(request, int(user.id))
    return await slack_oauth_start_impl(
        user=user,
        workspace_org_id=workspace_org_id,
        oauth_client_id=_oauth_client_id,
        oauth_redirect_uri=_oauth_redirect_uri,
        oauth_state_ttl_seconds=_oauth_state_ttl_seconds,
        get_oauth_state_repo=_slack_support._get_oauth_state_repo,
        encrypt_slack_payload=_slack_support._encrypt_slack_payload,
        oauth_auth_url=_oauth_auth_url,
        oauth_scopes=_oauth_scopes,
        urlencode_fn=urlencode,
    )


@router.get("/oauth/callback")
async def slack_oauth_callback(
    code: str,
    state: str,
):
    return await slack_oauth_callback_impl(
        code=code,
        state=state,
        coerce_nonempty_string=_coerce_nonempty_string,
        get_oauth_state_repo=_slack_support._get_oauth_state_repo,
        oauth_client_id=_oauth_client_id,
        oauth_client_secret=_oauth_client_secret,
        oauth_token_url=_oauth_token_url,
        slack_oauth_token_exchange=_slack_support._slack_oauth_token_exchange,
        get_user_secret_repo=_slack_support._get_user_secret_repo,
        get_workspace_provider_installations_repo=_get_workspace_provider_installations_repo,
        resolve_workspace_org_id=lambda user_id: _resolve_workspace_org_id(None, user_id),
        decrypt_slack_payload=_slack_support._decrypt_slack_payload,
        normalize_installations_payload=_normalize_installations_payload,
        encrypt_slack_payload=_slack_support._encrypt_slack_payload,
    )


@router.get(
    "/admin/policy",
    dependencies=[Depends(RequireRole("admin"))],
)
async def slack_admin_get_policy(
    team_id: str | None = Query(default=None),
):
    return slack_admin_get_policy_impl(
        team_id=team_id,
        coerce_nonempty_string=_coerce_nonempty_string,
        slack_policy_for_workspace=_slack_policy_for_workspace,
    )


@router.put(
    "/admin/policy",
    dependencies=[Depends(RequireRole("admin"))],
)
async def slack_admin_set_policy(
    payload: dict[str, Any] | None = None,
):
    return slack_admin_set_policy_impl(
        payload=payload,
        coerce_nonempty_string=_coerce_nonempty_string,
        set_slack_policy=_set_slack_policy,
        emit_slack_counter=_emit_slack_counter,
    )


@router.get("/admin/installations", dependencies=[Depends(RequireRole("admin"))])
async def slack_admin_list_installations(
    user: User = Depends(get_request_user),
):
    return await slack_admin_list_installations_impl(
        user=user,
        get_user_secret_repo=_slack_support._get_user_secret_repo,
        decrypt_slack_payload=_slack_support._decrypt_slack_payload,
        normalize_installations_payload=_normalize_installations_payload,
        public_installation_record=_public_installation_record,
    )


@router.delete("/admin/installations/{team_id}", dependencies=[Depends(RequireRole("admin"))])
async def slack_admin_delete_installation(
    request: Request,
    team_id: str,
    user: User = Depends(get_request_user),
):
    return await slack_admin_delete_installation_impl(
        team_id=team_id,
        user=user,
        coerce_nonempty_string=_coerce_nonempty_string,
        get_user_secret_repo=_slack_support._get_user_secret_repo,
        get_workspace_provider_installations_repo=_get_workspace_provider_installations_repo,
        resolve_workspace_org_id=lambda resolved_user_id: _resolve_workspace_org_id(request, resolved_user_id),
        decrypt_slack_payload=_slack_support._decrypt_slack_payload,
        normalize_installations_payload=_normalize_installations_payload,
        encrypt_slack_payload=_slack_support._encrypt_slack_payload,
    )


@router.put("/admin/installations/{team_id}", dependencies=[Depends(RequireRole("admin"))])
async def slack_admin_set_installation_state(
    request: Request,
    team_id: str,
    payload: dict[str, Any] | None = None,
    user: User = Depends(get_request_user),
):
    return await slack_admin_set_installation_state_impl(
        team_id=team_id,
        payload=payload,
        user=user,
        coerce_nonempty_string=_coerce_nonempty_string,
        get_user_secret_repo=_slack_support._get_user_secret_repo,
        get_workspace_provider_installations_repo=_get_workspace_provider_installations_repo,
        resolve_workspace_org_id=lambda resolved_user_id: _resolve_workspace_org_id(request, resolved_user_id),
        decrypt_slack_payload=_slack_support._decrypt_slack_payload,
        normalize_installations_payload=_normalize_installations_payload,
        encrypt_slack_payload=_slack_support._encrypt_slack_payload,
    )
