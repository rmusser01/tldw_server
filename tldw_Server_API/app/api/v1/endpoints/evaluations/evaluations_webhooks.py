"""
Webhook management endpoints extracted from evaluations_unified.
"""

import inspect
from datetime import datetime, timezone
from typing import Any

from fastapi import APIRouter, Depends, HTTPException, status
from loguru import logger

from tldw_Server_API.app.api.v1.endpoints.evaluations.evaluations_auth import (
    get_evaluation_identity,
    get_eval_request_user,
    sanitize_error_message,
    verify_api_key,
)
from tldw_Server_API.app.api.v1.schemas.evaluation_schemas_unified import (
    WebhookRegistrationRequest,
    WebhookRegistrationResponse,
    WebhookStatusResponse,
    WebhookTestRequest,
    WebhookTestResponse,
)
from tldw_Server_API.app.api.v1.API_Deps.auth_deps import User
from tldw_Server_API.app.core.DB_Management.backends.base import ConnectionUnavailableError
from tldw_Server_API.app.core.Evaluations.webhook_manager import (
    WebhookEvent,
    WebhookManager,
    webhook_manager,
)
import tldw_Server_API.app.core.Evaluations.unified_evaluation_service as _unified_evaluation_service

webhooks_router = APIRouter()

_WEBHOOK_TESTMODE_EXCEPTIONS = (
    AttributeError,
    ImportError,
    RuntimeError,
    TypeError,
    ValueError,
)
_WEBHOOK_PROXY_METHOD_NAMES = {
    "register_webhook",
    "get_webhook_status",
    "unregister_webhook",
    "test_webhook",
}


def _webhook_proxy_has_local_override() -> bool:
    """Return whether tests patched the legacy lazy webhook proxy directly."""
    try:
        proxy_attrs = vars(webhook_manager)
    except _WEBHOOK_TESTMODE_EXCEPTIONS:
        return False
    return any(name in proxy_attrs for name in _WEBHOOK_PROXY_METHOD_NAMES)


def _get_webhook_manager_for_user(user_id: int | str) -> WebhookManager:
    service = None
    try:
        service = _unified_evaluation_service.get_unified_evaluation_service_for_user(user_id)
        from tldw_Server_API.app.core.testing import is_test_mode as _is_test_mode
        if _is_test_mode():
            manager = getattr(service, "webhook_manager", None)
            if manager is not None and not _webhook_proxy_has_local_override():
                return manager
            return webhook_manager
    except _WEBHOOK_TESTMODE_EXCEPTIONS:
        logger.debug("Webhook test mode detection skipped")
    if service is None:
        service = _unified_evaluation_service.get_unified_evaluation_service_for_user(user_id)
    manager = getattr(service, "webhook_manager", None)
    if manager is None:
        service.webhook_manager = webhook_manager
        return webhook_manager
    return manager


async def _manager_result(result: Any) -> Any:
    """Resolve a synchronous or awaitable manager result exactly once."""
    return await result if inspect.isawaitable(result) else result


def _normalize_webhook_status_record(record: dict[str, Any]) -> dict[str, Any]:
    normalized = dict(record)
    stats = normalized.get("statistics")
    if isinstance(stats, dict) and "failed_deliveries" in stats:
        normalized["failure_count"] = stats["failed_deliveries"]
    normalized.setdefault("last_triggered", normalized.get("last_delivery_at"))

    if "created_at" not in normalized or normalized["created_at"] is None:
        normalized["created_at"] = datetime.now(timezone.utc)

    return normalized


@webhooks_router.post("/webhooks", response_model=WebhookRegistrationResponse)
async def register_webhook(
    request: WebhookRegistrationRequest,
    _user_ctx: str = Depends(verify_api_key),
    current_user: User = Depends(get_eval_request_user),
):
    try:
        identity = get_evaluation_identity(current_user)
        wm = _get_webhook_manager_for_user(identity.user_scope)
        webhook_user_id = identity.webhook_user_id
        url = str(request.url)
        events = [WebhookEvent(e.value) if not isinstance(e, WebhookEvent) else e for e in request.events]
        result = await _manager_result(wm.register_webhook(
            user_id=webhook_user_id,
            url=url,
            secret=request.secret,
            events=events,
            retry_count=3 if request.retry_count is None else request.retry_count,
            timeout_seconds=30 if request.timeout_seconds is None else request.timeout_seconds,
        ))
        return WebhookRegistrationResponse(**result)
    except ConnectionUnavailableError:
        raise  # the app answers 503
    except Exception as e:
        logger.error("Failed to register webhook")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to register webhook: {sanitize_error_message(e, 'webhook registration')}"
        ) from e


@webhooks_router.get("/webhooks", response_model=list[WebhookStatusResponse])
async def list_webhooks(
    _user_ctx: str = Depends(verify_api_key),
    current_user: User = Depends(get_eval_request_user),
):
    try:
        identity = get_evaluation_identity(current_user)
        wm = _get_webhook_manager_for_user(identity.user_scope)
        webhook_user_id = identity.webhook_user_id
        records = await _manager_result(wm.get_webhook_status(user_id=webhook_user_id))
        normalized = [_normalize_webhook_status_record(w) for w in records]
        return [WebhookStatusResponse(**w) for w in normalized]
    except ConnectionUnavailableError:
        raise  # the app answers 503
    except Exception as e:
        logger.error("Failed to list webhooks")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to list webhooks: {sanitize_error_message(e, 'listing webhooks')}"
        ) from e


@webhooks_router.delete("/webhooks")
async def unregister_webhook(
    url: str,
    _user_ctx: str = Depends(verify_api_key),
    current_user: User = Depends(get_eval_request_user),
):
    try:
        identity = get_evaluation_identity(current_user)
        wm = _get_webhook_manager_for_user(identity.user_scope)
        webhook_user_id = identity.webhook_user_id
        # An already absent registration has the same public removal outcome.
        await _manager_result(wm.unregister_webhook(webhook_user_id, url))
        return {"status": "unregistered", "url": url}
    except ConnectionUnavailableError:
        raise  # the app answers 503
    except Exception as e:
        logger.error("Failed to unregister webhook")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to unregister webhook: {sanitize_error_message(e, 'webhook removal')}"
        ) from e


@webhooks_router.post("/webhooks/test", response_model=WebhookTestResponse)
async def test_webhook(
    payload: WebhookTestRequest,
    _user_ctx: str = Depends(verify_api_key),
    current_user: User = Depends(get_eval_request_user),
):
    try:
        identity = get_evaluation_identity(current_user)
        wm = _get_webhook_manager_for_user(identity.user_scope)
        webhook_user_id = identity.webhook_user_id
        result = await _manager_result(wm.test_webhook(user_id=webhook_user_id, url=str(payload.url)))
        if isinstance(result, WebhookTestResponse):
            return result
        if isinstance(result, dict):
            return WebhookTestResponse(**result)
        if isinstance(result, bool):
            return WebhookTestResponse(success=result)
        raise TypeError("Unexpected webhook test result")
    except ConnectionUnavailableError:
        raise  # the app answers 503
    except Exception as e:
        logger.error("Failed to test webhook")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to test webhook: {sanitize_error_message(e, 'webhook testing')}"
        ) from e
