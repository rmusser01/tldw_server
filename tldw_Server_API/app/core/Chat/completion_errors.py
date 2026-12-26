"""Shared error taxonomy for Chat completion admission and execution."""

import asyncio
import json

from fastapi import HTTPException, status

from tldw_Server_API.app.core.Chat.Chat_Deps import (
    ChatAPIError,
    ChatAuthenticationError,
    ChatConfigurationError,
    ProviderCredentialTerminalError,
)
from tldw_Server_API.app.core.Chat.chat_exceptions import ChatDatabaseError, ChatModuleException
from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDBError, ConflictError, InputError
from tldw_Server_API.app.core.LLM_Calls.provider_results import ADMIN_POLICY_CODES, PROVIDER_STREAM_ERROR_MESSAGES
from tldw_Server_API.app.core.Provider_Credentials.byok_runtime import ByokResolutionError

_PROVIDER_CREDENTIAL_MESSAGES = PROVIDER_STREAM_ERROR_MESSAGES

_CHAT_ENDPOINT_NONCRITICAL_EXCEPTIONS = (
    asyncio.TimeoutError,
    AssertionError,
    AttributeError,
    ConnectionError,
    FileNotFoundError,
    IndexError,
    KeyError,
    LookupError,
    OSError,
    PermissionError,
    RuntimeError,
    TimeoutError,
    TypeError,
    ValueError,
    UnicodeDecodeError,
    json.JSONDecodeError,
    ChatAPIError,
    HTTPException,
    ChatModuleException,
    ChatDatabaseError,
    CharactersRAGDBError,
    ConflictError,
    InputError,
)


def _provider_credential_error_code(exc: BaseException) -> str | None:
    """Return an allow-listed public code for a typed credential failure."""
    if isinstance(exc, ProviderCredentialTerminalError):
        return exc.code
    if isinstance(exc, ChatAuthenticationError):
        return "provider_authentication_failed"
    if isinstance(exc, ChatConfigurationError):
        code = getattr(exc, "error_code", None)
        return code if code in _PROVIDER_CREDENTIAL_MESSAGES else "provider_configuration_invalid"
    if isinstance(exc, ByokResolutionError):
        code = getattr(exc, "policy_code", exc.code)
        return code if code in _PROVIDER_CREDENTIAL_MESSAGES else "provider_configuration_invalid"
    detail = getattr(exc, "detail", None)
    if isinstance(detail, dict):
        detail_code = detail.get("error_code")
        if detail_code in _PROVIDER_CREDENTIAL_MESSAGES:
            return str(detail_code)
    try:
        status_code = int(getattr(exc, "status_code", 0) or 0)
    except (TypeError, ValueError):
        return None
    if status_code == status.HTTP_401_UNAUTHORIZED:
        return "provider_authentication_failed"
    return None


def _provider_credential_http_exception(exc: BaseException) -> HTTPException:
    """Map internal credential failures to bounded downstream-provider errors."""
    code = _provider_credential_error_code(exc) or "provider_configuration_invalid"
    return _provider_credential_http_exception_for_code(code)


def _provider_credential_http_exception_for_code(code: str, message: str | None = None) -> HTTPException:
    """Build a bounded downstream-provider response for an allow-listed code.

    ``message`` is used only for ``model_not_available``, whose text names the request's own model and provider.
    """
    if code not in _PROVIDER_CREDENTIAL_MESSAGES:
        code = "provider_configuration_invalid"
    if code == "model_not_available":
        return HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail={"error_code": code, "message": message or _PROVIDER_CREDENTIAL_MESSAGES[code]},
        )
    if code == "invalid_provider_request":
        status_code = status.HTTP_400_BAD_REQUEST
    elif code in ADMIN_POLICY_CODES:
        status_code = status.HTTP_403_FORBIDDEN
    elif code == "provider_rate_limited":
        status_code = status.HTTP_429_TOO_MANY_REQUESTS
    elif code in {"provider_authentication_failed", "provider_unavailable"}:
        status_code = status.HTTP_502_BAD_GATEWAY
    else:
        status_code = status.HTTP_503_SERVICE_UNAVAILABLE
    return HTTPException(
        status_code=status_code,
        detail={"error_code": code, "message": _PROVIDER_CREDENTIAL_MESSAGES[code]},
    )
