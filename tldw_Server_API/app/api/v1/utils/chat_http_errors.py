"""HTTP error mapping for ``POST /chat/completions`` (TASK-13950.26 PR G).

The exception ladder that ``create_chat_completion`` ran inline, and the credential-error helpers it and the
rest of the endpoint share. Moved from ``api/v1/endpoints/chat.py``; the bodies are verbatim.
"""

from __future__ import annotations

import json
from typing import Any

from fastapi import HTTPException, Response, status
from loguru import logger
from starlette.responses import StreamingResponse

from tldw_Server_API.app.core.Audit.unified_audit_service import AuditEventType, MandatoryAuditWriteError
from tldw_Server_API.app.core.Chat.call_state import ChatCompletionCall
from tldw_Server_API.app.core.Chat.Chat_Deps import (
    ChatAuthenticationError,
    ChatConfigurationError,
    ProviderCredentialTerminalError,
)
from tldw_Server_API.app.core.Chat.chat_exceptions import ChatErrorCode, ChatModuleException
from tldw_Server_API.app.core.Chat.completion_admission import (
    _CHAT_ENDPOINT_NONCRITICAL_EXCEPTIONS,
    _mandatory_audit_unavailable_detail,
)
from tldw_Server_API.app.core.Chat.streaming_utils import (
    PROVIDER_STREAM_ERROR_MESSAGES,
    normalize_provider_stream_error,
)
from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDBError, ConflictError, InputError
from tldw_Server_API.app.core.exceptions import ChatModelNotAvailableError, raise_detached_error
from tldw_Server_API.app.core.LLM_Calls.provider_results import ADMIN_POLICY_CODES
from tldw_Server_API.app.core.LLM_Calls.sse import sse_done
from tldw_Server_API.app.core.Provider_Credentials.byok_runtime import ByokResolutionError


def _build_chat_error_audit_metadata(
    e_chat: BaseException,
    *,
    provider: Any,
    model: Any,
) -> dict[str, Any]:
    """Build chat error audit metadata without persisting raw exception text."""
    return {
        "error_type": type(e_chat).__name__,
        "error_message": "Chat completion failed",
        "provider": provider,
        "model": model,
    }


_PROVIDER_CREDENTIAL_MESSAGES = PROVIDER_STREAM_ERROR_MESSAGES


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


def _admitted_native_provider_error_response(
    admission: dict[str, Any], error_code: str, message: str | None = None,
) -> StreamingResponse:
    """Keep an accepted input identifiable when provider preparation fails.

    ``message`` replaces the allow-listed copy only for ``model_not_available``, whose text is built from the
    request's own provider and model.
    """
    code = error_code if error_code in _PROVIDER_CREDENTIAL_MESSAGES else "provider_configuration_invalid"
    public_message = message if code == "model_not_available" and message else _PROVIDER_CREDENTIAL_MESSAGES[code]
    # Freeze only server-owned metadata and allow-listed public error copy.
    frames = (
        {"tldw_history_admission_v1": admission},
        {"error": {"code": code, "message": public_message}},
    )
    encoded = tuple("data: " + json.dumps(frame) + "\n\n" for frame in frames)

    async def failed_stream():
        for frame in encoded:
            yield frame
        yield sse_done()

    return StreamingResponse(failed_stream(), media_type="text/event-stream")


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
    if code in ADMIN_POLICY_CODES:
        return HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail={
                "error_code": code,
                "message": _PROVIDER_CREDENTIAL_MESSAGES[code],
            },
        )
    if code in {"provider_authentication_failed", "provider_unavailable"}:
        return HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail={
                "error_code": code,
                "message": _PROVIDER_CREDENTIAL_MESSAGES[code],
            },
        )
    return HTTPException(
        status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
        detail={
            "error_code": code,
            "message": _PROVIDER_CREDENTIAL_MESSAGES.get(
                code,
                _PROVIDER_CREDENTIAL_MESSAGES["provider_configuration_invalid"],
            ),
        },
    )


def _model_not_available_detail(provider: str, model: str) -> dict[str, Any]:
    """The 400 body for a model the provider does not list, strict pre-check or dispatch alike."""
    return {
        "error_code": ChatModelNotAvailableError.error_code,
        "message": ChatModelNotAvailableError.message_for(provider, model),
        "provider": provider,
        "model": model,
    }


async def chat_completion_error_response(exc: Exception, state: ChatCompletionCall) -> Response:
    """Map what the completion handler raised to its HTTP error, or to the admitted-stream error response.

    A clause either returns the error response (after setting ``state.native_stream_failure``) or raises. An
    exception that no clause matches propagates as the same object. ``exc`` is dropped on the way out: the frame
    of a safe error's traceback must not hold the private exception it replaced.
    """
    try:
        raise exc
    except ProviderCredentialTerminalError as credential_error:
        if state.request_data.stream and state.history_admission is not None:
            state.native_stream_failure = _provider_credential_http_exception_for_code(_provider_credential_error_code(credential_error) or "provider_configuration_invalid")
            return _admitted_native_provider_error_response(
                state.history_admission, _provider_credential_error_code(credential_error) or "provider_configuration_invalid",
            )
        raise_detached_error(
            _provider_credential_http_exception_for_code(credential_error.code)
        )

    except ByokResolutionError as credential_error:
        if state.request_data.stream and state.history_admission is not None:
            state.native_stream_failure = _provider_credential_http_exception_for_code(_provider_credential_error_code(credential_error) or "provider_configuration_invalid")
            return _admitted_native_provider_error_response(
                state.history_admission, _provider_credential_error_code(credential_error) or "provider_configuration_invalid",
            )
        raise_detached_error(_provider_credential_http_exception(credential_error))

    except ChatModelNotAvailableError as unavailable:
        if state.request_data.stream and state.history_admission is not None:
            state.native_stream_failure = _provider_credential_http_exception_for_code(
                "model_not_available", str(unavailable),
            )
            return _admitted_native_provider_error_response(
                state.history_admission, "model_not_available", str(unavailable),
            )
        raise_detached_error(
            HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=_model_not_available_detail(
                    str(unavailable.provider or state.provider), str(unavailable.model),
                ),
            )
        )

    except (ChatAuthenticationError, ChatConfigurationError) as provider_error:
        if state.request_data.stream and state.history_admission is not None:
            state.native_stream_failure = _provider_credential_http_exception_for_code(_provider_credential_error_code(provider_error) or "provider_configuration_invalid")
            return _admitted_native_provider_error_response(
                state.history_admission, _provider_credential_error_code(provider_error) or "provider_configuration_invalid",
            )
        raise_detached_error(_provider_credential_http_exception(provider_error))

    except HTTPException as e_http:
        # Log with request context
        if e_http.status_code >= 500:
            logger.error(
                "HTTPException server error status={} error_type={}",
                e_http.status_code,
                type(e_http).__name__,
                extra={"request_id": state.request_id, "status_code": e_http.status_code},
            )
        else:
            logger.warning(
                "HTTPException client error status={} error_type={}",
                e_http.status_code,
                type(e_http).__name__,
                extra={"request_id": state.request_id, "status_code": e_http.status_code}
            )
        provider_failure_code = _provider_credential_error_code(e_http)
        if state.request_data.stream and state.history_admission is not None and provider_failure_code is not None:
            state.native_stream_failure = _provider_credential_http_exception_for_code(provider_failure_code)
            return _admitted_native_provider_error_response(state.history_admission, provider_failure_code)
        # Allow-list expected HTTP errors raised intentionally by the endpoint
        allowed_statuses = {
            status.HTTP_400_BAD_REQUEST,
            status.HTTP_401_UNAUTHORIZED,
            status.HTTP_403_FORBIDDEN,
            status.HTTP_404_NOT_FOUND,
            status.HTTP_409_CONFLICT,
            status.HTTP_402_PAYMENT_REQUIRED,
            status.HTTP_413_CONTENT_TOO_LARGE,
            status.HTTP_429_TOO_MANY_REQUESTS,
            status.HTTP_500_INTERNAL_SERVER_ERROR,
            status.HTTP_502_BAD_GATEWAY,
            status.HTTP_503_SERVICE_UNAVAILABLE,
            status.HTTP_504_GATEWAY_TIMEOUT,
        }
        if e_http.status_code in allowed_statuses:
            # Re-raise expected/intentional HTTP errors
            raise
        # For unexpected HTTP statuses (e.g., from mocked upstream), coerce to 500
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="An unexpected internal server error occurred."
        ) from e_http

    except ChatModuleException as e_chat:
        # Our custom exceptions with structured error handling
        e_chat.log()

        # Map to appropriate HTTP status codes
        status_map = {
            ChatErrorCode.AUTH_MISSING_TOKEN: status.HTTP_401_UNAUTHORIZED,
            ChatErrorCode.AUTH_INVALID_TOKEN: status.HTTP_401_UNAUTHORIZED,
            ChatErrorCode.AUTH_EXPIRED_TOKEN: status.HTTP_401_UNAUTHORIZED,
            ChatErrorCode.AUTH_INSUFFICIENT_PERMISSIONS: status.HTTP_403_FORBIDDEN,
            ChatErrorCode.VAL_INVALID_REQUEST: status.HTTP_400_BAD_REQUEST,
            ChatErrorCode.VAL_MESSAGE_TOO_LONG: status.HTTP_413_CONTENT_TOO_LARGE,
            ChatErrorCode.VAL_FILE_TOO_LARGE: status.HTTP_413_CONTENT_TOO_LARGE,
            ChatErrorCode.DB_NOT_FOUND: status.HTTP_404_NOT_FOUND,
            ChatErrorCode.RATE_LIMIT_EXCEEDED: status.HTTP_429_TOO_MANY_REQUESTS,
            ChatErrorCode.EXT_PROVIDER_ERROR: status.HTTP_502_BAD_GATEWAY,
            ChatErrorCode.INT_CONFIGURATION_ERROR: status.HTTP_503_SERVICE_UNAVAILABLE,
        }

        http_status = status_map.get(e_chat.code, status.HTTP_500_INTERNAL_SERVER_ERROR)

        # Log audit event if service available
        if state.audit_service and state.context:
            await state.audit_service.log_event(
                event_type=AuditEventType.API_ERROR,
                context=state.context,
                action="chat_error",
                result="failure",
                metadata={
                    "error_code": e_chat.code.value,
                    "request_id": state.request_id
                }
            )

        # Tests expect detail to be a string; expose safe user_message when available
        safe_detail = getattr(e_chat, "user_message", None)
        if not safe_detail:
            if http_status == status.HTTP_400_BAD_REQUEST:
                safe_detail = "Invalid request."
            elif http_status == status.HTTP_401_UNAUTHORIZED:
                safe_detail = "Unauthorized."
            elif http_status == status.HTTP_403_FORBIDDEN:
                safe_detail = "Forbidden."
            elif http_status == status.HTTP_404_NOT_FOUND:
                safe_detail = "Not found."
            elif http_status == status.HTTP_409_CONFLICT:
                safe_detail = "Conflict."
            elif http_status == status.HTTP_429_TOO_MANY_REQUESTS:
                safe_detail = "Rate limit exceeded. Please retry."
            else:
                safe_detail = "An unexpected internal server error occurred."
            logger.error(
                "ChatModuleException missing user_message: {}",
                repr(e_chat),
            )
        raise_detached_error(
            HTTPException(status_code=http_status, detail=safe_detail)
        )

    except MandatoryAuditWriteError:
        raise_detached_error(
            HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail=_mandatory_audit_unavailable_detail(),
            )
        )
    except _CHAT_ENDPOINT_NONCRITICAL_EXCEPTIONS as e_chat:
        return await _noncritical_chat_error_response(e_chat, state)
    finally:
        del exc


async def _noncritical_chat_error_response(e_chat: Exception, state: ChatCompletionCall) -> Response:
    """The last ladder clause: normalize everything else the chat path raises to a bounded HTTP error."""
    try:
        # Do not leak raw HTTPException details from underlying call sites.
        # For unexpected HTTPException from lower layers (e.g., provider shims),
        # normalize to a generic 500 to match test expectations.
        # However, billing (402) and rate-limit (429) responses must propagate
        # to the client unchanged so callers can react appropriately.
        if isinstance(e_chat, HTTPException):
            if e_chat.status_code in (
                status.HTTP_402_PAYMENT_REQUIRED,
                status.HTTP_429_TOO_MANY_REQUESTS,
                status.HTTP_503_SERVICE_UNAVAILABLE,
            ):
                raise
            raise_detached_error(
                HTTPException(
                    status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                    detail="An unexpected internal server error occurred.",
                )
            )
        # Special-case DB errors here, because a generic Exception handler precedes
        # the DB-specific except block below. Map to precise HTTP statuses.
        if isinstance(e_chat, (InputError, ConflictError, CharactersRAGDBError)):
            logger.error(
                "Database Error: {} - {}",
                type(e_chat).__name__,
                str(e_chat),
                exc_info=True,
            )
            db_status = (
                status.HTTP_400_BAD_REQUEST if isinstance(e_chat, InputError) else
                status.HTTP_409_CONFLICT if isinstance(e_chat, ConflictError) else
                status.HTTP_500_INTERNAL_SERVER_ERROR
            )
            if db_status == status.HTTP_400_BAD_REQUEST:
                client_detail = "Invalid request."
            elif db_status == status.HTTP_409_CONFLICT:
                client_detail = "Conflict."
            else:
                client_detail = "A database error occurred. Please try again later."
            raise_detached_error(
                HTTPException(status_code=db_status, detail=client_detail)
            )
        # Handle legacy chat library exceptions robustly, even if class identity differs.
        # For non-library exceptions, return a generic 500 rather than leaking the raw exception.
        is_chat_lib_error = (
            hasattr(e_chat, 'status_code') or hasattr(e_chat, 'provider') or
            type(e_chat).__name__.startswith('Chat')
        )
        # Log audit event for chat error
        if state.audit_service and state.context:
            await state.audit_service.log_event(
                event_type=AuditEventType.API_ERROR,
                context=state.context,
                action="chat_error",
                result="failure",
                metadata=_build_chat_error_audit_metadata(
                    e_chat,
                    provider=state.provider,
                    model=state.model,
                )
            )
        # Determine status robustly across possible module/class identity mismatches
        if is_chat_lib_error:
            name_lower = type(e_chat).__name__.lower()
            if 'authentication' in name_lower:
                err_status = status.HTTP_401_UNAUTHORIZED
            elif 'ratelimit' in name_lower or 'rate_limit' in name_lower:
                err_status = status.HTTP_429_TOO_MANY_REQUESTS
            elif 'badrequest' in name_lower or 'bad_request' in name_lower:
                err_status = status.HTTP_400_BAD_REQUEST
            elif 'configuration' in name_lower:
                err_status = status.HTTP_503_SERVICE_UNAVAILABLE
            elif 'provider' in name_lower:
                err_status = getattr(e_chat, 'status_code', status.HTTP_502_BAD_GATEWAY) or status.HTTP_502_BAD_GATEWAY
            else:
                err_status = getattr(e_chat, 'status_code', status.HTTP_500_INTERNAL_SERVER_ERROR) or status.HTTP_500_INTERNAL_SERVER_ERROR
        else:
            err_status = status.HTTP_500_INTERNAL_SERVER_ERROR
        safe_provider = getattr(e_chat, 'provider', state.provider)
        normalized_error = normalize_provider_stream_error(e_chat)
        error_code = normalized_error.code if normalized_error else "provider_unavailable"
        logger.error(
            "Chat Library Error: error_type={} provider={} upstream_status={} code={}",
            type(e_chat).__name__,
            safe_provider,
            getattr(e_chat, 'status_code', 'N/A'),
            error_code,
        )
        if not is_chat_lib_error and err_status == status.HTTP_500_INTERNAL_SERVER_ERROR:
            try:
                conversation_id_for_error = state.final_conversation_id
                unexpected_error = ChatModuleException(
                    code=ChatErrorCode.INT_UNEXPECTED_ERROR,
                    message=(
                        "Unexpected error in chat completion endpoint "
                        f"error_type={type(e_chat).__name__}"
                    ),
                    details={
                        "error_type": type(e_chat).__name__,
                        "error_code": "unexpected_chat_error",
                        "request_id": state.request_id,
                        "conversation_id": conversation_id_for_error,
                    },
                    user_message=(
                        "An unexpected error occurred. Please try again or contact support "
                        "if the issue persists."
                    ),
                )
                unexpected_error.log(level="critical")
                if hasattr(e_chat, "__module__") and "sqlite" not in e_chat.__module__:
                    logger.critical(
                        "ALERT: Critical error in chat module - Request ID: {}",
                        state.request_id,
                    )
            except _CHAT_ENDPOINT_NONCRITICAL_EXCEPTIONS:
                pass
        # Standardize error messages - never expose internal details for 5xx errors
        if err_status < 500:
            # Keep client errors generic to avoid leaking provider details.
            if err_status == status.HTTP_400_BAD_REQUEST:
                client_detail = "Invalid request."
            elif err_status == status.HTTP_401_UNAUTHORIZED:
                client_detail = "Unauthorized."
            elif err_status == status.HTTP_403_FORBIDDEN:
                client_detail = "Forbidden."
            elif err_status == status.HTTP_404_NOT_FOUND:
                client_detail = "Not found."
            elif err_status == status.HTTP_409_CONFLICT:
                client_detail = "Conflict."
            elif err_status == status.HTTP_429_TOO_MANY_REQUESTS:
                client_detail = "Rate limit exceeded. Please retry."
            else:
                client_detail = "Request failed."
        else:
            # Server errors should be generic
            if err_status == 502 and error_code == "provider_output_limit":
                client_detail = PROVIDER_STREAM_ERROR_MESSAGES[error_code]
            elif err_status == 502:
                client_detail = "The chat service provider is currently unavailable."
            elif err_status == 503:
                client_detail = "The chat service is temporarily unavailable."
            elif err_status == 504:
                client_detail = "The chat service request timed out."
            elif err_status == 500 and not is_chat_lib_error:
                # For unexpected non-library errors, include the 'unexpected' variant to match tests
                client_detail = "An unexpected internal server error occurred."
            else:
                client_detail = "An internal server error occurred."
        if state.request_data.stream and state.history_admission is not None and error_code in _PROVIDER_CREDENTIAL_MESSAGES:
            state.native_stream_failure = _provider_credential_http_exception_for_code(error_code)
            return _admitted_native_provider_error_response(state.history_admission, error_code)
        raise_detached_error(
            HTTPException(status_code=err_status, detail=client_detail)
        )
    finally:
        del e_chat
