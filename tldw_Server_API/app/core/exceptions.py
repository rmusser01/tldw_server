"""Central application exceptions and safe API error translation."""

from __future__ import annotations

import email.utils
import re
import weakref
from collections.abc import Mapping
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, Literal, NoReturn, TypeGuard

from fastapi import FastAPI, HTTPException, Request, status
from fastapi.responses import JSONResponse
from loguru import logger

from .exception_types import (  # noqa: F401 - centralized compatibility exports.
    CalendarError,
    CalendarItemNotFound,
    CalendarNotFound,
    CalendarPermissionDenied,
    CalendarReadOnlyError,
    CalendarSyncError,
    CalendarValidationError,
    ModerationExecutionError,
    PersonaArtworkValidationError,
    PromptCatalogError,
    ProviderUsageReservationError,
)

if TYPE_CHECKING:
    from .Admin_Webhooks.crypto import WebhookKeyErrorCode
    from .Admin_Webhooks.domain import WebhookErrorCode

if hasattr(status, "HTTP_422_UNPROCESSABLE_CONTENT"):
    DEFAULT_VALIDATION_STATUS = status.HTTP_422_UNPROCESSABLE_CONTENT
else:
    DEFAULT_VALIDATION_STATUS = status.HTTP_422_UNPROCESSABLE_ENTITY


_PROMPT_IMPROVEMENT_DISPATCH_MESSAGES = {
    "missing_model": "Select an active chat model and try again.",
    "unsupported_model": "The selected chat model is not available.",
    "provider_not_configured": "The active provider is not configured for this request.",
    "provider_rate_limited": "The active provider is temporarily rate limited.",
    "provider_timeout": "The active provider timed out.",
    "provider_unavailable": "The active provider is temporarily unavailable.",
    "model_refusal": "The active model did not provide an improvement candidate.",
    "invalid_model_output": "The active model returned an unusable response.",
    "internal_error": "The prompt improvement request could not be completed.",
}
_MAX_PROMPT_IMPROVEMENT_RETRY_AFTER_SECONDS = 86_400


class WebhookKeyError(Exception):
    """Expected key-ring failure that exposes only a stable code."""

    def __init__(self, code: WebhookKeyErrorCode) -> None:
        self.code = code
        super().__init__(code.value)


class BuddyNotFoundError(LookupError):
    """The authenticated owner cannot access the requested Buddy resource."""


class BuddyConflictError(ValueError):
    """An optimistic Buddy resource version no longer matches stored state."""


class VNAssetApprovalConflict(ValueError):
    """The file checked for approval no longer matches the stored item."""

    def __init__(self, item_id: int) -> None:
        self.item_id = item_id
        super().__init__("vn_asset_approval_asset_changed")


class VNAssetGenerationError(ValueError):
    """A stable VN generation code with internal operation context."""

    def __init__(self, code: str, *, retryable: bool = False, **context: Any) -> None:
        """Keep the public ValueError string stable and context immutable."""
        self.code = code
        self.retryable = retryable
        self.context = MappingProxyType(dict(context))
        super().__init__(code)


class JobsRetryAdmissionIndexError(RuntimeError):
    """Safe Jobs retry-index coordination, definition or verification failure.

    RuntimeError compatibility is retained. Native database failures are not
    wrapped in this type; the helper preserves their original propagation.
    """


class VNLegacyActivityCursorError(RuntimeError):
    """A stalled read-only Jobs cursor during VN legacy display reconciliation.

    Retains RuntimeError compatibility and the constant safe cursor error code.
    Native Jobs/database read failures are not wrapped in this domain type.
    """


class LegacyDisplayReconciliationError(RuntimeError):
    """Safe VN display rollback error, not a generation or SDK retry outcome.

    Construct with the original reconciliation Exception. The public message
    is always ``VN legacy display reconciliation failed``; ``error_type`` and
    ``error_traceback`` retain its class and traceback for internal frame-only
    diagnostics. Traceback frames may retain sensitive locals/source: never
    format or publish them, or the original chained exception. Construction
    does not log or change generation disposition; the repository raises this
    wrapper with ``from None`` and the worker logs only frame metadata.
    """

    def __init__(self, error: Exception) -> None:
        """Retain no original message; callers must not format traceback source/locals."""
        super().__init__("VN legacy display reconciliation failed")
        self.error_type = type(error)
        self.error_traceback = error.__traceback__


class BuddyPublicationRevokedError(RuntimeError):
    """An accepted Buddy turn no longer has permission to publish messages."""


class BuddyRuntimeBusyError(RuntimeError):
    """Another process owns this principal's in-memory Buddy queue."""


class BuddyQueueFullError(RuntimeError):
    """The bounded process queue cannot accept another Buddy turn."""


class BuddyConfigurationError(ValueError):
    """A Buddy conversation has no configured Chat provider or model."""


class PersonaConversationError(RuntimeError):
    """Safe Persona Chat admission/completion failure without provider details."""


class MCPResultSourceNotFoundError(ValueError):
    """A retained MCP result handle is invalid, expired, or belongs to another run."""


class MCPResultWorkerCancelledError(RuntimeError):
    """An optional result worker cancelled itself without cancellation of the run."""


class PersonaVoiceRecognitionError(RuntimeError):
    """Expected recognition failure with a safe message and classifiable code.

    Args:
        code: Whether recognition is unavailable, stopped, or failed during a turn.
    """

    def __init__(self, code: Literal["unavailable", "stopped", "failed"]) -> None:
        self.code = code
        super().__init__(
            {
                "unavailable": "Parakeet ONNX speech recognition is unavailable.",
                "stopped": "Speech recognition is stopped. Prepare voice again.",
                "failed": "Speech recognition failed. Check the selected speech model and start voice again.",
            }[code]
        )


class PersonaVoiceInputLimitError(ValueError):
    """A spoken turn exceeded its bounded audio buffer before transcription."""


class SnapshotOperationError(RuntimeError):
    """Safe machine-readable error at the admin snapshot operation boundary."""

    def __init__(self, code: str, status_code: int = 409) -> None:
        super().__init__(code)
        self.code = code
        self.status_code = status_code


class UnstableFingerprintError(RuntimeError):
    """Raised when a file changes while its identity is being calculated."""


class SnapshotStoreError(RuntimeError):
    """Base error for private snapshot storage."""


class SnapshotCorruptError(SnapshotStoreError):
    """Raised when committed bytes no longer match their manifest."""


class SnapshotNotFoundError(SnapshotStoreError):
    """Raised when no valid committed snapshot or receipt exists."""


class SnapshotStorageUnavailableError(SnapshotStoreError):
    """Raised when storage exists but cannot be read reliably."""


class TransactionPassthroughError(Exception):
    """Sanitized domain failure that may cross a rolled-back DB transaction."""


class FederatedIdentityConflict(ValueError, TransactionPassthroughError):
    """The provider subject already belongs to another local account."""

    def __init__(self) -> None:
        super().__init__("Federated subject is already linked to a different local user")


class APIKeyRotationRejected(ValueError, TransactionPassthroughError):
    """Source-key validation failed without distinguishing absence from ownership."""

    def __init__(self) -> None:
        super().__init__("API key not found or unauthorized")


class APIKeySuspendedError(APIKeyRotationRejected):
    """The source key is suspended after an account lock; the owner must restore it first."""

    def __init__(self) -> None:
        ValueError.__init__(self, "API key is suspended")


# AuthNZ re-exports these bases so foundation code need not import AuthNZ.
class UserRegistrationException(Exception):
    """Base exception for user registration system."""


class DatabaseError(UserRegistrationException):
    """Base database exception."""


class RollbackSignal(Exception):
    """Trusted control-flow signal that requires transaction rollback."""


class MembershipWriterContractError(ValueError):
    """Raised when membership planning input violates the closed contract."""

    def __init__(self) -> None:
        super().__init__("Invalid membership writer contract.")


class OfflineMigrationContextRejected(MembershipWriterContractError):
    """Raised when an offline-only context reaches a serving boundary."""

    def __init__(self) -> None:
        ValueError.__init__(
            self,
            "Offline migration membership context is unavailable while serving.",
        )


class MembershipWriteError(UserRegistrationException):
    """Base class for sanitized runtime membership-write failures."""


class MembershipReadError(UserRegistrationException):
    """A membership-state read failed without exposing backend details."""

    def __init__(self) -> None:
        super().__init__("Membership state could not be read.")


class MembershipAuthorizationError(MembershipWriteError):
    """The persisted actor authority is insufficient for the locked scopes."""

    def __init__(self) -> None:
        super().__init__("Membership write is not authorized.")


class MembershipScopeNotFound(MembershipWriteError):
    """A requested organization or team is absent or inactive."""

    def __init__(self) -> None:
        super().__init__("Membership scope was not found.")


class MembershipTargetNotFound(MembershipWriteError):
    """A requested target user is absent."""

    def __init__(self) -> None:
        super().__init__("Membership target was not found.")


class MembershipParentRequired(MembershipWriteError):
    """A team-add target lacks an active parent-organization membership."""

    def __init__(self) -> None:
        super().__init__("Active parent organization membership is required.")


class MembershipPreflightChanged(MembershipWriteError):
    """Database-derived lock inputs changed before all locks were held."""

    def __init__(self) -> None:
        super().__init__("Membership write preconditions changed.")


class _MembershipScopeDeletionRetry(RollbackSignal):
    """Private signal forcing scope-deletion retry after transaction rollback."""


class ProviderCredentialAliasConflictError(
    ValueError, UserRegistrationException, TransactionPassthroughError
):
    """Raised when more than one legacy alias row exists for one provider."""


class BuiltinCharacterSeedError(TransactionPassthroughError):
    """Raised when a bundled character cannot be installed with verified assets."""


class BehaviorSnapshotValidationError(ValueError):
    """Raised when a character behavior snapshot violates its closed schema."""


class CharacterBehaviorSourceDrift(RuntimeError):
    """Raised when character behavior sources change during materialization."""


class ConversationSettingsTargetMissing(RuntimeError):
    """Force rollback when settings outlive their live conversation target."""


class SemanticAPIError(RuntimeError):
    """Stable HTTP-facing semantic application error."""

    def __init__(self, status_code: int, code: str) -> None:
        self.status_code = status_code
        self.code = code
        self.failure_code = code
        super().__init__(code)


class WebhookError(TransactionPassthroughError):
    """Expected webhook domain failure with no caller-controlled message text."""

    def __init__(
        self,
        code: WebhookErrorCode,
        http_status: int | None = None,
    ) -> None:
        self.code = code
        self.http_status = http_status or code.http_status
        super().__init__(code.value)


class PromptImprovementError(RuntimeError):
    """Stable domain failure suitable for endpoint error mapping."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code


class RecurringQuestionRAGError(Exception):
    """Expected Recurring Question RAG execution failure."""

    def __init__(self, code: str, *, retryable: bool = False, details: dict[str, Any] | None = None) -> None:
        super().__init__(code)
        self.code = code
        self.retryable = retryable
        self.details = details or {}


class RecurringQuestionWorkerRetryableError(Exception):
    """Raised after durable run state is updated so WorkerSDK can retry the Jobs job."""


class ClaimsAnalyticsExportError(RuntimeError):
    """Safe domain failure surfaced by Claims analytics export operations."""

    def __init__(
        self,
        public_message: str,
        *,
        code: str,
        retryable: bool = False,
        http_status: int = 400,
    ) -> None:
        super().__init__(public_message)
        self.public_message = public_message
        self.code = code
        self.retryable = retryable
        self.http_status = http_status


class QuizMalformedOutputError(ValueError):
    """Generated quiz content violates a required output contract."""


class OsceGenerationError(ValueError):
    """Base class for bounded OSCE generation failures."""

    code = "osce_malformed_output"

    def __init__(self, private_detail: object | None = None) -> None:
        super().__init__(str(private_detail) if private_detail else self.code)


class OsceProviderError(OsceGenerationError):
    """An OSCE generation provider call failed."""

    code = "osce_provider_failure"


class OsceMalformedOutputError(OsceGenerationError):
    """An OSCE generation provider returned malformed output."""

    code = "osce_malformed_output"


class OsceUnsupportedContractError(OsceGenerationError):
    """An OSCE generation request or response uses an unsupported contract."""

    code = "osce_unsupported_contract"


class OsceCitationError(OsceGenerationError):
    """Generated OSCE evidence citations are missing or inconsistent."""

    code = "osce_citation_failure"


class OsceVerificationError(OsceGenerationError):
    """Generated OSCE evidence could not be verified safely."""

    code = "osce_verification_failure"


class OsceStationIdentityError(ValueError):
    """A nested OSCE station identity violates reconciliation rules."""


class NotesOrganizationValidationError(ValueError):
    """Validation failure with a stable Notes organization Sync error code."""

    def __init__(self, error_code: str, message: str) -> None:
        super().__init__(message)
        self.error_code = error_code


class NotesLinkValidationError(ValueError):
    """Validation failure for a non-canonical Notes link payload."""

    error_code = "notes_link_payload_invalid"


class NoteAttachmentPolicyError(ValueError):
    """Raised when attachment metadata is outside the canonical Notes policy."""


class NotesTaskContractError(ValueError):
    """Stable fail-closed error for Notes task Sync contract violations."""


class LegacyAttachmentSourceError(RuntimeError):
    """Sanitized failure while reading a legacy Notes attachment source."""

    def __init__(self, error_code: str) -> None:
        super().__init__(error_code)
        self.error_code = error_code


class NotesAttachmentBootstrapInterrupted(RuntimeError):
    """Testable interruption that deliberately leaves durable progress resumable."""


class NotesTaskBootstrapInterrupted(RuntimeError):
    """Testable interruption that leaves durable task bootstrap progress resumable."""


class NotesTaskActivitySourceInvalid(RuntimeError):
    """Malformed legacy task activity encountered during trusted bootstrap."""


class NotesTaskActivitySourceChanged(RuntimeError):
    """Previously observed task activity changed during trusted bootstrap."""


class NotesAttachmentMutationError(RuntimeError):
    """Stable failure for a coordinated Notes attachment mutation."""


class NotesAttachmentSyncNotReadyError(NotesAttachmentMutationError):
    """Raised when canonical attachment mutation is not writable."""


class ProfileTransactionError(RuntimeError):
    """Base class for sanitized, transport-neutral profile transaction failures."""

    code = "profile_update_failed"
    retry_after_seconds: int | None = None


class PersonalContextError(RuntimeError):
    """Base error for canonical Personal Context operations."""


class PersonalContextConflictInputError(PersonalContextError, ValueError):
    """A reviewed conflict command fails canonical choice validation."""


class PersonalContextActivationError(PersonalContextError, ValueError):
    """Base activation failure retaining compatibility with ValueError callers."""


class PersonalContextActivationInputError(PersonalContextActivationError):
    """Activation input or installation receipt fields are invalid."""


class PersonalContextActivationPendingError(PersonalContextActivationError):
    """Existing activation or publication work must finish before preparation."""


class PersonalContextActivationMissingError(PersonalContextActivationError):
    """The requested activation or current device acknowledgment is absent."""


class PersonalContextActivationStaleError(PersonalContextActivationError):
    """Activation lease, generation, digest, receipt or continuity is no longer valid."""


class PublicationRelayPoisoned(PersonalContextError):
    """Content-free durable attention state for the earliest corrupt batch."""


class PublicationActivationPending(PersonalContextError):
    """A live prepared baseline temporarily fences ordinary publication relay."""


class PersonalContextAuthoritySourceError(PersonalContextError):
    """Authenticated source content is malformed and requires durable attention."""


class ProfileStorageLockedError(PersonalContextError):
    """Report unavailable or unauthenticated server profile key material."""


class ProfileIntegrityError(PersonalContextError):
    """Report canonical or encrypted object authentication failure."""


class ProfileUnsupportedSchemaError(ProfileIntegrityError):
    """Report authenticated profile data from an unsupported newer schema."""


class ProfileAlreadyExistsError(PersonalContextError):
    """Report an attempt to create a second profile in one user database."""


class ProfileKeyAlreadyExistsError(PersonalContextError):
    """Report an attempt to replace existing wrapped profile keys."""


class ConcurrentProfileUpdateError(PersonalContextError):
    """Report an optimistic object-head mismatch."""


class ProfileSemanticKeyCollisionError(PersonalContextError):
    """Report an active same-scope canonical semantic-key collision."""


class ProfileQuotaExceededError(PersonalContextError):
    """Report a bounded Personal Context operational quota violation."""


class ProfileConflictError(PersonalContextError):
    """Report a stale canonical or runtime version supplied by a caller."""


class ProfileKeyCollisionError(PersonalContextError):
    """Report an active same-scope semantic key collision."""


class ProfileUnsupportedOperationError(PersonalContextError):
    """Report an operation supported by another owner but not this server."""

    def __init__(self, code: str) -> None:
        super().__init__(code)
        self.code = code


class ProfileNotFoundError(PersonalContextError, KeyError):
    """Report that the authenticated user has no canonical profile."""


class PersonalContextSyncIdentityConflict(PersonalContextError, ValueError):
    """Report that a Sync envelope conflicts with canonical profile identity."""


class PersonalContextSyncDeviceOnlyRecord(PersonalContextError, ValueError):
    """Report that a device-only profile record was offered to Sync."""


class ProfileDatabaseBusy(ProfileTransactionError):
    """Raised when a profile transaction cannot acquire the database in time."""

    code = "database_busy"

    def __init__(self, *, retry_after_seconds: int) -> None:
        super().__init__("Database is temporarily busy")
        self.retry_after_seconds = retry_after_seconds


class ProfileUpdateConcurrencyConflict(ProfileTransactionError):
    """Raised when a profile write loses a serialization or deadlock race."""

    code = "profile_update_concurrency_conflict"

    def __init__(self) -> None:
        super().__init__("Profile update conflicted")


class ProfileTransactionFailed(ProfileTransactionError):
    """Raised for sanitized non-retryable profile transaction failures."""

    def __init__(self) -> None:
        super().__init__("Profile update transaction failed")


class PromptImprovementDispatchError(RuntimeError):
    """Sanitized infrastructure failure for endpoint error mapping."""

    def __init__(
        self,
        code: str,
        *,
        internal_detail: object | None = None,
        retryable: bool = False,
        retry_after_seconds: int | None = None,
    ) -> None:
        del internal_detail
        public_message = _PROMPT_IMPROVEMENT_DISPATCH_MESSAGES.get(
            code,
            _PROMPT_IMPROVEMENT_DISPATCH_MESSAGES["internal_error"],
        )
        super().__init__(public_message)
        self.code = code if code in _PROMPT_IMPROVEMENT_DISPATCH_MESSAGES else "internal_error"
        self.retryable = bool(retryable)
        try:
            retry_after = int(retry_after_seconds) if retry_after_seconds is not None else None
        except (TypeError, ValueError):
            retry_after = None
        if retry_after is not None and retry_after < 0:
            retry_after = None
        self.retry_after_seconds = (
            min(retry_after, _MAX_PROMPT_IMPROVEMENT_RETRY_AFTER_SECONDS) if retry_after is not None else None
        )


class PromptsDatabaseError(Exception):
    """Base exception for Prompts database failures."""


class PromptsConflictError(PromptsDatabaseError):
    """Report a Prompts database concurrent-modification conflict."""

    def __init__(
        self,
        message: str = "Conflict detected: Record modified concurrently.",
        entity: Any = None,
        identifier: Any = None,
    ) -> None:
        super().__init__(message)
        self.entity = entity
        self.identifier = identifier

    def __str__(self) -> str:
        base = super().__str__()
        details = []
        if self.entity:
            details.append(f"Entity: {self.entity}")
        if self.identifier:
            details.append(f"ID: {self.identifier}")
        return f"{base} ({', '.join(details)})" if details else base


class UnknownServicePromptDefinition(ValueError):
    """Raised when a caller requests a definition outside the static registry."""

    def __init__(self, definition_id: str) -> None:
        self.definition_id = definition_id
        super().__init__(f"Unknown Service Prompt definition: {definition_id}")


class ServicePromptValidationError(ValueError):
    """Raised with safe, immutable validation errors keyed by registered part."""

    def __init__(self, field_errors: Mapping[str, str]) -> None:
        safe_errors = dict(field_errors)
        self.field_errors: Mapping[str, str] = MappingProxyType(safe_errors)
        super().__init__("Service Prompt validation failed for: " + ", ".join(safe_errors))


class ServicePromptCorruptOverride(RuntimeError):
    """Raised when a saved override cannot be parsed or validated."""

    def __init__(self, revision: str) -> None:
        self.revision = revision
        super().__init__(f"Stored Service Prompt override is corrupt at revision {revision}.")


class ServicePromptRevisionConflict(PromptsConflictError):
    """Report the revision observed during a failed conditional write."""

    def __init__(self, current_revision: str | None) -> None:
        super().__init__("Service Prompt override changed concurrently.")
        self.current_revision = current_revision


class VideoProcessingError(Exception):
    """Raised when video processing fails."""


class EgressPolicyError(Exception):
    """Raised when an outbound URL violates the egress/SSRF policy."""

    def __init__(self, message: str, *, reason_code: str | None = None) -> None:
        super().__init__(message)
        self.reason_code = reason_code


NetworkErrorClassification = Literal["timeout"]


class NetworkError(Exception):
    """Raised for sanitized transport failures, optionally with an HTTP status."""

    def __init__(
        self,
        message: str,
        *,
        status_code: int | None = None,
        classification: NetworkErrorClassification | None = None,
    ) -> None:
        if status_code is not None:
            if type(status_code) is not int:
                raise TypeError("status_code must be an integer")
            if not 100 <= status_code <= 599:
                raise ValueError("status_code must be a valid HTTP status")
        if classification not in (None, "timeout"):
            raise ValueError("Unsupported network error classification")
        self.status_code = status_code
        self.classification = classification
        super().__init__(message)


class ResponseTooLargeError(NetworkError):
    """A response body exceeded the caller's byte limit during download."""


HTTPHopErrorCode = Literal[
    "invalid_request",
    "dns_resolution_failed",
    "dns_timeout",
    "dns_address_denied",
    "connect_timeout",
    "read_timeout",
    "write_timeout",
    "total_timeout",
    "peer_verification_failed",
    "tls_error",
    "protocol_error",
    "response_headers_too_large",
    "response_too_large",
    "decompressed_response_too_large",
    "parser_input_too_large",
    "unsupported_content_encoding",
    "invalid_content_encoding",
    "transport_error",
]

_HTTP_HOP_ERROR_MESSAGES: dict[HTTPHopErrorCode, str] = {
    "invalid_request": "The outbound request is invalid.",
    "dns_resolution_failed": "The destination could not be resolved.",
    "dns_timeout": "Destination resolution timed out.",
    "dns_address_denied": "The destination address is not allowed.",
    "connect_timeout": "The destination connection timed out.",
    "read_timeout": "The destination response timed out.",
    "write_timeout": "The outbound request timed out.",
    "total_timeout": "The outbound request exceeded its time limit.",
    "peer_verification_failed": "The connected destination could not be verified.",
    "tls_error": "The secure destination connection failed.",
    "protocol_error": "The destination returned an invalid response.",
    "response_headers_too_large": "The destination response headers are too large.",
    "response_too_large": "The destination response is too large.",
    "decompressed_response_too_large": "The decoded destination response is too large.",
    "parser_input_too_large": "The destination response exceeds the parser limit.",
    "unsupported_content_encoding": "The destination used an unsupported content encoding.",
    "invalid_content_encoding": "The destination returned invalid encoded content.",
    "transport_error": "The destination request failed.",
}


class HTTPHopError(Exception):
    """A stable, sanitized failure from the one-hop HTTP boundary."""

    def __init__(self, code: HTTPHopErrorCode, *, retryable: bool = False) -> None:
        message = _HTTP_HOP_ERROR_MESSAGES.get(code)
        if message is None:
            raise ValueError("Unsupported HTTP hop error code")
        if not isinstance(retryable, bool):
            raise TypeError("retryable must be a boolean")
        self.code = code
        self.retryable = retryable
        super().__init__(message)


DiscoveryGatewayErrorCode = Literal[
    "request_rejected",
    "policy_inactive",
    "hop_failed",
    "invalid_hop_response",
]

_DISCOVERY_GATEWAY_ERROR_MESSAGES: dict[DiscoveryGatewayErrorCode, str] = {
    "request_rejected": "Discovery gateway request rejected",
    "policy_inactive": "Discovery gateway policy inactive",
    "hop_failed": "Discovery gateway hop failed",
    "invalid_hop_response": "Discovery gateway hop response rejected",
}


class DiscoveryGatewayError(Exception):
    """Stable failure without request, response, or provider detail."""

    __slots__ = ("code", "retryable", "timed_out")

    def __init__(
        self,
        code: DiscoveryGatewayErrorCode,
        *,
        retryable: bool = False,
        timed_out: bool = False,
    ) -> None:
        if code not in _DISCOVERY_GATEWAY_ERROR_MESSAGES:
            raise ValueError("Unsupported discovery gateway error code")
        if type(retryable) is not bool:
            raise TypeError("retryable must be a boolean")
        if type(timed_out) is not bool:
            raise TypeError("timed_out must be a boolean")
        self.code = code
        self.retryable = retryable
        self.timed_out = timed_out
        super().__init__(_DISCOVERY_GATEWAY_ERROR_MESSAGES[code])


class DiscoveryExecutionError(ValueError):
    """Stable executor failure containing only a sanitized code."""

    __slots__ = ("code",)

    def __init__(self, code: str) -> None:
        if type(code) is not str or not code:
            raise TypeError("execution_error_code_must_be_nonempty_string")
        self.code = code
        super().__init__(code)


_DISCOVERY_ADAPTER_ERROR_CODES = frozenset(
    {
        "provider_rate_limited",
        "provider_response_rejected",
        "provider_payload_invalid",
        "provider_parse_limit_exceeded",
        "provider_parse_deadline_exceeded",
    }
)
_DISCOVERY_RETRY_AFTER_DELTA_SECONDS_RE = re.compile(r"[0-9]+\Z")


def _valid_discovery_retry_after(value: object) -> bool:
    """Return whether one discovery retry hint is delta-seconds or strict IMF-fixdate."""
    if type(value) is not str:
        return False
    if _DISCOVERY_RETRY_AFTER_DELTA_SECONDS_RE.fullmatch(value) is not None:
        return True
    try:
        parsed = email.utils.parsedate_to_datetime(value)
        return email.utils.format_datetime(parsed, usegmt=True) == value
    except (TypeError, ValueError):
        return False


class DiscoveryAdapterError(ValueError):
    """Stable adapter failure containing only allowlisted metadata."""

    __slots__ = (
        "code",
        "retry_after",
        "__weakref__",
    )

    def __init__(self, code: str, *, retry_after: str | None = None) -> None:
        if type(code) is not str:
            raise TypeError("adapter_error_code_must_be_string")
        if code not in _DISCOVERY_ADAPTER_ERROR_CODES:
            raise ValueError("adapter_error_code_invalid")
        if retry_after is not None:
            if code != "provider_rate_limited":
                raise ValueError("retry_after_requires_rate_limit")
            if not _valid_discovery_retry_after(retry_after):
                raise ValueError("retry_after_invalid")
        self.code = code
        self.retry_after = retry_after
        super().__init__(code)
        _DISCOVERY_ADAPTER_ERROR_SEALS[self] = (code, retry_after)


_DISCOVERY_ADAPTER_ERROR_SEALS: weakref.WeakKeyDictionary[
    DiscoveryAdapterError,
    tuple[str, str | None],
] = weakref.WeakKeyDictionary()


def _trusted_discovery_adapter_error(error: BaseException) -> tuple[str, str | None] | None:
    """Snapshot one exact, unmodified discovery adapter failure."""
    if type(error) is not DiscoveryAdapterError:
        return None
    try:
        code = error.code
        retry_after = error.retry_after
        if (
            type(code) is not str
            or (retry_after is not None and type(retry_after) is not str)
            or _DISCOVERY_ADAPTER_ERROR_SEALS.get(error) != (code, retry_after)
            or error.args != (code,)
            or code not in _DISCOVERY_ADAPTER_ERROR_CODES
            or (retry_after is not None and not _valid_discovery_retry_after(retry_after))
            or (code != "provider_rate_limited" and retry_after is not None)
        ):
            return None
    except Exception:  # noqa: BLE001 - malformed adapter failures fail closed.
        return None
    return code, retry_after


class PlanningError(ValueError):
    """Typed pure-planning failure."""

    def __init__(self, code: str) -> None:
        self.code = code
        super().__init__(code)


class _PayloadInvalid(Exception):
    pass


class _ParseLimitExceeded(Exception):
    pass


class _ParseDeadlineExceeded(Exception):
    pass


class AudioQuotaStoreUnavailable(DatabaseError):
    """Raised when canonical audio daily-minute quota storage is unavailable."""


class RetryExhaustedError(Exception):
    """Raised when a request exhausts all retry attempts without success."""


class JSONDecodeError(Exception):
    """Raised when a response expected to be JSON cannot be decoded or is invalid."""


class ThirdPartyHTTPStatusError(RuntimeError):
    """Raised when a Third_Party provider returns an HTTP error status."""

    def __init__(self, status_code: int, reason: str | None = None, *, retry_after: str | None = None) -> None:
        self.status_code = int(status_code)
        self.reason = reason or ""
        self.retry_after = retry_after
        message = f"HTTP Error: {self.status_code}"
        if self.reason:
            message = f"{message} - {self.reason}"
        super().__init__(message)


class TokenizerUnavailable(Exception):
    """Raised when tokenizer support is unavailable."""


class BadRequestError(ValueError):
    """Raised when a caller provides invalid arguments for an operation."""


class CompanionBehaviorValidationError(BadRequestError):
    """Raised when pack-level Persona companion behavior is invalid."""


class PersonaBuddyValidationError(BadRequestError):
    """Raised when Persona Buddy preferences violate the domain contract."""


class ChatAPIError(Exception):
    """Base exception for chat API call errors."""

    # Set only on a provider 401 that a refreshed credential may safely retry (no generation output sent).
    credential_refresh_retry_safe: bool = False

    def __init__(
        self,
        message: str = "An error occurred during the chat API call.",
        status_code: int = 500,
        provider: str | None = None,
    ) -> None:
        self.message = message
        self.status_code = status_code
        self.provider = provider
        super().__init__(self.message)


class ChatAuthenticationError(ChatAPIError):
    """Raised when a chat provider rejects request credentials."""

    def __init__(
        self,
        message: str = "Authentication failed with the chat provider.",
        provider: str | None = None,
        status_code: int = 401,
    ) -> None:
        preserved_status = 403 if status_code == 403 else 401
        super().__init__(message, status_code=preserved_status, provider=provider)


class ChatConfigurationError(ChatAPIError):
    """Raised for missing or invalid chat-provider configuration."""

    _ERROR_CODES = frozenset(
        {
            "provider_configuration_invalid",
            "missing_provider_credentials",
            "provider_model_inventory_unavailable",
            # An admin provider override refused the call at the provider base class (TASK-15581).
            "provider_disabled",
            "model_not_allowed",
            "model_denied",
            "credential_store_unavailable",
        }
    )

    def __init__(
        self,
        message: str = "Chat provider configuration error.",
        provider: str | None = None,
        error_code: str = "provider_configuration_invalid",
    ) -> None:
        self.error_code = error_code if error_code in self._ERROR_CODES else "provider_configuration_invalid"
        super().__init__(message, status_code=500, provider=provider)


# ponytail: provider adapters raise "<Provider> API Key required." without error_code; the workflow path keeps
# that text. Drop this regex once they pass error_code="missing_provider_credentials".
_API_KEY_TEXT = re.compile(r"\bapi[ _-]?key\b", re.I)


def is_missing_credentials_error(exc: object) -> bool:
    """True for a provider configuration error that means no API key is configured."""
    return isinstance(exc, ChatConfigurationError) and (
        exc.error_code == "missing_provider_credentials"
        or (exc.error_code == "provider_configuration_invalid" and bool(_API_KEY_TEXT.search(str(exc))))
    )


class ChatBadRequestError(ChatAPIError):
    """Raised when a chat provider rejects request parameters."""

    def __init__(
        self,
        message: str = "Invalid request sent to the chat provider.",
        provider: str | None = None,
    ) -> None:
        super().__init__(message, status_code=400, provider=provider)


class ChatModelNotAvailableError(ChatBadRequestError):
    """The selected model is not in the provider's current model list.

    The message is built here from the request's own provider and model, never from upstream text, so it is
    safe to show the client.
    """

    error_code = "model_not_available"

    @staticmethod
    def message_for(provider: str, model: object) -> str:
        """Name the model and provider, and say how to pick the right provider."""
        return (
            f"Model '{model}' is not available for provider '{provider}'. "
            "Set api_provider to the model's provider, or use '<provider>/<model>'."
        )

    def __init__(self, provider: str, model: object) -> None:
        self.model = model
        super().__init__(message=self.message_for(provider, model), provider=provider)


class ChatRateLimitError(ChatAPIError):
    """Raised when a chat provider rate-limits a request.

    ``quota_exhausted`` is True when the provider said the account's billing quota is spent
    (OpenAI ``insufficient_quota``), so waiting will not help. It is a bool, never upstream text.
    """

    def __init__(
        self,
        message: str = "Rate limit exceeded with the chat provider.",
        provider: str | None = None,
        quota_exhausted: bool = False,
    ) -> None:
        self.quota_exhausted = quota_exhausted is True
        super().__init__(message, status_code=429, provider=provider)


class ChatProviderError(ChatAPIError):
    """Raised for a general upstream chat-provider error."""

    def __init__(
        self,
        message: str = "Error received from the chat provider API.",
        status_code: int = 502,
        provider: str | None = None,
        details: Any = None,
    ) -> None:
        self.details = details
        super().__init__(message, status_code=status_code, provider=provider)


class ProviderCredentialTerminalError(RuntimeError):
    """Carry one bounded credential code through chat execution layers."""

    _ERROR_CODES = frozenset(
        {
            "provider_authentication_failed",
            "invalid_provider_credentials",
            "missing_provider_credentials",
            "credential_store_unavailable",
            "credential_scope_revoked",
            "provider_configuration_invalid",
            "provider_unavailable",
            "provider_disabled",
            "model_not_allowed",
            "model_denied",
        }
    )

    def __init__(self, code: str) -> None:
        self.code = code if code in self._ERROR_CODES else "provider_configuration_invalid"
        super().__init__(self.code)


class SanitizedProviderStreamError(ChatAPIError):
    """Safe provider-stream signal with explicit, fail-closed replay metadata."""

    def __init__(
        self,
        *,
        code: str,
        message: str,
        status_code: int,
        replay_certified: bool = False,
        credential_refresh_retry_certified: bool = False,
    ) -> None:
        self.code = code
        self.upstream_dispatched = replay_certified is not True
        self.output_emitted = False
        self.allow_non_stream_fallback = replay_certified is True
        self.credential_refresh_retry_safe = credential_refresh_retry_certified is True
        super().__init__(message=message, status_code=status_code)


class TTSPublicHTTPException(HTTPException):
    """Marker for TTS errors whose traceback must be dropped at serialization."""


def raise_detached_error(error: BaseException) -> NoReturn:
    """Raise a safe replacement without retaining an active private exception.

    ``raise ... from None`` suppresses display of an exception chain but Python
    still stores the handled exception in ``__context__``.  Public adapter
    boundaries use this helper so tracing and audit consumers cannot recover a
    provider response, credential, or endpoint detail from the safe error.
    """

    try:
        raise error from None
    except BaseException as detached:
        detached.__cause__ = None
        detached.__context__ = None
        detached.__suppress_context__ = True
        raise


class SchemaReadinessError(RuntimeError):
    """A schema readiness check failed.

    Messages are fixed operator-facing reasons, never row data, so transaction
    boundaries that sanitize other failures pass this reason through.
    """


class PGUsageSchemaError(SchemaReadinessError, TransactionPassthroughError):
    """A hard usage-schema failure that must survive transaction translation."""

    def __init__(self) -> None:
        """Expose a fixed readiness code without native failure data."""
        super().__init__("AUTHNZ_PG_USAGE_SCHEMA_NOT_READY")


def exception_type_chain(error: BaseException, *, limit: int = 6) -> str:
    """Return ``Outer <- Inner <- ...`` type names for ``error``'s cause/context chain.

    For server-side logs at ``raise ... from None`` boundaries: suppression hides the
    chain from display, but ``__context__`` is still set, and the inner type is usually
    the whole diagnosis. Types only, never messages -- a database error message can
    carry row values (a unique-violation detail includes the email address).

    Args:
        error: The exception to describe, outermost first.
        limit: Maximum number of type names to include; the walk also stops at a cycle.

    Returns:
        Type names joined by ``" <- "``, e.g. ``"TransactionError <- ProfileUserWriteRejected"``.
    """

    names: list[str] = []
    seen: set[int] = set()
    current: BaseException | None = error
    while current is not None and id(current) not in seen and len(names) < limit:
        seen.add(id(current))
        names.append(type(current).__name__)
        current = current.__cause__ or current.__context__
    return " <- ".join(names)


class InvalidMetadataOrderKeyError(ValueError):
    """Raised when a metadata order key cannot be safely used."""


SafeJsonScalar = str | int | float | bool | None
SafeDetail = dict[str, SafeJsonScalar]

EmbeddingErrorCode = Literal[
    "empty_input",
    "invalid_input_type",
    "too_many_inputs",
    "input_too_long",
    "invalid_token_array",
    "unknown_provider",
    "provider_model_mismatch",
    "invalid_dimensions",
    "provider_denied",
    "model_denied",
    "model_required",
    "provider_unsupported",
    "missing_provider_credentials",
    "provider_malformed_response",
    "provider_rate_limited",
    "provider_unavailable",
    "fallback_exhausted",
    "circuit_breaker_open",
    "internal_execution_failure",
]

_EMBEDDING_REDACTED = "[redacted]"
_EMBEDDING_SENSITIVE_KEY_PARTS = (
    "api_key",
    "apikey",
    "access_token",
    "authorization",
    "body",
    "credential",
    "header",
    "input",
    "password",
    "raw",
    "secret",
    "text",
)
_EMBEDDING_SAFE_NUMERIC_TOKEN_KEYS = {"tokens", "token_count", "prompt_tokens", "total_tokens"}
_EMBEDDING_SENSITIVE_VALUE_PARTS = (
    "api_key",
    "authorization",
    "bearer ",
    "password",
    "secret",
    "sk-",
    "token",
)


def _is_embedding_sensitive_key(key: str) -> bool:
    normalized = key.lower().replace("-", "_")
    return any(part in normalized for part in _EMBEDDING_SENSITIVE_KEY_PARTS)


def _is_embedding_sensitive_string(value: str) -> bool:
    normalized = value.lower()
    return any(part in normalized for part in _EMBEDDING_SENSITIVE_VALUE_PARTS)


def _is_embedding_safe_numeric_token_count(value: object, key: str) -> TypeGuard[int | float]:
    normalized = key.lower().replace("-", "_")
    return (
        normalized in _EMBEDDING_SAFE_NUMERIC_TOKEN_KEYS
        and isinstance(value, (int, float))
        and not isinstance(value, bool)
    )


def sanitize_embedding_public_details(details: list[SafeDetail] | None) -> list[SafeDetail]:
    """Return public embedding error details with sensitive values redacted."""
    if not isinstance(details, list):
        return []

    sanitized: list[SafeDetail] = []
    for item in details:
        if not isinstance(item, Mapping):
            continue

        safe_item: SafeDetail = {}
        for raw_key, raw_value in item.items():
            if not isinstance(raw_key, str):
                continue

            if _is_embedding_safe_numeric_token_count(raw_value, raw_key):
                safe_item[raw_key] = raw_value
                continue

            if _is_embedding_sensitive_key(raw_key):
                safe_item[raw_key] = _EMBEDDING_REDACTED
                continue

            if isinstance(raw_value, str):
                safe_item[raw_key] = _EMBEDDING_REDACTED if _is_embedding_sensitive_string(raw_value) else raw_value
            elif isinstance(raw_value, (int, float, bool)) or raw_value is None:
                safe_item[raw_key] = raw_value

        if safe_item:
            sanitized.append(safe_item)

    return sanitized


def sanitize_embedding_scalar_mapping(values: Mapping[str, object] | None) -> dict[str, SafeJsonScalar]:
    """Return safe scalar observability values for embedding request metadata."""
    if not isinstance(values, Mapping):
        return {}

    sanitized: dict[str, SafeJsonScalar] = {}
    for raw_key, raw_value in values.items():
        if not isinstance(raw_key, str):
            continue

        if _is_embedding_safe_numeric_token_count(raw_value, raw_key):
            sanitized[raw_key] = raw_value
            continue

        if _is_embedding_sensitive_key(raw_key):
            sanitized[raw_key] = _EMBEDDING_REDACTED
            continue

        if isinstance(raw_value, str):
            sanitized[raw_key] = _EMBEDDING_REDACTED if _is_embedding_sensitive_string(raw_value) else raw_value
        elif isinstance(raw_value, (int, float, bool)) or raw_value is None:
            sanitized[raw_key] = raw_value

    return sanitized


class EmbeddingDomainError(Exception):
    """Base domain error for embedding request planning and execution."""

    def __init__(
        self,
        code: EmbeddingErrorCode,
        message: str,
        *,
        retryable: bool = False,
        provider: str | None = None,
        model: str | None = None,
        retry_after: int | float | None = None,
        cause_class: str | None = None,
        details: list[SafeDetail] | None = None,
    ) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.retryable = retryable
        self.provider = provider
        self.model = model
        self.retry_after = retry_after
        self.cause_class = cause_class
        self.details = sanitize_embedding_public_details(details)

    def to_http_payload(self) -> dict[str, SafeJsonScalar | list[SafeDetail]]:
        """Return a stable, sanitized payload safe for HTTP responses."""
        return {
            "error_code": self.code,
            "message": self.message,
            "provider": self.provider,
            "model": self.model,
            "retryable": self.retryable,
            "retry_after": self.retry_after,
            "details": sanitize_embedding_public_details(self.details),
            "cause_class": self.cause_class,
        }


class EmbeddingInputError(EmbeddingDomainError):
    """Input validation failed before provider execution."""


class EmbeddingPolicyError(EmbeddingDomainError):
    """Provider or model policy rejected the request."""


class EmbeddingProviderError(EmbeddingDomainError):
    """Provider returned an error response or malformed result."""


class EmbeddingRateLimitError(EmbeddingProviderError):
    """Provider rate limit or quota throttled the request."""


class EmbeddingExecutionError(EmbeddingDomainError):
    """Embedding execution failed after request planning."""


class EmbeddingWorkflowTraceError(ValueError):
    """Workflow trace data violated its safety or boundedness contract."""


class RecipeScoringConfigError(ValueError):
    """A fixed, client-safe diagnostic about RAG scoring weights or the grounding threshold."""


class RecipeLaunchConfigError(ValueError):
    """A public field-level validation message from a recipe launch contract."""


class RecipeEnqueueError(RuntimeError):
    """Raised when a recipe run cannot be enqueued into Jobs."""

    def __init__(
        self,
        message: str = "Failed to enqueue recipe run.",
        *,
        error_code: str = "recipe_run_enqueue_failed",
    ) -> None:
        super().__init__(message)
        self.error_code = error_code


class RecipeGenerationConfigError(ValueError):
    """Public validation error for unsupported RAG candidate generation settings."""

    message = "run_config.candidates[].generation_config accepts only a finite numeric temperature from 0 to 2."

    def __init__(self) -> None:
        super().__init__(self.message)


class ManuscriptAnalysisUnavailable(RuntimeError):
    """A provider could not supply a manuscript analysis response."""


class WritingAnnotationReviewEnqueueError(RuntimeError):
    """Raised when a manuscript scene annotation review cannot be queued."""

    def __init__(
        self,
        message: str = "Failed to enqueue manuscript scene annotation review.",
        *,
        error_code: str = "writing_annotation_review_enqueue_failed",
    ) -> None:
        super().__init__(message)
        self.error_code = error_code


class OCRThresholdError(ValueError):
    """An OCR threshold cannot be applied to the requested metrics."""


class ExplainerValidationError(ValueError):
    """Raised when an Explainer API request violates workspace rules."""


class ExplainerNotFoundError(LookupError):
    """Raised when an Explainer resource is not visible to the requesting user."""


class CodeGraphJobError(RuntimeError):
    """Raised when a CodeGraph Jobs worker rejects or fails a job."""

    def __init__(self, message: str, *, retryable: bool = False) -> None:
        super().__init__(message)
        self.retryable = retryable


class PrototypeJobError(RuntimeError, TransactionPassthroughError):
    """Worker-visible prototype job failure with explicit retry metadata."""

    def __init__(
        self,
        message: str,
        *,
        retryable: bool,
        failure_code: str,
        backoff_seconds: int | None = None,
        details: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(message)
        self.retryable = retryable
        self.failure_code = failure_code
        self.backoff_seconds = backoff_seconds
        self.details = details or {}


class PrototypeTerminalRuntimeError(PrototypeJobError):
    """Terminal prototype runtime state failure that should not be retried."""

    def __init__(
        self,
        message: str,
        *,
        failure_code: str = "runtime_terminal",
        details: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(
            message,
            retryable=False,
            failure_code=failure_code,
            details=details,
        )


class PrototypeJobPayloadError(ValueError):
    """Terminal prototype job payload error that should not be retried."""

    def __init__(
        self,
        message: str,
        *,
        failure_code: str = "invalid_job_payload",
        details: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(message)
        self.retryable = False
        self.failure_code = failure_code
        self.backoff_seconds = None
        self.details = details or {}


class AuditLogError(RuntimeError):
    """Raised when persisting an audit event fails."""


class ValidationError(BadRequestError):
    """Raised when validation of input parameters fails."""


class WatchlistFeedValidationError(ValidationError):
    """A user-facing reason a URL could not be verified as a feed."""


class WatchlistSourceConflictError(ValidationError):
    """A saved source's URL or type conflicts with the requested write."""

    def __init__(
        self,
        message: str = "This URL is already saved with a different source type. Edit the existing source to change its type.",
    ) -> None:
        super().__init__(message)


class RPGError(Exception):
    """Base exception for RPG runtime errors."""


class RPGNotFoundError(RPGError):
    """Raised when an RPG resource cannot be found."""


class RPGValidationError(RPGError):
    """Raised when RPG input fails domain validation."""


class RPGConflictError(RPGError):
    """Raised when an RPG write conflicts with current state."""


class SetupError(RuntimeError):
    """Base class for first-run setup and installer failures."""


class SetupSubprocessError(SetupError):
    """Raised when a setup-managed subprocess fails or times out."""


class SetupLockTimeoutError(SetupError):
    """Raised when setup state persistence cannot acquire its lock."""


class InvalidGovernanceCandidateError(ValueError):
    """Raised when a policy source returns a malformed governance candidate."""


class ResearchDiscoveryError(Exception):
    """Base class for public research discovery service failures."""

    def __init__(self, public_detail: str) -> None:
        super().__init__(public_detail)
        self.public_detail = public_detail


class ResearchDiscoveryValidationError(ResearchDiscoveryError):
    """Raised when a research discovery request fails validation."""


class ResearchDiscoveryBadRequestError(ResearchDiscoveryError):
    """Raised when a research discovery request is malformed or unsupported."""


class ResearchDiscoveryTimeoutError(ResearchDiscoveryError):
    """Raised when research discovery exceeds its configured time budget."""


class ResearchDiscoveryUpstreamError(ResearchDiscoveryError):
    """Raised when all selected research discovery providers fail."""


class IngestionSourceValidationError(ValidationError):
    """Raised when an ingestion source payload fails validation."""


# The scraper preserves the original asyncio cancellation and attaches its verified persistence state.
WEB_CRAWL_CANCELLED_BEFORE_SAVE = "web_crawl_cancelled_before_save"


class WebCrawlFailedBeforeSave(HTTPException):
    """The crawl ended with no successful article before Media persistence began."""


class IngestionSourceSchemaError(RuntimeError):
    """Raised when the ingestion-source schema definition is incomplete."""


class ReferenceImportError(RuntimeError):
    """Raised when a reference-manager item cannot be persisted correctly."""


class DailyJobQuotaExceeded(ValueError):
    """The owner's daily admission limit for this Jobs domain has been reached."""


class DailyJobQuotaCheckError(RuntimeError):
    """Daily admission usage could not be read in the Jobs transaction."""


class ConnectorServiceError(RuntimeError):
    """Raised when External_Sources connector service operations fail."""


class StructuredOutputParseError(ValueError):
    """Base error for structured-output parsing/normalization failures.

    Raised as the common parent for JSON extraction and schema-shape errors in
    structured-output handling paths.
    """


class StructuredOutputNoPayloadError(StructuredOutputParseError):
    """Raised when no parseable JSON payload can be produced from model output.

    Typical triggers include empty/whitespace payloads or candidate parsing
    attempts that all fail JSON decoding.
    """


class StructuredOutputSchemaError(StructuredOutputParseError):
    """Raised when parsed JSON exists but fails expected structural constraints.

    Typical triggers include missing/invalid wrapper keys, non-list containers,
    or list items that are not valid object entries for the target schema.
    """


class APIValidationError(HTTPException):
    """Raised when API input validation fails and should return HTTP 422."""

    def __init__(self, detail: Any, *, status_code: int | None = None) -> None:
        resolved_status = status_code if status_code is not None else DEFAULT_VALIDATION_STATUS
        super().__init__(status_code=resolved_status, detail=detail)


class VNScriptAuthoringError(ValueError):
    """Raised when VN script authoring preview/apply input cannot be patched."""

    def __init__(
        self,
        code: str,
        message: str,
        status_code: int = 400,
        details: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(message)
        self.code = code
        self.status_code = status_code
        self.details = details or {}


class SyncCallInEventLoopError(BadRequestError):
    """Raised when a sync chat call is made inside a running event loop."""


class StreamingProtocolError(Exception):
    """Raised for streaming protocol violations (e.g., malformed SSE)."""


class AudioProtocolError(StreamingProtocolError):
    """Raised when a websocket audio frame violates the strict audio contract."""

    def __init__(self, code: str, message: str, close_code: int = 4400) -> None:
        """Initialize a client-safe audio protocol error.

        Args:
            code: Machine-readable error code sent to the websocket client.
            message: Human-readable error message sent to the websocket client.
            close_code: WebSocket close code used after emitting the error payload.
        """
        super().__init__(message)
        self.code = code
        self.message = message
        self.close_code = close_code


class DownloadError(Exception):
    """Raised when a download fails or post-download validation fails (checksum, size)."""


class DownloadChecksumError(DownloadError):
    """Raised when the complete staged download fails its digest check."""


class DownloadQuotaError(DownloadError):
    """A partial or complete download exceeds the permitted destination size."""


class TranscriptionCancelled(RuntimeError):
    """Raised when transcription/conversion is cancelled."""


class CancelCheckError(RuntimeError):
    """Raised when a cancellation check fails unexpectedly."""


class STTTranscriptionError(RuntimeError):
    """Raised when an STT backend fails to produce a valid transcription."""


class STTExecutionPlanError(BadRequestError):
    """Raised when a planned STT execution cannot be honored."""


class STTExecutionUnsupportedError(STTExecutionPlanError):
    """Raised when an adapter cannot safely expose the benchmark contract."""


class SecurityAlertWebhookError(Exception):
    """Raised when delivery of a security alert to a webhook fails.

    Carries a concise message including HTTP status and a truncated response body
    to aid debugging without leaking excessive data.
    """


class SecurityAlertEmailError(Exception):
    """Raised when delivery of a security alert via email fails.

    Message should concisely describe the failure (e.g., STARTTLS/login/send).
    """


class SecurityAlertFileError(Exception):
    """Raised when writing a security alert to a file sink fails."""


class StoragePathValidationError(Exception):
    """Base exception for storage path validation failures."""


class InvalidStoragePathError(StoragePathValidationError):
    """Raised when a storage path is invalid or outside its allowed base."""


class StorageUnavailableError(StoragePathValidationError):
    """Raised when storage base directories cannot be resolved."""


class WorkspaceArtifactExportStateError(ValueError):
    """Raised when a workspace artifact version is not eligible for export."""


class WorkspaceMembershipAdapterError(Exception):
    """Fail-closed adapter error for Workspace cross-resource memberships."""

    def __init__(
        self,
        code: str,
        message: str,
        *,
        status_code: int = 404,
        details: Mapping[str, Any] | None = None,
    ) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.status_code = status_code
        self.details = dict(details or {})


class WorkspaceMembershipServiceError(Exception):
    """API-facing service error for Workspace cross-resource memberships."""

    def __init__(
        self,
        code: str,
        message: str,
        *,
        status_code: int = 409,
        details: Mapping[str, Any] | None = None,
    ) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.status_code = status_code
        self.details = dict(details or {})


class SharedWorkspaceAccessError(RuntimeError):
    """Base error for recipient shared-workspace access resolution."""


class SharedWorkspaceNotFound(SharedWorkspaceAccessError):
    """Raised for every missing, inactive, or unauthorized shared target."""

    def __init__(self) -> None:
        super().__init__("Shared workspace not found")


class SharedWorkspaceUnavailable(SharedWorkspaceAccessError):
    """Raised when an authorized shared target cannot be resolved operationally."""

    def __init__(self) -> None:
        super().__init__("Shared workspace is temporarily unavailable")


class SharedWorkspaceCloneNotAllowed(SharedWorkspaceAccessError):
    """Raised when the authoritative share policy disables recipient cloning."""

    def __init__(self) -> None:
        super().__init__("Shared workspace cloning is not allowed")


class SharedWorkspaceChatServiceError(RuntimeError):
    """Base shared-chat error with a stable code and disclosure-safe message."""

    code = "shared_workspace_unavailable"
    retryable = True


class SharedWorkspaceSourceScopeInvalid(SharedWorkspaceChatServiceError):
    """Raised when a requested shared source scope is invalid."""

    code = "invalid_shared_chat_request"
    retryable = False

    def __init__(self) -> None:
        super().__init__("The shared chat request is invalid.")


class SharedWorkspaceSourceSubsetRequired(SharedWorkspaceChatServiceError):
    """Raised when all queryable sources exceed the shared-chat cap."""

    code = "source_subset_required"
    retryable = False

    def __init__(self) -> None:
        super().__init__("Select a smaller set of shared sources.")


class SharedWorkspaceSourceChanged(SharedWorkspaceChatServiceError):
    """Raised when a frozen source authorization snapshot no longer matches."""

    code = "shared_source_changed"
    retryable = False

    def __init__(self) -> None:
        super().__init__("The selected shared sources changed.")


class SharedWorkspaceRetrievalUnavailable(SharedWorkspaceChatServiceError):
    """Raised when retrieval cannot produce a fully verified result."""

    code = "retrieval_unavailable"
    retryable = True

    def __init__(self) -> None:
        super().__init__("Shared workspace retrieval is temporarily unavailable.")


class SharedWorkspaceNoRelevantEvidence(SharedWorkspaceChatServiceError):
    """Raised when retrieval returns no usable verified evidence."""

    code = "no_relevant_evidence"
    retryable = False

    def __init__(self) -> None:
        super().__init__("No relevant shared evidence was found.")


class SharedWorkspaceChatContextTooLarge(SharedWorkspaceChatServiceError):
    """Raised before credentials when a grounded prompt cannot fit."""

    code = "shared_chat_context_too_large"
    retryable = False

    def __init__(self) -> None:
        super().__init__("The shared chat question is too large for this model.")


class SharedWorkspaceNoProviderConfigured(SharedWorkspaceChatServiceError):
    """Raised when no authorized recipient generation credential is usable."""

    code = "no_provider_configured"
    retryable = False

    def __init__(self) -> None:
        super().__init__("No usable generation provider is configured.")


class SharedWorkspaceGenerationFailed(SharedWorkspaceChatServiceError):
    """Raised for every shared-workspace provider or structured-output failure."""

    code = "generation_failed"
    retryable = True

    def __init__(self) -> None:
        super().__init__("Shared workspace generation is temporarily unavailable.")


class SharedWorkspaceGenerationRefused(SharedWorkspaceChatServiceError):
    """Raised when moderation refused the grounded prompt or answer (the route answers 400)."""

    code = "llm_policy_refused"
    retryable = False

    def __init__(self) -> None:
        super().__init__("The shared workspace question was refused by moderation policy.")


class _SharedWorkspaceDataUnavailable(SharedWorkspaceChatServiceError):
    """Internal marker for unavailable canonical shared-workspace data."""

    def __init__(self) -> None:
        super().__init__("Shared workspace data is temporarily unavailable.")


class _NonQueryableSource(ValueError):
    """Internal marker for canonical sources that cannot be queried."""


class InvalidStorageUserIdError(StoragePathValidationError):
    """Raised when a storage path resolution is attempted with an invalid user id."""


class UnsafeUserPathError(StoragePathValidationError):
    """Raised when a user-derived path escapes an allowed base directory."""


class FirstRunStateReadError(OSError):
    """The setup state could not be read from storage."""


class InvalidFirstRunTransition(ValueError):
    """Raised when a setup state transition would violate first-run rules."""


class AdminDataOpsError(ValueError):
    """Base exception for admin data ops validation errors."""


class ToolCatalogConflictError(AdminDataOpsError):
    """Raised when a tool catalog already exists."""


class UnknownBackupDatasetError(AdminDataOpsError):
    """Raised when a backup request references an unknown dataset."""


class UnsupportedBackupBackendError(AdminDataOpsError):
    """Requested dataset scope has no compatible backup/restore implementation."""


class InvalidBackupUserIdError(AdminDataOpsError):
    """Raised when a backup request references an invalid user id."""


class InvalidBackupPathError(AdminDataOpsError):
    """Raised when a backup path is invalid or unsafe."""


class InvalidBackupIdError(AdminDataOpsError):
    """Raised when a backup id is malformed or unsafe."""


class InvalidRetentionPolicyError(AdminDataOpsError):
    """Raised when a retention policy key is unknown."""


class InvalidRetentionRangeError(AdminDataOpsError):
    """Raised when a retention policy update is out of range."""


class ByokValidationError(AdminDataOpsError):
    """Base exception for admin BYOK validation run errors."""


class ByokValidationDisabledError(ByokValidationError):
    """Raised when BYOK validation is disabled for the current deployment."""


class ByokValidationActiveRunError(ByokValidationError):
    """Raised when another BYOK validation run is already active."""


class ByokValidationRunNotFoundError(ByokValidationError):
    """Raised when a BYOK validation run id cannot be resolved."""


class BundleError(AdminDataOpsError):
    """Base exception for backup bundle operations."""

    error_code: str = "bundle_error"

    def __init__(self, message: str = "", *, error_code: str | None = None):
        super().__init__(message)
        if error_code is not None:
            self.error_code = error_code


class BundleExportError(BundleError):
    """Raised when bundle export fails."""

    error_code: str = "export_error"


class BundleImportError(BundleError):
    """Raised when bundle import fails."""

    error_code: str = "import_error"


class BundleNotFoundError(BundleError):
    """Raised when a bundle ID cannot be resolved to a file."""

    error_code: str = "bundle_not_found"


class BundleSchemaIncompatibleError(BundleError):
    """Raised when a bundle's schema version is incompatible with the current app."""

    error_code: str = "schema_incompatible"


class BundleDiskSpaceError(BundleError):
    """Raised when insufficient disk space is available for a bundle operation."""

    error_code: str = "insufficient_disk_space"


class BundleRateLimitError(BundleError):
    """Raised when a bundle operation exceeds the rate limit."""

    error_code: str = "rate_limit_exceeded"


class BundleConcurrencyError(BundleError):
    """Raised when another bundle operation is already in progress."""

    error_code: str = "bundle_operation_in_progress"


class TemplateStoreError(Exception):
    """Base exception for watchlist template store errors."""


class TemplateValidationError(TemplateStoreError, ValueError):
    """Raised when a watchlist template validation check fails."""


class InvalidTemplateNameError(TemplateValidationError):
    """Raised when a template name fails validation."""


class InvalidTemplateFormatError(TemplateValidationError):
    """Raised when a template format is invalid."""


class InvalidTemplatePathError(TemplateValidationError):
    """Raised when a template path escapes the allowed base directory."""


class InvalidSecretRedactionParametersError(ValueError):
    """Raised when secret redaction parameters are invalid."""

    def __init__(self, message: str = "head and tail must be non-negative"):
        super().__init__(message)


class FileArtifactsError(Exception):
    """Base exception for file artifact operations."""

    def __init__(self, code: str, detail: Any | None = None) -> None:
        super().__init__(code)
        self.code = code
        self.detail = detail


class FileArtifactsValidationError(FileArtifactsError):
    """Raised when file artifacts payload validation fails."""


FILE_ARTIFACTS_ERROR_STATUS: dict[str, int] = {
    "unsupported_file_type": status.HTTP_400_BAD_REQUEST,
    "persist_required": status.HTTP_400_BAD_REQUEST,
    "image_backend_unavailable": status.HTTP_400_BAD_REQUEST,
    "reference_image_invalid": DEFAULT_VALIDATION_STATUS,
    "reference_image_not_found": DEFAULT_VALIDATION_STATUS,
    "reference_image_unsupported_by_backend": DEFAULT_VALIDATION_STATUS,
    "reference_image_unsupported_by_model": DEFAULT_VALIDATION_STATUS,
    "reference_image_storage_unavailable": status.HTTP_503_SERVICE_UNAVAILABLE,
    "storage_quota_exceeded": status.HTTP_507_INSUFFICIENT_STORAGE,
    "storage_persist_failed": status.HTTP_500_INTERNAL_SERVER_ERROR,
    "unsupported_export_format": DEFAULT_VALIDATION_STATUS,
    "invalid_export_mode": DEFAULT_VALIDATION_STATUS,
    "invalid_async_mode": DEFAULT_VALIDATION_STATUS,
    "export_size_exceeded": DEFAULT_VALIDATION_STATUS,
    "row_limit_exceeded": DEFAULT_VALIDATION_STATUS,
    "cell_limit_exceeded": DEFAULT_VALIDATION_STATUS,
    "export_failed": status.HTTP_500_INTERNAL_SERVER_ERROR,
    "export_request_conflict": status.HTTP_409_CONFLICT,
    "export_job_enqueue_failed": status.HTTP_500_INTERNAL_SERVER_ERROR,
    "image_generation_failed": status.HTTP_500_INTERNAL_SERVER_ERROR,
}


def file_artifacts_http_status(exc: FileArtifactsError) -> int:
    """Resolve HTTP status code for file artifact errors."""
    status_code = FILE_ARTIFACTS_ERROR_STATUS.get(exc.code)
    if status_code is None:
        if isinstance(exc, FileArtifactsValidationError):
            return DEFAULT_VALIDATION_STATUS
        return status.HTTP_500_INTERNAL_SERVER_ERROR
    return status_code


class AdapterInitializationError(FileArtifactsError):
    """Raised when a file adapter fails to initialize."""

    def __init__(self, name: str, spec: Any, exc: Exception) -> None:
        message = f"Failed to initialize adapter '{name}' (spec={spec!r}): {exc}"
        super().__init__("adapter_initialization_failed", detail=message)
        self.adapter_name = name
        self.spec = spec
        self.original_exception = exc


class ResourceNotFoundError(Exception):
    """Generic resource-not-found error for domain-level lookups."""

    def __init__(self, resource: str, identifier: str | None = None, detail: str | None = None):
        message = f"{resource} not found"
        if identifier:
            message = f"{message}: {identifier}"
        if detail:
            message = f"{message} ({detail})"
        super().__init__(message)
        self.resource = resource
        self.identifier = identifier
        self.detail = detail


class InactiveUserError(Exception):
    """Raised when an authenticated user account is inactive."""


class ServiceInitializationError(Exception):
    """Raised when a service fails to initialize or coordination fails."""


class ServiceInitializationTimeoutError(ServiceInitializationError):
    """Raised when a service initialization exceeds its timeout."""


class DataTablesJobError(RuntimeError):
    """Raised for data table job processing failures."""

    def __init__(self, message: str, *, retryable: bool = False, backoff_seconds: int | None = None) -> None:
        super().__init__(message)
        self.retryable = retryable
        if backoff_seconds is not None:
            self.backoff_seconds = backoff_seconds


class FileArtifactsJobError(RuntimeError):
    """Raised for file artifact job processing failures."""

    def __init__(self, message: str, *, retryable: bool = False, backoff_seconds: int | None = None) -> None:
        super().__init__(message)
        self.retryable = retryable
        if backoff_seconds is not None:
            self.backoff_seconds = backoff_seconds


_RESEARCH_WORKSPACE_OUTPUT_ERROR_CODE_RE = re.compile(r"^[a-z][a-z0-9_]{0,95}$")


def _safe_research_workspace_output_error_code(value: str) -> str:
    """Return a stable public code for Research Workspace output failures."""
    raw = str(value or "").strip().lower()
    if _RESEARCH_WORKSPACE_OUTPUT_ERROR_CODE_RE.fullmatch(raw):
        return raw
    return "research_workspace_output_failed"


class ResearchWorkspaceOutputJobError(RuntimeError):
    """Worker-visible Research Workspace output failure with retry metadata."""

    def __init__(
        self,
        public_code: str,
        *,
        status_code: int = 400,
        retryable: bool = False,
        backoff_seconds: int | None = None,
    ) -> None:
        super().__init__(public_code)
        self.public_code = _safe_research_workspace_output_error_code(public_code)
        self.status_code = status_code
        self.retryable = retryable
        self.backoff_seconds = backoff_seconds
        self.failure_code = self.public_code


class ReadingDigestJobError(RuntimeError):
    """Raised for reading digest job processing failures."""

    def __init__(self, message: str, *, retryable: bool = False, backoff_seconds: int | None = None) -> None:
        super().__init__(message)
        self.retryable = retryable
        if backoff_seconds is not None:
            self.backoff_seconds = backoff_seconds


class WritingAnnotationReviewJobError(RuntimeError):
    """Raised for controlled Writing annotation review worker failures."""

    def __init__(
        self,
        message: str,
        *,
        retryable: bool = False,
        failure_code: str = "writing_annotation_review_job_failed",
    ) -> None:
        super().__init__(message)
        self.retryable = retryable
        self.failure_code = failure_code


class SkillsMCPNotFoundError(ValueError):
    """Bounded public not-found response from the Skills MCP module."""


class SkillsMCPRenderedTooLargeError(ValueError):
    """Bounded public rendered-output rejection from the Skills MCP module."""


class SkillsMCPContextIntegrityError(PermissionError):
    """Bounded public render-time integrity rejection from the Skills MCP module."""


class SkillsMCPDatabaseCloseError(Exception):
    """Internal marker for a logged Skills MCP database close failure."""


class WorkflowAdapterError(Exception):
    """Base exception for workflow adapter errors."""


class AdapterError(WorkflowAdapterError):
    """Workflow adapter-specific error."""


class ScheduledTaskPersistenceError(RuntimeError):
    """A terminal run write failed and the enclosing Jobs attempt must retry."""


class ScheduledTaskClaimBusy(RuntimeError):
    """Execution may still be active; Jobs must not acknowledge this delivery."""


class MacroValidationError(ValueError):
    """Raised when a chat macro definition or invocation fails validation."""


class MacroStorageError(RuntimeError):
    """Raised when chat macro definition or run storage fails."""


class MacroNotFoundError(MacroStorageError):
    """Raised when a requested chat macro or run record is missing."""


class MacroExecutionError(RuntimeError):
    """Raised when chat macro execution fails."""


async def video_processing_exception_handler(
    _request: Request,
    exc: Exception,
) -> JSONResponse:
    logger.error("Video processing failed: {}", exc)
    return JSONResponse(
        status_code=500,
        content={"message": f"An error occurred during video processing: {exc!s}"},
    )


def setup_exception_handlers(app: FastAPI) -> None:
    app.add_exception_handler(VideoProcessingError, video_processing_exception_handler)


class LLMQuotaExceededError(HTTPException):
    """The user is over an LLM quota: HTTP 402 with a ``limit_exceeded`` body (LLM usage accounting spec §4).

    An ``HTTPException`` and not a ``ChatAPIError``: endpoints report a
    ``ChatAPIError`` as a provider failure, and most let an ``HTTPException``
    through unchanged.
    """

    # Job workers read these: a quota window does not reset in seconds, so a refused job is not retried.
    retryable = False
    failure_code = "llm_quota_exceeded"

    def __init__(self, *, category: str, current: float, limit: int | float, message: str, retry_after: int) -> None:
        super().__init__(
            status_code=402,
            detail={
                "error": "limit_exceeded",
                "category": category,
                "current": current,
                "limit": limit,
                "message": message,
            },
            headers={"Retry-After": str(int(retry_after))},
        )
        self.category = category
        self.current = current
        self.limit = limit
        self.retry_after = int(retry_after)


class LLMPolicyRefusal(HTTPException):
    """A gateway pre-call policy hook refused an LLM call: always HTTP 400 (TASK-13950.13).

    An ``HTTPException``, like ``LLMQuotaExceededError`` and for the same reason: endpoints report
    a ``ChatAPIError`` as a provider failure, and most let an ``HTTPException`` through unchanged.
    ``detail`` is client-safe text the hook author writes. It never echoes the request, the system
    prompt or retrieved context.
    """

    retryable = False  # job workers read these, as for LLMQuotaExceededError
    failure_code = "llm_policy_refused"

    def __init__(self, detail: str) -> None:
        super().__init__(status_code=400, detail=detail)


class WebAnalysisRefusedBeforeSave(LLMPolicyRefusal):
    """Web analysis was refused before the persistent scraper attempted a Media write."""

    def __init__(self, refusal: LLMPolicyRefusal) -> None:
        super().__init__(refusal.detail)
        self.headers = refusal.headers
