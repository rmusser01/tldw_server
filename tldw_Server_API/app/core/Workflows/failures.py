from __future__ import annotations

import re
from dataclasses import asdict
from dataclasses import dataclass

from tldw_Server_API.app.core.exceptions import ChatAuthenticationError, ChatConfigurationError, LLMPolicyRefusal
from tldw_Server_API.app.core.Workflows.capabilities import StepCapability, get_step_capability

_CODE_SEPARATORS = re.compile(r"[:;|\n\t]")
_CODE_TOKEN = re.compile(r"^[a-z0-9][a-z0-9_.\-]*$")
_SNAKE_CODE = re.compile(r"^[a-z0-9]+(?:_[a-z0-9]+)+$")

PROVIDER_CREDENTIAL_REASON = "provider_credential_error"
# ponytail: provider adapters raise "<Provider> API Key required." without error_code; the workflow path keeps
# that text. Drop this regex once they pass error_code="missing_provider_credentials".
_API_KEY_TEXT = re.compile(r"\bapi[ _-]?key\b", re.I)

_NON_RETRIABLE_REASONS: set[str] = {
    PROVIDER_CREDENTIAL_REASON,  # a missing or rejected key stays so until the user changes it
    "validation_error",
    "authz_error",
    "acp_governance_blocked",
    "session_access_denied",
    "invariant_violation",
    LLMPolicyRefusal.failure_code,  # the same input is refused again; any other 400 keeps its retries
    "402",  # an LLM quota refusal (LLMQuotaExceededError): the limit does not reset between attempts
}

_POLICY_REASONS: set[str] = {
    "acp_governance_blocked",
    "authz_error",
    LLMPolicyRefusal.failure_code,
    "session_access_denied",
}

_DEFINITION_REASONS: set[str] = {
    "validation_error",
    "invariant_violation",
    "assigned_to_required",
    "branch_loop_exceeded",
}


@dataclass(frozen=True)
class FailureEnvelope:
    reason_code_core: str
    reason_code_detail: str | None
    category: str
    blame_scope: str
    retryable: bool
    retry_recommendation: str
    error_summary: str

    def to_dict(self) -> dict[str, str | bool | None]:
        return asdict(self)


def normalize_reason_code(error: BaseException | str | None) -> str:
    """Return a machine code for an error, never its prose.

    A code is the text before the earliest ``: ; | newline tab`` when that text
    looks like a token (``download_failed: HTTP 500`` -> ``download_failed``), or
    a leading ``snake_case`` word (``timeout_exceeded after 30s``). A
    ``TimeoutError`` without a code maps to ``timeout``. Any other text is prose
    and maps to ``runtime_error``.

    ``runtime_error`` is not in ``_NON_RETRIABLE_REASONS``, so a prose-only
    failure stays retryable, as unknown codes always were: prose gives no signal
    that the cause is permanent, and the step's own retry config bounds attempts.
    Codes normalize to themselves, so ``is_retriable_reason`` can re-normalize.
    """
    if error is None:
        return ""
    if isinstance(error, LLMPolicyRefusal):
        return LLMPolicyRefusal.failure_code  # its text starts with "400", as every HTTPException(400)'s does
    if isinstance(error, ChatAuthenticationError) and getattr(error, "credential_refresh_retry_safe", None) is not True:
        return PROVIDER_CREDENTIAL_REASON  # a refreshable OAuth credential stays retryable
    if isinstance(error, ChatConfigurationError) and (
        error.error_code == "missing_provider_credentials" or _API_KEY_TEXT.search(str(error))
    ):
        return PROVIDER_CREDENTIAL_REASON
    text = str(error).strip().lower()
    head = _CODE_SEPARATORS.split(text, maxsplit=1)[0].strip()
    if _CODE_TOKEN.match(head):
        return head
    first_word = text.split(" ", 1)[0]
    if _SNAKE_CODE.match(first_word):
        return first_word
    if isinstance(error, TimeoutError):
        return "timeout"
    return "runtime_error" if text else ""


def is_retriable_reason(reason_code: str | None) -> bool:
    normalized = normalize_reason_code(reason_code)
    if not normalized:
        return True
    return normalized not in _NON_RETRIABLE_REASONS


def build_failure_envelope(
    error: BaseException | str | None,
    *,
    step_type: str,
) -> FailureEnvelope:
    capability = get_step_capability(step_type)
    core = normalize_reason_code(error) or "runtime_error"
    detail = _extract_reason_detail(error, core)
    retryable = is_retriable_reason(core)
    category = _classify_category(core)
    blame_scope = _classify_blame_scope(core, capability)
    retry_recommendation = _classify_retry_recommendation(
        retryable=retryable,
        category=category,
        capability=capability,
    )
    error_summary = _summarize_error(error)
    return FailureEnvelope(
        reason_code_core=core,
        reason_code_detail=detail,
        category=category,
        blame_scope=blame_scope,
        retryable=retryable,
        retry_recommendation=retry_recommendation,
        error_summary=error_summary,
    )


def _extract_reason_detail(error: BaseException | str | None, core: str) -> str | None:
    if error is None:
        return None
    raw = str(error).strip()
    if not raw:
        return None
    lowered = raw.lower()
    for sep in (":", ";", "|", "\n", "\t"):
        if sep in raw:
            tail = raw.split(sep, 1)[1].strip()
            return tail or None
        if sep in lowered:
            tail = lowered.split(sep, 1)[1].strip()
            return tail or None
    exc_name = type(error).__name__.strip().lower() if isinstance(error, BaseException) else ""
    if exc_name and exc_name != core:
        return exc_name
    return None


def _classify_category(reason_code_core: str) -> str:
    if reason_code_core in _POLICY_REASONS:
        return "policy"
    if reason_code_core in _DEFINITION_REASONS:
        return "definition"
    if "timeout" in reason_code_core:
        return "timeout"
    if reason_code_core == "cancelled_by_user":
        return "cancellation"
    if reason_code_core == PROVIDER_CREDENTIAL_REASON:
        return "credential"
    return "runtime"


def _classify_blame_scope(reason_code_core: str, capability: StepCapability) -> str:
    if reason_code_core in _POLICY_REASONS:
        return "policy"
    if reason_code_core in _DEFINITION_REASONS:
        return "workflow"
    if capability.idempotency_strategy == "external":
        return "external_dependency"
    return "step"


def _classify_retry_recommendation(
    *,
    retryable: bool,
    category: str,
    capability: StepCapability,
) -> str:
    if not retryable or category in {"definition", "policy"}:
        return "unsafe"
    if capability.requires_human_review_for_rerun:
        return "conditional"
    if capability.replay_safe:
        return "safe"
    return "unsafe"


def _summarize_error(error: BaseException | str | None, *, limit: int = 240) -> str:
    if error is None:
        return ""
    text = str(error).strip()
    if len(text) <= limit:
        return text
    return f"{text[: limit - 3]}..."
