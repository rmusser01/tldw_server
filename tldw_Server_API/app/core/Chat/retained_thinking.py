"""Structured retained thinking and run-bound provider continuation metadata (D03 / ADR-138).

Stores two strictly allow-listed structured payloads inside ``message_metadata.extra_json``
(and browser Dexie ``metadataExtra``) without altering ``ChaChaNotes_DB`` DDL:

* ``retained_thinking_v1``: ordered reasoning/thinking blocks (including optional
  provider signatures or ``redacted_thinking`` blobs) alongside origin provider/model
  metadata and ``signature_intact``. Replayed into outbound provider history **only**
  when the active turn targets a compatible provider/model family and any required
  signature remains intact.
* ``provider_continuation_v1``: run-bound provider continuation handles (such as a
  Responses API ``response_id`` or provider ``thread_id``). Explicitly stripped across
  native fork, export, and sync handoff boundaries so child branches never reuse or
  corrupt a parent run's provider-side continuation state.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Mapping, Sequence
from typing import Any

RETAINED_THINKING_KEY = "retained_thinking_v1"
PROVIDER_CONTINUATION_KEY = "provider_continuation_v1"

CONTINUATION_METADATA_KEYS = frozenset(
    {RETAINED_THINKING_KEY, PROVIDER_CONTINUATION_KEY}
)

_ALLOWED_THINKING_TYPES = frozenset({"thinking", "redacted_thinking", "reasoning"})
_MAX_THINKING_BLOCKS = 32
_MAX_THINKING_TOTAL_CHARS = 131_072
_MAX_FIELD_CHARS = 32_768
_MAX_ID_CHARS = 256
_PROVIDER_PATTERN = re.compile(r"[A-Za-z0-9][A-Za-z0-9._:/-]{0,63}")
_CONTINUATION_ALLOWED_FIELDS = frozenset(
    {
        "provider",
        "model_id",
        "response_id",
        "previous_response_id",
        "thread_id",
        "state_token",
        "run_scoped",
    }
)
_BLOCK_ALLOWED_FIELDS = frozenset({"type", "text", "signature", "data", "format"})


class RetainedThinkingError(ValueError):
    """Raised when retained thinking or provider continuation metadata is malformed."""


def _clean_provider(value: Any) -> str | None:
    if not isinstance(value, str):
        return None
    cleaned = value.strip()
    if not cleaned or not _PROVIDER_PATTERN.fullmatch(cleaned):
        return None
    return cleaned


def _clean_model_id(value: Any) -> str | None:
    if not isinstance(value, str):
        return None
    cleaned = value.strip()
    if not cleaned or len(cleaned) > _MAX_ID_CHARS or not cleaned.isprintable():
        return None
    return cleaned


def _clean_handle(value: Any) -> str | None:
    if not isinstance(value, str):
        return None
    cleaned = value.strip()
    if not cleaned or len(cleaned) > _MAX_ID_CHARS or not cleaned.isprintable():
        return None
    return cleaned


def _normalize_model_family(model_id: str | None) -> str:
    if not model_id:
        return ""
    cleaned = model_id.strip().lower()
    if "/" in cleaned:
        cleaned = cleaned.rsplit("/", 1)[-1]
    for sep in (":", "@"):
        if sep in cleaned:
            cleaned = cleaned.split(sep, 1)[0]
    return cleaned


def _clean_thinking_block(
    raw: Any,
    *,
    strict: bool,
) -> dict[str, Any] | None:
    if not isinstance(raw, Mapping):
        if strict:
            raise RetainedThinkingError("Thinking block must be an object")
        return None
    unknown = set(raw) - _BLOCK_ALLOWED_FIELDS
    if unknown and strict:
        raise RetainedThinkingError(f"Unsupported thinking block keys: {', '.join(sorted(map(str, unknown)))}")
    block_type = raw.get("type")
    if not isinstance(block_type, str) or block_type not in _ALLOWED_THINKING_TYPES:
        if strict:
            raise RetainedThinkingError(f"Unsupported thinking block type: {block_type!r}")
        return None

    cleaned: dict[str, Any] = {"type": block_type}
    for key in ("text", "signature", "data", "format"):
        if key not in raw or raw[key] is None:
            continue
        val = raw[key]
        if not isinstance(val, str):
            if strict:
                raise RetainedThinkingError(f"Thinking block {key} must be a string")
            continue
        if len(val) > _MAX_FIELD_CHARS:
            if strict:
                raise RetainedThinkingError(f"Thinking block {key} exceeds max length")
            val = val[:_MAX_FIELD_CHARS]
        if key == "format":
            val = val.strip()[:64]
            if not val:
                continue
        cleaned[key] = val

    if block_type == "redacted_thinking":
        if not cleaned.get("data"):
            if strict:
                raise RetainedThinkingError("redacted_thinking block requires non-empty data")
            return None
    else:
        if not cleaned.get("text") and not cleaned.get("data"):
            if strict:
                raise RetainedThinkingError(f"{block_type} block requires text or data")
            return None
    return cleaned


_SHA256_HEX_RE = re.compile(r"^[0-9a-f]{64}$")


def _compute_thinking_blocks_digest(blocks: Sequence[Mapping[str, Any]]) -> str:
    """Compute a canonical SHA-256 hex digest over retained thinking blocks."""
    canonical = [
        {
            k: blk[k]
            for k in sorted(blk.keys())
            if k in _BLOCK_ALLOWED_FIELDS and blk[k] is not None
        }
        for blk in blocks
    ]
    raw = json.dumps(canonical, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


compute_thinking_blocks_digest = _compute_thinking_blocks_digest


def _all_blocks_signed_or_redacted(blocks: Sequence[Mapping[str, Any]]) -> bool:
    """Return True iff every block carries either a provider signature or opaque redacted blob."""
    if not blocks:
        return False
    for blk in blocks:
        btype = blk.get("type")
        if btype == "redacted_thinking":
            if not isinstance(blk.get("data"), str) or not blk["data"].strip():
                return False
        else:
            if not isinstance(blk.get("signature"), str) or not blk["signature"].strip():
                return False
    return True


def _clean_retained_thinking(value: Any, *, strict: bool) -> dict[str, Any] | None:
    if not isinstance(value, Mapping):
        if strict:
            raise RetainedThinkingError("retained_thinking_v1 must be an object")
        return None
    allowed = {"blocks", "provider", "model_id", "signature_intact", "integrity_digest"}
    unknown = set(value) - allowed
    if unknown and strict:
        raise RetainedThinkingError(
            f"Unsupported retained_thinking_v1 keys: {', '.join(sorted(map(str, unknown)))}"
        )

    raw_blocks = value.get("blocks")
    if not isinstance(raw_blocks, Sequence) or isinstance(raw_blocks, (str, bytes)):
        if strict:
            raise RetainedThinkingError("retained_thinking_v1.blocks must be a list")
        return None
    if len(raw_blocks) == 0 or len(raw_blocks) > _MAX_THINKING_BLOCKS:
        if strict:
            raise RetainedThinkingError("retained_thinking_v1.blocks count out of bounds")
        if len(raw_blocks) == 0:
            return None
        raw_blocks = raw_blocks[:_MAX_THINKING_BLOCKS]

    blocks: list[dict[str, Any]] = []
    total_chars = 0
    for item in raw_blocks:
        cleaned = _clean_thinking_block(item, strict=strict)
        if cleaned is None:
            continue
        size = len(cleaned.get("text", "")) + len(cleaned.get("data", "")) + len(cleaned.get("signature", ""))
        if total_chars + size > _MAX_THINKING_TOTAL_CHARS:
            if strict:
                raise RetainedThinkingError("retained_thinking_v1 exceeds maximum total size")
            break
        total_chars += size
        blocks.append(cleaned)

    if not blocks:
        if strict:
            raise RetainedThinkingError("retained_thinking_v1 must contain at least one valid block")
        return None

    result: dict[str, Any] = {"blocks": blocks}
    if "provider" in value and value["provider"] is not None:
        prov = _clean_provider(value["provider"])
        if prov is None:
            if strict:
                raise RetainedThinkingError("Invalid retained_thinking_v1.provider")
        else:
            result["provider"] = prov
    if "model_id" in value and value["model_id"] is not None:
        mid = _clean_model_id(value["model_id"])
        if mid is None:
            if strict:
                raise RetainedThinkingError("Invalid retained_thinking_v1.model_id")
        else:
            result["model_id"] = mid

    sig_intact = value.get("signature_intact")
    if sig_intact is None:
        # Fail closed when signature_intact is omitted (e.g. legacy or hand-edited payloads).
        result["signature_intact"] = False
    elif isinstance(sig_intact, bool):
        result["signature_intact"] = sig_intact
    else:
        if strict:
            raise RetainedThinkingError("retained_thinking_v1.signature_intact must be a bool")
        result["signature_intact"] = False

    if "integrity_digest" in value and value["integrity_digest"] is not None:
        raw_digest = str(value["integrity_digest"]).strip().lower()
        if _SHA256_HEX_RE.fullmatch(raw_digest):
            result["integrity_digest"] = raw_digest
        elif strict:
            raise RetainedThinkingError("Invalid retained_thinking_v1.integrity_digest")
    return result


def sanitize_retained_thinking(value: Any) -> dict[str, Any] | None:
    """Return a sanitized ``retained_thinking_v1`` payload, or ``None`` if invalid/empty."""
    return _clean_retained_thinking(value, strict=False)


def validate_retained_thinking(value: Any) -> dict[str, Any]:
    """Validate and normalize ``retained_thinking_v1``; raise ``RetainedThinkingError`` on invalid input."""
    cleaned = _clean_retained_thinking(value, strict=True)
    if cleaned is None:
        raise RetainedThinkingError("Invalid retained_thinking_v1 payload")
    return cleaned


def _clean_provider_continuation(value: Any, *, strict: bool) -> dict[str, Any] | None:
    if not isinstance(value, Mapping):
        if strict:
            raise RetainedThinkingError("provider_continuation_v1 must be an object")
        return None
    unknown = set(value) - _CONTINUATION_ALLOWED_FIELDS
    if unknown and strict:
        raise RetainedThinkingError(
            f"Unsupported provider_continuation_v1 keys: {', '.join(sorted(map(str, unknown)))}"
        )

    provider = _clean_provider(value.get("provider"))
    if provider is None:
        if strict:
            raise RetainedThinkingError("provider_continuation_v1 requires valid provider")
        return None

    result: dict[str, Any] = {"provider": provider, "run_scoped": True}
    if "model_id" in value and value["model_id"] is not None:
        mid = _clean_model_id(value["model_id"])
        if mid is None:
            if strict:
                raise RetainedThinkingError("Invalid provider_continuation_v1.model_id")
        else:
            result["model_id"] = mid

    has_handle = False
    for handle_key in ("response_id", "previous_response_id", "thread_id", "state_token"):
        if handle_key not in value or value[handle_key] is None:
            continue
        cleaned = _clean_handle(value[handle_key])
        if cleaned is None:
            if strict:
                raise RetainedThinkingError(f"Invalid provider_continuation_v1.{handle_key}")
            continue
        result[handle_key] = cleaned
        has_handle = True

    if "run_scoped" in value and value["run_scoped"] is not True:
        if strict:
            raise RetainedThinkingError("provider_continuation_v1.run_scoped must be True")

    if not has_handle:
        if strict:
            raise RetainedThinkingError("provider_continuation_v1 requires at least one continuation handle")
        return None
    return result


def sanitize_provider_continuation(value: Any) -> dict[str, Any] | None:
    """Return a sanitized ``provider_continuation_v1`` payload, or ``None``."""
    return _clean_provider_continuation(value, strict=False)


def validate_provider_continuation(value: Any) -> dict[str, Any]:
    """Validate and normalize ``provider_continuation_v1``; raise ``RetainedThinkingError`` on invalid input."""
    cleaned = _clean_provider_continuation(value, strict=True)
    if cleaned is None:
        raise RetainedThinkingError("Invalid provider_continuation_v1 payload")
    return cleaned


def extract_retained_thinking_from_choice_message(
    message: Any,
    *,
    provider: str | None = None,
    model_id: str | None = None,
) -> dict[str, Any] | None:
    """Extract normalized ``retained_thinking_v1`` from a non-streaming provider message dict."""
    if not isinstance(message, Mapping):
        return None
    blocks: list[dict[str, Any]] = []

    raw_details = message.get("reasoning_details")
    if isinstance(raw_details, Sequence) and not isinstance(raw_details, (str, bytes)):
        for detail in raw_details:
            if not isinstance(detail, Mapping):
                continue
            detail_type = str(detail.get("type") or "reasoning").strip().lower()
            if detail_type in {"reasoning.encrypted", "redacted_thinking"}:
                data = detail.get("data") or detail.get("encrypted") or detail.get("text")
                if isinstance(data, str) and data:
                    blocks.append({"type": "redacted_thinking", "data": data})
            else:
                text = detail.get("text") or detail.get("thinking") or detail.get("summary")
                if isinstance(text, str) and text:
                    blk: dict[str, Any] = {
                        "type": "thinking" if detail_type == "thinking" else "reasoning",
                        "text": text,
                    }
                    if isinstance(detail.get("signature"), str) and detail["signature"]:
                        blk["signature"] = detail["signature"]
                    blocks.append(blk)

    if not blocks:
        for field_name, block_type in (
            ("thinking", "thinking"),
            ("reasoning_content", "reasoning"),
            ("reasoning", "reasoning"),
            ("analysis", "reasoning"),
        ):
            raw_val = message.get(field_name)
            if isinstance(raw_val, str) and raw_val.strip():
                blk = {"type": block_type, "text": raw_val}
                sig = message.get("thinking_signature") or message.get("signature")
                if isinstance(sig, str) and sig:
                    blk["signature"] = sig
                blocks.append(blk)
                break

    if not blocks:
        return None

    return sanitize_retained_thinking(
        {
            "blocks": blocks,
            "provider": provider,
            "model_id": model_id,
            "signature_intact": _all_blocks_signed_or_redacted(blocks),
            "integrity_digest": _compute_thinking_blocks_digest(blocks),
        }
    )


def extract_provider_continuation_from_response(
    response: Any,
    *,
    provider: str | None = None,
    model_id: str | None = None,
) -> dict[str, Any] | None:
    """Extract run-bound provider continuation handle from a provider response object."""
    if not isinstance(response, Mapping) or not provider:
        return None

    explicit = response.get(PROVIDER_CONTINUATION_KEY)
    if isinstance(explicit, Mapping):
        merged = dict(explicit)
        merged.setdefault("provider", provider)
        if model_id:
            merged.setdefault("model_id", model_id)
        return sanitize_provider_continuation(merged)

    candidate: dict[str, Any] = {"provider": provider, "run_scoped": True}
    if model_id:
        candidate["model_id"] = model_id

    for key in ("response_id", "previous_response_id", "thread_id", "state_token"):
        val = response.get(key)
        if isinstance(val, str) and val.strip():
            candidate[key] = val.strip()

    resp_id = response.get("id")
    if (
        "response_id" not in candidate
        and isinstance(resp_id, str)
        and resp_id.startswith("resp_")
    ):
        candidate["response_id"] = resp_id

    return sanitize_provider_continuation(candidate)


def is_retained_thinking_replay_eligible(
    retained_thinking: Any,
    *,
    target_provider: str | None,
    target_model: str | None = None,
) -> bool:
    """Return True iff ``retained_thinking_v1`` is safe to replay for the target provider/model."""
    cleaned = sanitize_retained_thinking(retained_thinking)
    if not cleaned:
        return False
    if cleaned.get("signature_intact") is not True:
        return False
    if not _all_blocks_signed_or_redacted(cleaned["blocks"]):
        return False
    expected_digest = cleaned.get("integrity_digest")
    if expected_digest is not None and _compute_thinking_blocks_digest(cleaned["blocks"]) != expected_digest:
        return False

    source_provider = (cleaned.get("provider") or "").strip().lower()
    norm_target_provider = (target_provider or "").strip().lower()
    if not source_provider or not norm_target_provider or source_provider != norm_target_provider:
        return False

    source_family = _normalize_model_family(cleaned.get("model_id"))
    if not source_family:
        return False
    target_family = _normalize_model_family(target_model)
    if target_family and source_family != target_family:
        return False

    return True


def build_thinking_replay_fields(
    retained_thinking: Any,
    *,
    target_provider: str | None,
    target_model: str | None = None,
) -> dict[str, Any]:
    """Return provider-replayable fields (``reasoning_content`` / ``reasoning_details``) when eligible."""
    if not is_retained_thinking_replay_eligible(
        retained_thinking,
        target_provider=target_provider,
        target_model=target_model,
    ):
        return {}
    cleaned = sanitize_retained_thinking(retained_thinking)
    if not cleaned:
        return {}
    blocks = cleaned["blocks"]
    text_parts = [blk["text"] for blk in blocks if isinstance(blk.get("text"), str) and blk["text"]]
    fields: dict[str, Any] = {}
    if text_parts:
        fields["reasoning_content"] = "\n".join(text_parts)
    if any(
        blk.get("signature") or blk.get("type") == "redacted_thinking" or len(blocks) > 1
        for blk in blocks
    ):
        fields["reasoning_details"] = [dict(blk) for blk in blocks]
    return fields


def strip_run_bound_continuation(extra: Mapping[str, Any] | None) -> tuple[dict[str, Any], bool]:
    """Return a copy of ``extra`` with run-bound continuation handles removed."""
    if not isinstance(extra, Mapping):
        return {}, False
    cleaned = dict(extra)
    stripped = PROVIDER_CONTINUATION_KEY in cleaned
    cleaned.pop(PROVIDER_CONTINUATION_KEY, None)
    return cleaned, stripped


__all__ = [
    "CONTINUATION_METADATA_KEYS",
    "PROVIDER_CONTINUATION_KEY",
    "RETAINED_THINKING_KEY",
    "RetainedThinkingError",
    "build_thinking_replay_fields",
    "compute_thinking_blocks_digest",
    "extract_provider_continuation_from_response",
    "extract_retained_thinking_from_choice_message",
    "is_retained_thinking_replay_eligible",
    "sanitize_provider_continuation",
    "sanitize_retained_thinking",
    "strip_run_bound_continuation",
    "validate_provider_continuation",
    "validate_retained_thinking",
]
