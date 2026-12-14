"""Strict image-search arguments and shared, provider-independent contracts."""

from __future__ import annotations

import base64
import binascii
import ipaddress
import math
import re
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass
from datetime import datetime
from typing import Annotated, Any, Literal
from urllib.parse import urlsplit

from pydantic import BaseModel, BeforeValidator, ConfigDict, Field, ValidationError, model_serializer, model_validator

Operation = Literal["sources", "similar", "identify"]
SubmissionMethod = Literal["public_url", "direct", "staged"]
PermissionCheck = Callable[[str], Awaitable[Literal["allow", "ask", "deny"]]]
MAX_IMAGE_BYTES = 3 * 1024 * 1024
MAX_IMAGE_PIXELS = 16_000_000
MAX_RESPONSE_BYTES = 256 * 1024
IMAGE_MIME_TYPES = frozenset({"image/jpeg", "image/png", "image/webp"})


def managed_image_url_prefixes(public_base_url: str | None) -> tuple[str, ...]:
    """Build managed route boundaries from administrator configuration only."""
    if not public_base_url:
        return ()
    return tuple(
        public_base_url.rstrip("/") + path
        for path in ("/api/v1/files", "/api/v1/media", "/api/v1/research/image-staging")
    )


@dataclass(frozen=True)
class SearchContext:
    """Trusted identity and request-scoped URL permission enforcement."""

    user_id: str
    roles: frozenset[str]
    request_id: str
    check_url: PermissionCheck
    managed_url_prefixes: tuple[str, ...] = ()
    preflight: Callable[[Operation, ImageSearchRequest], Awaitable[None]] | None = None


@dataclass(frozen=True)
class ImageLimits:
    """Decoded file limits for one selected submission method."""

    max_bytes: int
    max_pixels: int
    mime_types: frozenset[str]
    max_width: int | None = None
    max_height: int | None = None

    def __post_init__(self) -> None:
        for value in (self.max_bytes, self.max_pixels, self.max_width, self.max_height):
            if value is not None and (type(value) is not int or value < 1):
                raise ValueError("Image limits must be positive integers")
        if not self.mime_types or not self.mime_types <= IMAGE_MIME_TYPES:
            raise ValueError("Image limits require supported MIME types")


@dataclass(frozen=True)
class ResolvedImage:
    """Validated original bytes; public provenance is assigned by acquisition."""

    data: bytes
    mime_type: str
    width: int
    height: int
    public_url: str | None


@dataclass(frozen=True)
class BackendSelection:
    """Authorized backend and method resolved before reading any image."""

    backend_id: str
    provider: str
    operation: Operation
    method: SubmissionMethod
    limits: ImageLimits
    limit: int


class ImageSearchError(Exception):
    """Safe failure suitable for equivalent REST and MCP error mapping."""

    def __init__(self, reason_code: str, message: str, *, retry_after_seconds: float | None = None) -> None:
        super().__init__(message)
        self.reason_code = reason_code
        self.message = message
        self.retry_after_seconds = (
            retry_after_seconds
            if retry_after_seconds is not None
            and type(retry_after_seconds) in (int, float)
            and 0 <= retry_after_seconds <= 3600
            and math.isfinite(retry_after_seconds)
            else None
        )


def _http_url(value: Any) -> str:
    """Validate references without repairing original characters or credentials."""
    if not isinstance(value, str) or any(ord(char) <= 32 or ord(char) == 127 for char in value):
        raise ValueError("Invalid HTTP URL")
    try:
        parts = urlsplit(value)
        port = parts.port
    except ValueError as exc:
        raise ValueError("Invalid HTTP URL") from exc
    if (
        parts.scheme not in {"http", "https"}
        or not parts.hostname
        or parts.username is not None
        or parts.password is not None
    ):
        raise ValueError("HTTP URL without credentials required")
    if "\\" in value or port == 0:
        raise ValueError("Invalid HTTP URL")
    return value


def _public_url(value: Any) -> str:
    url = _http_url(value)
    hostname = urlsplit(url).hostname
    if not hostname or hostname == "localhost" or hostname.endswith((".localhost", ".local")):
        raise ValueError("Public image URL required")
    try:
        address = ipaddress.ip_address(hostname)
    except ValueError:
        return url
    if not address.is_global:
        raise ValueError("Public image URL required")
    return url


def _trim(value: Any) -> Any:
    return value.strip() if isinstance(value, str) else value


HttpURL = Annotated[str, BeforeValidator(_http_url), Field(min_length=1, max_length=8192)]
PublicURL = Annotated[str, BeforeValidator(_public_url), Field(min_length=1, max_length=8192)]
Title = Annotated[str, Field(min_length=1, max_length=500)]
Description = Annotated[str, Field(min_length=1, max_length=2000)]
PositiveInt = Annotated[int, Field(gt=0)]


class StrictModel(BaseModel):
    """Shared strict validation; unknown protocol fields are never accepted."""

    model_config = ConfigDict(extra="forbid", strict=True)


class ImageSearchRequest(StrictModel):
    """Exactly one original image source with omitted option defaults preserved."""

    image_url: PublicURL | None = None
    upload_id: PositiveInt | None = None
    image_base64: Annotated[str, Field(min_length=1, max_length=4 * ((MAX_IMAGE_BYTES + 2) // 3))] | None = None
    mime_type: Literal["image/jpeg", "image/png", "image/webp"] | None = None
    backend: Annotated[str, Field(min_length=1, max_length=64)] | None = None
    limit: Annotated[int, Field(ge=1, le=25)] | None = None
    language: Annotated[str, BeforeValidator(_trim), Field(min_length=1, max_length=16)] | None = None
    query: Annotated[str, BeforeValidator(_trim), Field(min_length=1, max_length=500)] | None = None

    @model_validator(mode="before")
    @classmethod
    def validate_original(cls, raw: Any) -> Any:
        """Reject conflicting/null sources and bound inline bytes before decoding."""
        if not isinstance(raw, dict):
            raise ValueError("Image request must be an object")
        present = {key for key in ("image_url", "upload_id", "image_base64") if key in raw}
        if len(present) != 1 or any(raw[key] is None for key in present):
            raise ValueError("Exactly one non-null image source is required")
        if any(value is None for value in raw.values()):
            raise ValueError("Explicit null arguments are not supported")
        if ("mime_type" in raw) != ("image_base64" in present):
            raise ValueError("MIME type is required only with inline image data")
        if "image_base64" in present:
            value = raw["image_base64"]
            if not isinstance(value, str) or len(value) > 4 * ((MAX_IMAGE_BYTES + 2) // 3):
                raise ValueError("Inline image exceeds encoded byte limit")
            try:
                decoded = base64.b64decode(value, validate=True)
            except (ValueError, binascii.Error) as exc:
                raise ValueError("Strict base64 image data required") from exc
            if not decoded or len(decoded) > MAX_IMAGE_BYTES:
                raise ValueError("Inline image exceeds decoded byte limit")
        return raw


class Score(StrictModel):
    """Finite provider score with its original documented scale."""

    value: Annotated[float, Field(allow_inf_nan=False)]
    scale: Description

    @model_validator(mode="before")
    @classmethod
    def numeric_value(cls, raw: Any) -> Any:
        if isinstance(raw, dict) and type(raw.get("value")) not in {int, float}:
            raise ValueError("Score must be a finite number")
        return raw


class Warning(StrictModel):
    """Bounded untrusted warning text, returned as data only."""

    code: Annotated[str, Field(min_length=1, max_length=64, pattern=r"^[a-z][a-z0-9_]*$")]
    message: Description


class CollectionScope(StrictModel):
    """Trusted configured index scope; private instances expose one collection."""

    kind: Literal["web", "private"]
    name: Title | None = None

    @model_validator(mode="after")
    def collection_name(self) -> CollectionScope:
        if (self.kind == "private") != (self.name is not None):
            raise ValueError("Only private collections require a name")
        return self


def _opaque_asset(value: Any) -> str:
    if not isinstance(value, str) or value.startswith(("/", "\\")) or ":" in value or "\\" in value:
        raise ValueError("Opaque asset identifier required")
    if any(ord(char) < 32 or ord(char) == 127 for char in value):
        raise ValueError("Opaque asset identifier required")
    return value


AssetID = Annotated[str, BeforeValidator(_opaque_asset), Field(min_length=1, max_length=2000)]


class Evidence(StrictModel):
    """A page or private asset supporting the provider's named candidate."""

    title: Title
    page_url: HttpURL | None = None
    asset_id: AssetID | None = None

    @model_validator(mode="after")
    def reference_required(self) -> Evidence:
        if self.page_url is None and self.asset_id is None:
            raise ValueError("A page URL or private asset identifier is required")
        return self


class SourceResult(Evidence):
    """Provider copy-match evidence; first-seen never implies authorship."""

    image_url: HttpURL | None = None
    thumbnail_url: HttpURL | None = None
    width: PositiveInt | None = None
    height: PositiveInt | None = None
    match_type: Literal["exact", "modified", "unknown"] | None = None
    provider_match_type: Description | None = None
    first_seen_at: Description | None = None
    first_seen_raw: Description | None = None
    score: Score | None = None

    @model_validator(mode="after")
    def timestamp_precision(self) -> SourceResult:
        if self.first_seen_at is not None and not _full_timestamp(self.first_seen_at):
            raise ValueError("First-seen timestamp requires full precision and timezone")
        return self


class Product(StrictModel):
    """Provider representations, without currency or price conversion."""

    name: Title | None = None
    price: Description | None = None
    currency: Description | None = None
    availability: Description | None = None


class SimilarResult(Evidence):
    """Visual/product match with provider scores and references."""

    image_url: HttpURL | None = None
    thumbnail_url: HttpURL | None = None
    width: PositiveInt | None = None
    height: PositiveInt | None = None
    score: Score | None = None
    product: Product | None = None


class IdentificationResult(StrictModel):
    """A named provider candidate backed by at least one supporting reference."""

    name: Title
    entity_type: Literal["object", "product", "landmark", "unknown"]
    evidence: Annotated[list[Evidence], Field(min_length=1, max_length=5)]
    confidence: Score | None = None


class ImageSearchResult(StrictModel):
    """Shared nine-field success envelope with operation-specific entries."""

    ok: Literal[True] = True
    operation: Operation
    backend: Annotated[str, Field(min_length=1, max_length=64)]
    provider: Annotated[str, Field(min_length=1, max_length=64)]
    collection_scope: CollectionScope
    result_count: Annotated[int, Field(ge=0, le=25)]
    truncated: bool
    results: Annotated[list[SourceResult | SimilarResult | IdentificationResult], Field(max_length=25)]
    warnings: Annotated[list[Warning], Field(max_length=20)]

    @model_validator(mode="before")
    @classmethod
    def operation_entries(cls, raw: Any) -> Any:
        if isinstance(raw, dict) and raw.get("ok", True) is not True:
            raise ValueError("Success envelope requires literal true")
        if isinstance(raw, dict) and raw.get("operation") in ("sources", "similar", "identify"):
            model = {"sources": SourceResult, "similar": SimilarResult, "identify": IdentificationResult}[
                raw["operation"]
            ]
            if isinstance(raw.get("results"), list):
                raw = dict(raw)
                raw["results"] = [model.model_validate(entry) for entry in raw["results"]]
        return raw

    @model_validator(mode="after")
    def result_count_matches(self) -> ImageSearchResult:
        if self.result_count != len(self.results):
            raise ValueError("Result count does not match entries")
        if self.collection_scope.kind == "web":
            references = [
                evidence
                for entry in self.results
                for evidence in (entry.evidence if isinstance(entry, IdentificationResult) else [entry])
            ]
            if any(reference.asset_id is not None for reference in references):
                raise ValueError("Asset identifiers require a private collection")
        return self

    @model_serializer(mode="wrap")
    def omit_unavailable(self, handler: Any) -> Any:
        """Omit unavailable optional fields even with default serialization options."""
        return _omit_none(handler(self))


class InputLimits(StrictModel):
    """Protocol limits for image_url or decoded image_base64 input."""

    mime_types: Annotated[list[Literal["image/jpeg", "image/png", "image/webp"]], Field(min_length=1)]
    max_image_bytes: PositiveInt
    max_image_pixels: PositiveInt
    max_width: PositiveInt | None = None
    max_height: PositiveInt | None = None


class OperationOptions(StrictModel):
    """Supported refinements; absence never grants option support."""

    query: bool = False
    language: bool = False


class BackendCapabilities(StrictModel):
    """Validated provider facts, independent of caller identity and local policy."""

    schema_version: Annotated[int, Field(ge=1, le=1)]
    operations: Annotated[list[Operation], Field(min_length=1)]
    max_results: PositiveInt
    input_limits: Annotated[dict[Literal["image_url", "image_base64"], InputLimits], Field(min_length=1)]
    options: dict[Operation, OperationOptions]

    @model_validator(mode="after")
    def consistent_operations(self) -> BackendCapabilities:
        if set(self.options) != set(self.operations) or len(set(self.operations)) != len(self.operations):
            raise ValueError("Capabilities require exactly one options entry per operation")
        return self


class BackendConfig(StrictModel):
    """Administrator-only settings; this object must never be discovery output."""

    provider: Literal["serpapi_google_lens", "serpapi_bing_visual", "tineye", "custom_http"]
    base_url: HttpURL
    credential_ref: Description | None = None
    allowed_user_ids: list[Description] = Field(default_factory=list)
    allowed_roles: list[Description] = Field(default_factory=list)
    collection_scope: CollectionScope = Field(default_factory=lambda: CollectionScope(kind="web"))
    # Administrator attestation only; this does not verify upstream isolation.
    collection_credential_scoped: bool = False
    self_hosted: bool = False
    forwards_externally: bool = True
    allow_private_images: bool = False
    operations: Annotated[list[Operation], Field(min_length=1)]
    input_limits: Annotated[dict[Literal["image_url", "image_base64"], InputLimits], Field(min_length=1)]
    options: dict[Operation, OperationOptions] = Field(default_factory=dict)
    max_results: PositiveInt = 25

    @model_validator(mode="after")
    def private_scope(self) -> BackendConfig:
        if self.collection_scope.kind == "private" and not self.collection_credential_scoped:
            raise ValueError("Private collection requires scoped endpoint/credential configuration")
        if not set(self.options) <= set(self.operations):
            raise ValueError("Options must refer to configured operations")
        return self


class SubmissionCapabilities(InputLimits):
    """Effective sanitized method limits and compatible caller source types."""

    input_types: Annotated[list[Literal["image_url", "upload_id", "image_base64"]], Field(min_length=1)]


class BackendInventory(StrictModel):
    """Caller-visible entry; no credentials, endpoints, grants, or storage paths."""

    backend: Annotated[str, Field(min_length=1, max_length=64)]
    provider: Annotated[str, Field(min_length=1, max_length=64)]
    collection_scope: CollectionScope
    operations: Annotated[list[Operation], Field(min_length=1)]
    options: dict[Operation, OperationOptions]
    max_results: Annotated[int, Field(ge=1, le=25)]
    default_limit: Annotated[int, Field(ge=1, le=10)]
    default_operations: list[Operation] = Field(default_factory=list)
    submission_methods: dict[SubmissionMethod, SubmissionCapabilities]

    @model_validator(mode="after")
    def advertised_capabilities(self) -> BackendInventory:
        """Do not serialize capabilities the bundled adapters cannot substantiate."""
        if (self.provider == "serpapi_google_lens" and "identify" in self.operations) or (
            self.provider == "tineye" and any(operation != "sources" for operation in self.operations)
        ):
            raise ValueError("Provider operation cannot be advertised")
        if self.default_limit != min(10, self.max_results):
            raise ValueError("Default limit must reflect the effective result maximum")
        if not set(self.options) <= set(self.operations):
            raise ValueError("Options must refer to advertised operations")
        if len(set(self.default_operations)) != len(self.default_operations) or not set(self.default_operations) <= set(
            self.operations
        ):
            raise ValueError("Defaults must be unique advertised operations")
        return self


def _full_timestamp(value: str) -> bool:
    """Accept only explicitly zoned ISO timestamps with seconds precision."""
    if not re.fullmatch(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:\.\d+)?(?:Z|[+-]\d{2}:\d{2})", value):
        return False
    try:
        return datetime.fromisoformat(value.replace("Z", "+00:00")).tzinfo is not None
    except ValueError:
        return False


def _omit_none(value: Any) -> Any:
    if isinstance(value, dict):
        return {key: _omit_none(item) for key, item in value.items() if item is not None}
    if isinstance(value, list):
        return [_omit_none(item) for item in value]
    return value


def _bounded_fields(
    model: type[StrictModel],
    raw: Mapping[str, Any],
    warn: Callable[[str, str], None],
    *,
    defer_identifier_bounds: bool = False,
) -> dict[str, Any]:
    """Allowlist fields; clip prose, but reject oversized identifiers intact."""
    cleaned = {key: value for key, value in raw.items() if key in model.model_fields and value is not None}
    for key, value in cleaned.items():
        if isinstance(value, str):
            if any(0xD800 <= ord(char) <= 0xDFFF for char in value):
                raise ValueError("Invalid Unicode text")
            maximum = 8192 if key.endswith("_url") else (500 if key in {"title", "name"} else 2000)
            if len(value) > maximum:
                if key.endswith("_url") or key == "asset_id":
                    if defer_identifier_bounds:
                        continue
                    raise OverflowError("Oversized result identifier")
                cleaned[key] = value[:maximum]
                warn("text_clipped", "Provider descriptive text was clipped")
    for key, nested_model in (("score", Score), ("confidence", Score), ("product", Product)):
        if key in cleaned and isinstance(cleaned[key], Mapping):
            cleaned[key] = _bounded_fields(nested_model, cleaned[key], warn)
    return cleaned


def normalize_result(
    operation: Operation, payload: Mapping[str, Any], *, selection: BackendSelection, collection: CollectionScope
) -> ImageSearchResult:
    """Normalize adapter-owned result fields into the bounded public envelope."""
    invalid = ImageSearchError("provider_response_invalid", "Provider returned invalid image-search results")
    if (
        not isinstance(payload, Mapping)
        or not isinstance(payload.get("results"), list)
        or type(payload.get("truncated", False)) is not bool
        or payload.get("ok", True) is not True
        or (
            "schema_version" in payload
            and (type(payload["schema_version"]) is not int or payload["schema_version"] != 1)
        )
        or not isinstance(payload.get("warnings", []), list)
        or operation != selection.operation
    ):
        raise invalid
    truncated = payload.get("truncated", False)
    warnings: list[Warning] = []
    if selection.method == "public_url":
        warnings.append(Warning(code="provider_refetches_url", message="Provider may fetch the public image URL again"))

    def warn(code: str, message: str) -> None:
        nonlocal truncated
        truncated = True
        if len(warnings) < 20 and not any(warning.code == code for warning in warnings):
            warnings.append(Warning(code=code, message=message))

    for raw in payload.get("warnings", []):
        try:
            if not isinstance(raw, Mapping):
                raise ValueError("Invalid warning")
            item = _bounded_fields(Warning, raw, warn)
            # Codes are identifiers, not descriptive text.
            if not isinstance(item.get("code"), str) or len(item["code"]) > 64:
                raise ValueError("Invalid warning code")
            warning = Warning.model_validate(item)
        except (ValidationError, ValueError, OverflowError):
            warn("malformed_warning", "A malformed provider warning was omitted")
            continue
        if selection.method == "public_url" and warning.code == "provider_refetches_url":
            # The transport notice above is already present during final normalization.
            continue
        if len(warnings) < 20:
            warnings.append(warning)
        else:
            truncated = True
            if warning.code == "insufficient_identification_evidence" and not any(
                existing.code == warning.code for existing in warnings
            ):
                warnings[-1] = warning
    model = {"sources": SourceResult, "similar": SimilarResult, "identify": IdentificationResult}.get(operation)
    if model is None:
        raise invalid
    results: list[SourceResult | SimilarResult | IdentificationResult] = []
    acceptable = 0
    for raw in payload["results"]:
        try:
            if not isinstance(raw, Mapping):
                raise ValueError("Result must be an object")
            entry = _bounded_fields(model, raw, warn)
            if operation == "identify":
                evidence = entry.get("evidence", [])
                if not isinstance(evidence, list):
                    raise ValueError("Evidence must be a list")
                visual_match = "name" not in entry and isinstance(raw.get("title"), str)
                if visual_match:
                    visual = SimilarResult.model_validate(_bounded_fields(SimilarResult, raw, warn))
                    if collection.kind == "web" and visual.asset_id is not None:
                        raise ValueError("Private asset in web collection")
                elif (
                    not isinstance(entry.get("name"), str)
                    or not entry["name"]
                    or entry.get("entity_type") not in ("object", "product", "landmark", "unknown")
                ):
                    raise ValueError("Malformed identification name or type")
                if "confidence" in entry:
                    Score.model_validate(entry["confidence"])
                if not evidence or visual_match:
                    acceptable += 1
                    if not any(w.code == "insufficient_identification_evidence" for w in warnings):
                        if len(warnings) == 20:
                            warnings.pop()
                            truncated = True
                        warnings.append(
                            Warning(
                                code="insufficient_identification_evidence",
                                message="Provider returned no sufficient identification evidence",
                            )
                        )
                    continue
                links: list[Evidence] = []
                oversized_evidence = False
                for link in evidence:
                    try:
                        if not isinstance(link, Mapping):
                            raise ValueError("Evidence must be an object")
                        link = _bounded_fields(Evidence, link, warn, defer_identifier_bounds=True)
                        parsed = Evidence.model_validate(link)
                        if collection.kind == "web" and parsed.asset_id is not None:
                            raise ValueError("Private asset in web collection")
                    except ValidationError as exc:
                        # Size-only validation failures are omissions, not malformed references.
                        errors = exc.errors(include_input=False)
                        if (
                            errors
                            and all(
                                error["type"] in {"string_too_long", "too_long"}
                                and error["loc"] in {("page_url",), ("asset_id",)}
                                for error in errors
                            )
                            and not (collection.kind == "web" and link.get("asset_id") is not None)
                        ):
                            oversized_evidence = True
                            warn(
                                "identifier_oversized", "An evidence reference with an oversized identifier was omitted"
                            )
                        else:
                            warn("malformed_evidence", "A malformed evidence reference was omitted")
                        continue
                    except (ValueError, OverflowError):
                        warn("malformed_evidence", "A malformed evidence reference was omitted")
                        continue
                    if len(links) < 5:
                        links.append(parsed)
                    else:
                        warn("evidence_truncated", "Identification evidence was limited to five references")
                if not links:
                    if oversized_evidence:
                        acceptable += 1
                        continue
                    raise ValueError("All identification evidence was malformed")
                entry["evidence"] = links
            elif (
                operation == "sources"
                and isinstance(entry.get("first_seen_at"), str)
                and not _full_timestamp(entry["first_seen_at"])
            ):
                entry.setdefault("first_seen_raw", entry["first_seen_at"])
                del entry["first_seen_at"]
            parsed_entry = model.model_validate(entry)
            if collection.kind == "web" and isinstance(parsed_entry, Evidence) and parsed_entry.asset_id is not None:
                raise ValueError("Private asset in web collection")
        except OverflowError:
            # Bounds-driven omission is distinct from an invalid provider result.
            acceptable += 1
            warn("identifier_oversized", "A result with an oversized identifier was omitted")
            continue
        except (ValidationError, ValueError):
            warn("malformed_result", "A malformed provider result was omitted")
            continue
        acceptable += 1
        if len(results) < selection.limit:
            results.append(parsed_entry)
        else:
            warn("results_truncated", "Provider results exceeded the requested limit")
    if payload["results"] and not acceptable:
        raise invalid
    result = ImageSearchResult(
        operation=operation,
        backend=selection.backend_id,
        provider=selection.provider,
        collection_scope=collection,
        result_count=len(results),
        truncated=truncated,
        results=results,
        warnings=warnings,
    )
    while len(result.model_dump_json().encode("utf-8")) > MAX_RESPONSE_BYTES:
        if not result.results:
            raise invalid
        result.results.pop()
        result.result_count = len(result.results)
        result.truncated = True
        if len(result.warnings) < 20 and not any(w.code == "response_truncated" for w in result.warnings):
            result.warnings.append(
                Warning(code="response_truncated", message="Results were omitted to bound the response size")
            )
    return result
