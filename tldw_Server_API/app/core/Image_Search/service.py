"""One application-owned image search dispatcher for REST and MCP."""

from __future__ import annotations

import asyncio
import time
from collections.abc import Awaitable, Callable, Mapping
from contextlib import AbstractContextManager, nullcontext
from dataclasses import replace
from typing import Any, Literal
from urllib.parse import unquote

import httpx
from loguru import logger

from ..Resource_Governance.governor import ResourceGovernor
from ..Resource_Governance.policy_loader import PolicyLoader
from ..Storage.storage_interface import StorageBackend
from .admission import admit, check_governor_topology
from .config import backend_inventory, select_backend
from .contracts import (
    BackendCapabilities,
    BackendConfig,
    BackendInventory,
    ImageLimits,
    ImageSearchError,
    ImageSearchRequest,
    ImageSearchResult,
    Operation,
    SearchContext,
    Warning,
    normalize_result,
)
from .images import resolve_image
from .staging import StagedImage, StagingService


class ImageSearchService:
    """Reuse app dependencies; acquire owner-scoped database sessions per call."""

    def __init__(
        self,
        *,
        backends: Mapping[str, BackendConfig],
        defaults: Mapping[Operation, str],
        adapters: Mapping[str, Callable[..., Awaitable[Mapping[str, Any]]]],
        capabilities: Callable[[], Mapping[str, BackendCapabilities]],
        governor: ResourceGovernor,
        policy_loader: Callable[[], PolicyLoader],
        source_client: httpx.AsyncClient,
        provider_client: httpx.AsyncClient,
        storage: StorageBackend,
        media_db_factory: Callable[[SearchContext], AbstractContextManager[Any]],
        authorize: Callable[[Operation, SearchContext], Awaitable[bool]],
        roles_for_user: Callable[[str], Awaitable[frozenset[str]]] | None = None,
        service_limits: ImageLimits | None = None,
        single_worker: bool = False,
        private_submission: Literal["disabled", "direct", "staged"] = "disabled",
        staging: StagingService | None = None,
    ) -> None:
        self.backend_configs = backends
        self.defaults = defaults
        self.adapters = adapters
        self.capabilities = capabilities
        self.governor = governor
        self.policy_loader = policy_loader
        self.source_client = source_client
        self.provider_client = provider_client
        self.storage = storage
        self.media_db_factory = media_db_factory
        self.authorize = authorize
        self.roles_for_user = roles_for_user
        self.service_limits = service_limits
        self.single_worker = single_worker
        self.private_submission = private_submission
        self.staging = staging

    def _check_policies(self) -> None:
        """Inspect the actual reloadable app policy source before paid work."""
        try:
            loader = self.policy_loader()
            for policy_id, scope in (("image_search.requests", "user"), ("image_search.backend", "service")):
                policy = loader.get_policy(policy_id)
                if not isinstance(policy, dict) or policy.get("fail_mode") != "fail_closed":
                    raise ValueError("Missing fail-closed policy")
                if set(policy.get("scopes", [])) not in ({"entity"}, {scope}):
                    raise ValueError("Independent entity scope required")
                rule = policy.get("requests" if scope == "user" else "streams", {})
                count = rule.get("rpm" if scope == "user" else "max_concurrent")
                if type(count) is not int or count < 1:
                    raise ValueError("Positive capacity required")
                if scope == "service":
                    ttl = rule.get("ttl_sec")
                    if type(ttl) is not int or ttl < 70:
                        raise ValueError("Lease must cover execution and cleanup")
        except (AttributeError, RuntimeError, TypeError, ValueError):
            raise ImageSearchError("backend_unavailable", "Image search admission is not safely configured") from None

    async def backends(self, context: SearchContext) -> list[BackendInventory]:
        """List current accessible facts without refreshing or fetching images."""
        try:
            async with asyncio.timeout(60):
                context = await self._current_context(context)
                return await self._backends(context)
        except TimeoutError:
            raise ImageSearchError("deadline_exceeded", "Image search deadline exceeded") from None

    async def _current_context(self, context: SearchContext) -> SearchContext:
        if self.roles_for_user is not None:
            try:
                roles = await self.roles_for_user(context.user_id)
            except ImageSearchError:
                raise
            except (ValueError, TypeError):
                raise ImageSearchError("permission_denied", "Image search authorization failed") from None
            except Exception as exc:  # noqa: BLE001 - sanitize pre-admission role lookup errors
                if isinstance(exc, TimeoutError):
                    raise
                raise ImageSearchError("backend_unavailable", "Image search authorization unavailable") from None
            return replace(context, roles=roles)
        return context

    async def _authorize_operation(self, operation: Operation, context: SearchContext) -> bool:
        try:
            return bool(await self.authorize(operation, context))
        except ImageSearchError:
            raise
        except Exception as exc:  # noqa: BLE001 - sanitize pre-admission authorization errors
            if isinstance(exc, TimeoutError):
                raise
            raise ImageSearchError("backend_unavailable", "Image search authorization unavailable") from None

    async def _backends(self, context: SearchContext) -> list[BackendInventory]:
        supported: tuple[Operation, ...] = ("sources", "similar", "identify")
        allowed = {operation for operation in supported if await self._authorize_operation(operation, context)}
        inventory = backend_inventory(
            context,
            self.backend_configs,
            self.defaults,
            self.capabilities(),
            self.private_submission,
            self.staging is not None,
            service_limits=self.service_limits,
        )
        result = []
        for entry in inventory:
            operations = [operation for operation in entry.operations if operation in allowed]
            if operations:
                entry.operations = operations
                entry.default_operations = [operation for operation in entry.default_operations if operation in allowed]
                entry.options = {
                    operation: options for operation, options in entry.options.items() if operation in allowed
                }
                result.append(entry)
        return result

    async def search(
        self, operation: Operation, request: ImageSearchRequest, context: SearchContext
    ) -> ImageSearchResult:
        """Validate, authorize, admit, acquire and dispatch under one deadline."""
        started = time.monotonic()
        try:
            result = await self._search(operation, request, context)
        except TimeoutError:
            raise ImageSearchError("deadline_exceeded", "Image search deadline exceeded") from None
        logger.bind(
            operation=operation,
            backend=result.backend,
            result_count=result.result_count,
            duration_ms=(time.monotonic() - started) * 1000,
        ).debug("Image search completed")
        return result

    async def _search(
        self, operation: Operation, request: ImageSearchRequest, context: SearchContext
    ) -> ImageSearchResult:
        """Keep cancellation-resistant cleanup outside the execution budget."""
        deadline = None
        staged = None
        entered = False
        result = None
        try:
            async with asyncio.timeout(60):
                raw = request.model_dump(exclude_unset=True) if isinstance(request, ImageSearchRequest) else request
                request = ImageSearchRequest.model_validate(raw)
                context = await self._current_context(context)
                if context.preflight is not None:
                    await context.preflight(operation, request)
                if operation not in ("sources", "similar", "identify") or not await self._authorize_operation(operation, context):
                    raise ImageSearchError("permission_denied", "Image search operation is not permitted")
                selection = select_backend(
                    operation,
                    request,
                    context,
                    self.backend_configs,
                    self.defaults,
                    self.capabilities(),
                    self.private_submission,
                    self.staging is not None,
                    service_limits=self.service_limits,
                )
                adapter = self.adapters.get(selection.backend_id)
                if adapter is None:
                    raise ImageSearchError("backend_unavailable", "Image search backend is unavailable")
                self._check_policies()
                await check_governor_topology(self.governor, single_worker=self.single_worker)
                lease = admit(self.governor, context, selection.backend_id, cleanup_deadline=lambda: deadline)
                try:
                    await lease.__aenter__()
                    entered = True
                    self._check_policies()
                    context = await self._current_context(context)
                    # Reloaded grants are checked again after any admission wait.
                    config = self.backend_configs[selection.backend_id]
                    selection = select_backend(
                        operation,
                        ImageSearchRequest.model_validate({**raw, "backend": selection.backend_id}),
                        context,
                        self.backend_configs,
                        self.defaults,
                        self.capabilities(),
                        self.private_submission,
                        self.staging is not None,
                        service_limits=self.service_limits,
                    )
                    if not await self.authorize(operation, context):
                        raise ImageSearchError("permission_denied", "Image search operation is not permitted")
                    db_scope = self.media_db_factory(context) if request.upload_id is not None else nullcontext(None)
                    with db_scope as media_db:
                        image = await resolve_image(
                            request,
                            selection,
                            context,
                            client=self.source_client,
                            media_db=media_db,
                            storage=self.storage,
                        )
                    submission_url = image.public_url if selection.method == "public_url" else None
                    if selection.method == "staged":
                        if self.staging is None:
                            raise ImageSearchError("staging_unavailable", "Image staging is unavailable")
                        staged = await self.staging.create(image, context, config)
                        submission_url = staged.url
                    payload = await adapter(
                        operation,
                        request,
                        selection,
                        image,
                        submission_url,
                        client=self.provider_client,
                        config=config,
                    )
                    result = normalize_result(
                        operation, payload, selection=selection, collection=config.collection_scope
                    )
                    if staged is not None:
                        result = _exclude_staging_secret(result, staged)
                except ImageSearchError:
                    raise
                except Exception:  # noqa: BLE001 - no raw provider or input exception text may escape
                    raise ImageSearchError("backend_unavailable", "Image search failed") from None
        finally:
            if entered:
                deadline = asyncio.get_running_loop().time() + 10
                cleanup = asyncio.create_task(self._cleanup(staged, lease, deadline))
                cancelled = False
                while not cleanup.done():
                    try:
                        await asyncio.shield(cleanup)
                    except asyncio.CancelledError:
                        cancelled = True
                failed = cleanup.result()
                if cancelled:
                    raise asyncio.CancelledError
                if failed and result is not None:
                    _append_final_warning(
                        result, Warning(code="cleanup_pending", message="Image cleanup remains pending")
                    )
        # Call-specific privacy and cleanup warnings must retain the same total envelope cap.
        return normalize_result(operation, result.model_dump(), selection=selection, collection=config.collection_scope)

    async def _cleanup(self, staged: StagedImage | None, lease: Any, deadline: float) -> bool:
        """Revoke then release with one total budget; staging retains failed custody."""
        failed = False
        try:
            if staged is not None:
                if self.staging is None:
                    raise ImageSearchError("staging_unavailable", "Image staging is unavailable")
                async with asyncio.timeout_at(deadline):
                    await self.staging.revoke(staged.token)
        except Exception:  # noqa: BLE001 - preserve safe results and staging sweeper custody
            failed = True
        finally:
            try:
                await lease.__aexit__(None, None, None)
            except Exception:  # noqa: BLE001 - never expose governor or provider exception content
                failed = True
        return failed


def _exclude_staging_secret(result: ImageSearchResult, staged: StagedImage) -> ImageSearchResult:
    """Drop untrusted entries reflecting the call's bearer secret in any field."""
    safe = [entry for entry in result.results if staged.token not in unquote(entry.model_dump_json())]
    warnings = [warning for warning in result.warnings if staged.token not in unquote(warning.model_dump_json())]
    if len(safe) != len(result.results) or len(warnings) != len(result.warnings):
        if any(w.code == "insufficient_identification_evidence" for w in result.warnings) and not any(
            w.code == "insufficient_identification_evidence" for w in warnings
        ):
            warnings.append(
                Warning(
                    code="insufficient_identification_evidence",
                    message="Provider returned no sufficient identification evidence",
                )
            )
        result.results = safe
        result.result_count = len(safe)
        result.truncated = True
        result.warnings = warnings
        _append_final_warning(
            result, Warning(code="sensitive_reference_omitted", message="A private submission reference was omitted")
        )
    return result


def _append_final_warning(result: ImageSearchResult, warning: Warning) -> None:
    """Bound cleanup/privacy notices without losing required evidence semantics."""
    if len(result.warnings) == 20:
        protected = {"insufficient_identification_evidence", "sensitive_reference_omitted"}
        index = next(
            i
            for i in range(len(result.warnings) - 1, -1, -1)
            if result.warnings[i].code not in protected
            or sum(existing.code == result.warnings[i].code for existing in result.warnings) > 1
        )
        result.warnings.pop(index)
        result.truncated = True
    result.warnings.append(warning)
