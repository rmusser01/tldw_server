"""Read-only AuthNZ permissions for one native Workspace tool discovery pass."""

from __future__ import annotations

import re
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from typing import TYPE_CHECKING

from tldw_Server_API.app.core.Utils.iso_datetime import parse_iso_utc

from .authnz_rbac import _map_to_permission, _read_permission_decision
from .rbac import Action, Resource

if TYPE_CHECKING:
    from tldw_Server_API.app.core.AuthNZ.repos.mcp_hub_repo import McpHubRepo

_UNAVAILABLE = "Workspace preview permissions unavailable"


@asynccontextmanager
async def read_workspace_preview_permissions(
    hub_repo: McpHubRepo, *, owner_id: str,
) -> AsyncIterator[Callable[[str | None, Resource, Action, str | None], Awaitable[bool]]]:
    """Yield an owner-bound permission check backed by one committed AuthNZ snapshot."""
    if (
        type(owner_id) is not str
        or re.fullmatch(r"[1-9][0-9]{0,9}", owner_id) is None
        or (user_id := int(owner_id)) > 2**31 - 1
    ):
        raise RuntimeError(_UNAVAILABLE)

    from ..modules.registry import WORKSPACE_PREVIEW_TOOLS

    module_ids = {module for module, _ in WORKSPACE_PREVIEW_TOOLS}
    tool_names = {name for _, name in WORKSPACE_PREVIEW_TOOLS}
    caller_error: BaseException | None = None
    try:
        async with hub_repo.workspace_hub_read_snapshot() as snapshot:
            if snapshot is None or await snapshot.db_pool.fetchone(
                "SELECT 1 FROM users WHERE id = ? AND is_active = TRUE", (user_id,),
            ) is None:
                raise RuntimeError(_UNAVAILABLE)

            async def check(
                actor_id: str | None, resource: Resource, action: Action, resource_id: str | None,
            ) -> bool:
                if snapshot is None:
                    raise RuntimeError(_UNAVAILABLE)
                if type(actor_id) is not str or actor_id != owner_id or type(resource_id) is not str:
                    return False
                tool_execute = resource is Resource.TOOL and action is Action.EXECUTE
                if tool_execute:
                    if resource_id not in tool_names:
                        return False
                elif resource is not Resource.MODULE or action is not Action.READ or resource_id not in module_ids:
                    return False

                try:
                    permission = _map_to_permission(resource, action, resource_id)
                    if permission is None:
                        raise RuntimeError(_UNAVAILABLE)
                    decision = await _read_permission_decision(
                        snapshot.db_pool.fetchone, user_id, permission,
                        tool_execute=tool_execute, read_override_expiry=True,
                    )
                    if isinstance(decision, bool):
                        return decision
                    granted = decision["granted"]
                    if type(granted) is not bool and not (type(granted) is int and granted in (0, 1)):
                        raise RuntimeError(_UNAVAILABLE)
                    raw_expiry = decision["expires_at"]
                    if raw_expiry is not None:
                        expiry = parse_iso_utc(raw_expiry)
                        if expiry is None:
                            raise RuntimeError(_UNAVAILABLE)
                        # An expired override must not expose a more permissive fallback.
                        if expiry <= datetime.now(timezone.utc):
                            return False
                    return bool(granted)
                except Exception:  # noqa: BLE001 - backend details must not escape preview
                    raise RuntimeError(_UNAVAILABLE) from None

            try:
                yield check
            except BaseException as exc:  # noqa: BLE001 - preserve caller errors and cancellation
                caller_error = exc
                raise
            finally:
                snapshot = None
    except Exception as exc:  # noqa: BLE001 - open/close/timeout errors are unavailable
        if exc is caller_error:
            raise
        raise RuntimeError(_UNAVAILABLE) from None
