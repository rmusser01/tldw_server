"""Authenticated dependency assembly for the Personal Context API."""

from __future__ import annotations

from collections.abc import Callable
from datetime import datetime
from typing import Any

from fastapi import Depends
from loguru import logger

from tldw_Server_API.app.api.v1.API_Deps.ChaCha_Notes_DB_Deps import (
    get_chacha_db_for_user,
)
from tldw_Server_API.app.api.v1.API_Deps.personalization_deps import (
    get_personalization_db_for_user,
)
from tldw_Server_API.app.core.AuthNZ.User_DB_Handling import User, get_request_user
from tldw_Server_API.app.core.DB_Management.Personal_Context_Repository import (
    DirectPurgeCleanupIntent,
)
from tldw_Server_API.app.core.DB_Management.Personalization_DB import PersonalizationDB
from tldw_Server_API.app.core.Personalization.companion_user_ids import (
    resolve_existing_companion_storage_user_id,
)
from tldw_Server_API.app.core.Personalization.personal_context_repository import (
    PersonalContextRepository,
)
from tldw_Server_API.app.core.Personalization.personal_context_service import (
    PersonalContextService,
)


def get_workspace_access_checker(
    database: Any = Depends(get_chacha_db_for_user),
) -> Callable[[str], bool]:
    """Return an ownership check bound to the authenticated user's workspace DB."""

    def owns_workspace(workspace_id: str) -> bool:
        try:
            return database.workspace_store.get_workspace(workspace_id) is not None
        except (KeyError, ValueError):
            return False

    return owns_workspace


def personal_context_service_for_user(
    user_id: str | int,
    *,
    database: PersonalizationDB | None = None,
    workspace_access: Callable[[str], bool] | None = None,
    clock: Callable[[], datetime] | None = None,
    id_factory: Callable[[str], str] | None = None,
) -> PersonalContextService:
    """Build a service over exactly one already-authenticated user's storage."""

    storage_user_id = resolve_existing_companion_storage_user_id(user_id)
    owning_database = database or PersonalizationDB.for_user(storage_user_id)
    service = PersonalContextService(
        PersonalContextRepository(owning_database),
        workspace_access=workspace_access,
        clock=clock,
        id_factory=id_factory,
    )

    def purge_cleanup_after_commit(intent: DirectPurgeCleanupIntent) -> None:
        """Supply authenticated Sync storage to the core cleanup workflow."""

        from tldw_Server_API.app.core.Sync.v2.factory import sync_v2_service_for_user

        sync = sync_v2_service_for_user(str(user_id))
        service.cleanup_sync_history(intent, user_id=str(user_id), sync=sync)

    def relay_after_commit(profile_id: str) -> None:
        """Invoke the user-bound relay after the canonical transaction commits."""

        from tldw_Server_API.app.core.Sync.v2.factory import sync_v2_service_for_user

        sync = sync_v2_service_for_user(str(user_id))
        relay = sync.personal_context_relay
        if relay is None:
            return
        dataset = sync.store.personal_context_dataset_for_profile(
            user_id=str(user_id),
            profile_id=profile_id,
        )
        if dataset is None:
            return
        relay.relay_profile(
            user_id=str(user_id),
            profile_id=profile_id,
            dataset_id=dataset.dataset_id,
            after_server_cursor=None,
        )

    def resume_signed_purge() -> bool:
        """Let the owner's typed confirmation finish a signed purge no device still blocks."""

        from tldw_Server_API.app.core.exceptions import ProfileUnsupportedOperationError
        from tldw_Server_API.app.core.Sync.v2.factory import sync_v2_service_for_user
        from tldw_Server_API.app.core.Sync.v2.store import SyncStoreError

        try:
            return sync_v2_service_for_user(str(user_id)).resume_signed_personal_context_purge(
                user_id=str(user_id)
            )
        except SyncStoreError as exc:
            # Tell a busy store (retry) apart from a device that still owes its ACK.
            if str(exc) == "personal_context_purge_retention_pending":
                raise ProfileUnsupportedOperationError(str(exc)) from exc
            logger.bind(reason=str(exc)).warning("Signed Personal Context purge could not resume")
            raise ProfileUnsupportedOperationError("profile_purge_pending") from exc

    service.set_after_commit_purge_cleanup(purge_cleanup_after_commit)
    service.set_signed_purge_resume(resume_signed_purge)
    service.set_after_commit_relay(relay_after_commit)
    return service


def get_personal_context_service(
    user: User = Depends(get_request_user),
    database: PersonalizationDB = Depends(get_personalization_db_for_user),
    workspace_access: Callable[[str], bool] = Depends(get_workspace_access_checker),
) -> PersonalContextService:
    """Authenticate first, then bind Personal Context to that exact user."""

    return personal_context_service_for_user(
        user.id,
        database=database,
        workspace_access=workspace_access,
    )
