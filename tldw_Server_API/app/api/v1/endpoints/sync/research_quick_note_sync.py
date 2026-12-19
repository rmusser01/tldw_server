"""Authenticated Research Quick Note placement exchange through the native workspace owner."""

from contextlib import contextmanager
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Query

from tldw_Server_API.app.api.v1.API_Deps import DB_Deps
from tldw_Server_API.app.api.v1.API_Deps.auth_deps import get_request_user, require_expected_user_if_present
from tldw_Server_API.app.api.v1.API_Deps.ChaCha_Notes_DB_Deps import get_chacha_db_for_user
from tldw_Server_API.app.core.Collections import reading_bookmark_exchange as bindings
from tldw_Server_API.app.core.DB_Management import research_quick_note_exchange as store
from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB, ConflictError, NotFoundError
from tldw_Server_API.app.core.DB_Management.managed_media_originals import MediaOwnerMismatch
from tldw_Server_API.app.core.DB_Management.notes_deletion_home import require_existing_product_owner
from tldw_Server_API.app.core.DB_Management.notes_deletion_ledger import LedgerUnavailable
from tldw_Server_API.app.core.DB_Management.notes_purge_cleanup import replica_hold
from tldw_Server_API.app.core.Sync.v2.errors import SyncStoreError
from tldw_Server_API.app.core.Sync.v2.notes_purge_receipts import capability as purge_capability

from .personal_collections import _Ancestry
from .reading_bookmark_sync import _ContentScan, _Enable, _Write

Database = Annotated[CharactersRAGDB, Depends(get_chacha_db_for_user)]
ScopeId = Annotated[str, Query(min_length=1, max_length=255)]


def install(sync_router: APIRouter, get_service, user_id) -> None:
    """Register owner-bound workspace operations under the main sync router."""
    router = APIRouter(
        prefix="/research-workspace-quick-notes", dependencies=[Depends(require_expected_user_if_present)]
    )

    @contextmanager
    def checked(service, db, user, dataset, device):
        try:
            bindings.check_owner_binding(service, db.owner_user_id, user_id(user), dataset, device)
            home, product = service._first_link_notes_binding(
                user_id=user_id(user), dataset_id=dataset, device_id=device
            )
            if not purge_capability(service, home) or replica_hold(
                service.store.db, dataset, service._require_registered_device(user_id(user), device)
            ):
                raise bindings.BookmarkSelectionError
            require_existing_product_owner(db)
            if product is not db:
                require_existing_product_owner(product)
            yield home, product
        except MediaOwnerMismatch as exc:
            raise HTTPException(403, str(exc)) from exc
        except bindings.BookmarkEpochError:
            raise HTTPException(412, "The workspace database has changed.") from None
        except bindings.BookmarkSelectionError:
            raise HTTPException(403, "Workspace exchange is unavailable for this binding.") from None
        except (bindings.BookmarkConflict, ConflictError, NotFoundError):
            raise HTTPException(409, "The workspace changed. Review its current revision.") from None
        except LedgerUnavailable:
            raise HTTPException(503, "Notes recovery is required.") from None
        except SyncStoreError:
            raise HTTPException(403, "Notes exchange is unavailable for this binding.") from None
        except ValueError:
            raise HTTPException(422, "Invalid workspace exchange request.") from None

    @router.get("/readiness")
    def research_quick_note_readiness(
        dataset_id: ScopeId,
        device_id: ScopeId,
        db: Database,
        user=Depends(get_request_user),
        service=Depends(get_service),
    ):
        with checked(service, db, user, dataset_id, device_id) as (_, product):
            return store.selection(product, dataset_id, device_id)

    @router.post("/enable")
    def enable_research_quick_notes(
        request: _Enable, db: Database, user=Depends(get_request_user), service=Depends(get_service)
    ):
        with checked(service, db, user, request.dataset_id, request.device_id) as (_, product):
            return store.selection(product, request.dataset_id, request.device_id, enable_epoch=request.owner_epoch)

    @router.post("/scan")
    def scan_research_quick_notes(
        request: _ContentScan, db: Database, user=Depends(get_request_user), service=Depends(get_service)
    ):
        with checked(service, db, user, request.dataset_id, request.device_id) as (home, product):
            return store.scan(
                service, product, home, request.device_id, request.owner_epoch, request.after, request.limit,
                media_for_owner=DB_Deps.managed_media_db_for_owner,
            )

    @router.post("/ancestry")
    def check_research_quick_note_ancestry(
        request: _Ancestry, db: Database, user=Depends(get_request_user), service=Depends(get_service)
    ):
        with checked(service, db, user, request.dataset_id, request.device_id) as (home, product):
            return store.ancestry(
                service,
                product,
                home,
                request.device_id,
                request.owner_epoch,
                request.id,
                request.head,
                request.ancestor,
                media_for_owner=DB_Deps.managed_media_db_for_owner,
            )

    @router.put("/items/{workspace_id}")
    def write_research_quick_note(
        workspace_id: str, request: _Write, db: Database, user=Depends(get_request_user), service=Depends(get_service)
    ):
        with checked(service, db, user, request.dataset_id, request.device_id) as (home, product):
            return store.put(
                service,
                product,
                home,
                request.device_id,
                request.owner_epoch,
                workspace_id,
                request.mutation_id,
                request.expected_head,
                request.record,
                media_for_owner=DB_Deps.managed_media_db_for_owner,
            )

    sync_router.include_router(router)
