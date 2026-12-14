"""Authenticated transfers for one selected, conditional Reading List copy."""

import hashlib
from contextlib import contextmanager
from tempfile import TemporaryFile
from typing import Annotated

from fastapi import Depends, HTTPException, Query, Request
from fastapi.responses import StreamingResponse
from starlette.background import BackgroundTask
from starlette.concurrency import run_in_threadpool

from tldw_Server_API.app.api.v1.API_Deps.auth_deps import get_request_user
from tldw_Server_API.app.api.v1.API_Deps.Collections_DB_Deps import get_collections_db_for_user
from tldw_Server_API.app.api.v1.endpoints.reading_bookmark_sync import _checked
from tldw_Server_API.app.core.Collections import reading_copy_custody as custody
from tldw_Server_API.app.core.Sync.v2.blob_store import STREAM_CHUNK_SIZE

_ScopeId = Annotated[str, Query(min_length=1, max_length=255)]
_Head = Annotated[str, Query(min_length=1, max_length=256)]


@contextmanager
def _selected_copy(service, db, user, dataset, device, epoch, uid, head):
    from tldw_Server_API.app.core.Collections.reading_content_exchange import copy_descriptor

    with _checked(service, db, user, dataset, device):
        try:
            with db.transaction() as conn:
                record, item_id = copy_descriptor(db, conn, dataset, device, epoch, uid, head)
                yield conn, record, item_id
        except custody.CopyQuotaExceeded:
            raise HTTPException(413, "The kept copy exceeds this home's quota.") from None
        except custody.CopyUnavailable:
            raise HTTPException(409, "The verified copy is unavailable at this revision.") from None


def install(router, get_service, user_id):
    @router.get("/reading/content/items/{uid}/bytes")
    def download_copy(
        uid: str,
        dataset_id: _ScopeId,
        device_id: _ScopeId,
        owner_epoch: _ScopeId,
        head: _Head,
        user=Depends(get_request_user),
        service=Depends(get_service),
        db=Depends(get_collections_db_for_user),
    ):
        with _selected_copy(service, db, user_id(user), dataset_id, device_id, owner_epoch, uid, head) as selected:
            conn, record, item_id = selected
            source = custody.open_copy(db, conn, item_id, record)
        return StreamingResponse(
            iter(lambda: source.read(STREAM_CHUNK_SIZE), b""),
            media_type="application/octet-stream",
            headers={
                "Content-Length": str(record["size"]),
                "Cache-Control": "no-store",
                "X-Content-Type-Options": "nosniff",
            },
            background=BackgroundTask(source.close),
        )

    @router.put("/reading/content/items/{uid}/bytes")
    async def upload_copy(
        uid: str,
        request: Request,
        dataset_id: _ScopeId,
        device_id: _ScopeId,
        owner_epoch: _ScopeId,
        head: _Head,
        user=Depends(get_request_user),
        service=Depends(get_service),
        db=Depends(get_collections_db_for_user),
    ):
        actor = user_id(user)

        def authorize_or_install(source=None):
            with _selected_copy(service, db, actor, dataset_id, device_id, owner_epoch, uid, head) as selected:
                conn, record, item_id = selected
                if record["size"] > (service.settings.max_blob_bytes or service.settings.max_attachment_bytes):
                    raise custody.CopyQuotaExceeded
                remaining = service.settings.user_blob_quota_bytes
                if remaining is not None:
                    usage = service.store.summarize_blob_quota(actor)
                    remaining -= usage.used_blob_bytes + usage.reserved_blob_bytes
                custody.check_quota(db, conn, item_id, record, user_limit=remaining)
                if source is not None:
                    custody.install_verified_copy(db, conn, item_id, record, source)
                return record

        record = await run_in_threadpool(authorize_or_install)
        if request.headers.get("content-length") not in (None, str(record["size"])):
            raise HTTPException(422, "The kept copy has a different length.")
        # Unnamed staging automatically releases partial bytes on disconnect or process exit.
        with TemporaryFile(mode="w+b") as staged:
            count = 0
            digest = hashlib.sha256()
            async for chunk in request.stream():
                count += len(chunk)
                if count > record["size"]:
                    raise HTTPException(422, "The kept copy exceeds its declared length.")
                digest.update(chunk)
                await run_in_threadpool(staged.write, chunk)
            if count != record["size"] or "sha256:" + digest.hexdigest() != record["digest"]:
                raise HTTPException(422, "The kept copy failed verification.")
            await run_in_threadpool(authorize_or_install, staged)
        return {
            "dataset_id": dataset_id,
            "device_id": device_id,
            "owner_epoch": owner_epoch,
            "id": uid,
            "head": head,
            "size": count,
            "digest": record["digest"],
            "stored": True,
        }
