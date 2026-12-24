"""Recognize an original legacy workspace row even across a pre-enrollment product restore."""

import hashlib
import hmac
import json
from uuid import UUID, uuid5


def origin_namespace(key: bytes, owner: str, dataset: str) -> UUID:
    """Keep native IDs private and prevent clients from selecting another legacy row's identity."""
    scope = json.dumps(["quick-note-first-link-v1", owner, dataset], separators=(",", ":")).encode()
    return UUID(bytes=hmac.digest(key, scope, hashlib.sha256)[:16])


def portable_origin(namespace: UUID, workspace: str, row) -> str:
    """Allocate only at the originating owner. Created-at disambiguates reused native keys."""
    identity = json.dumps([workspace, row["id"], str(row["created_at"])], separators=(",", ":"))
    return str(uuid5(namespace, identity))


def retire_restored_origin(product, conn, owner, dataset, note, key):
    """Erase the exact pre-promotion original even if its product-side link was rolled back."""
    from ..backends.base import BackendType

    try:
        if UUID(note).version != 5:
            return
    except ValueError:
        return
    namespace = origin_namespace(key, owner, dataset)
    shared_backend = int(product.backend_type == BackendType.POSTGRESQL)
    last = 0
    while True:
        rows = conn.execute(
            """SELECT n.id,n.workspace_id,n.created_at FROM workspace_notes n JOIN workspaces w ON w.id=n.workspace_id
                WHERE n.id>? AND (NOT n.deleted OR n.title<>'' OR n.content<>'' OR n.keywords_json<>'[]') AND (?=0 OR w.client_id=?)
                ORDER BY n.id LIMIT 250""",
            (last, shared_backend, owner),
        ).fetchall()
        for row in rows:
            if portable_origin(namespace, row["workspace_id"], row) == note:
                conn.execute(
                    """UPDATE workspace_notes SET deleted=TRUE,title='',content='',keywords_json='[]',version=version+1
                       WHERE workspace_id=? AND id=?""",
                    (row["workspace_id"], row["id"]),
                )
                return
        if len(rows) < 250:
            return
        last = rows[-1]["id"]
