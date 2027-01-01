"""Owner-scoped native and process-local storage for the chunking-template API."""

from __future__ import annotations

import builtins
from contextlib import nullcontext
from datetime import datetime, timezone
from itertools import count
from threading import RLock
from typing import Any
from uuid import uuid4

from tldw_Server_API.app.core.DB_Management.media_db.errors import TemplateNameConflict
from tldw_Server_API.app.core.DB_Management.media_db.native_class import MediaDatabase
from tldw_Server_API.app.core.DB_Management.media_db.runtime import chunk_template_ops
from tldw_Server_API.app.core.DB_Management.media_db.runtime.session import MediaDbSession

GET = "get_chunking_template"
LIST = "list_chunking_templates"
CREATE = "create_chunking_template"
UPDATE = "update_chunking_template"
DELETE = "delete_chunking_template"
METHODS = (GET, LIST, CREATE, UPDATE, DELETE)
# Fallback buckets are shared across requests in this process.
_fallback_lock = RLock()
_fallback_ids = count(1)


class BuiltinTemplate(ValueError):
    """A public, immutable template was targeted by a mutation."""


class ChunkingTemplateStore:
    """Resolve native methods and optional owner-local records for one request."""

    def __init__(self, db: Any, owner: str, fallback: dict[str, dict[str, dict]] | None):
        self.db = db
        self.owner = owner
        self.missing = {method for method in METHODS if not callable(getattr(db, method, None))}
        self.fallback = fallback if self.missing else None
        self.native_db = db.database if isinstance(db, MediaDbSession) else db
        self.lock = _fallback_lock if self.fallback is not None else nullcontext()
        self.used_fallback = False

    def _local(self, name: str) -> dict | None:
        """Look up one key per legacy bucket. Only public built-ins cross owner boundaries."""
        if self.fallback is None:
            return None
        owned = self.fallback.get(self.owner, {}).get(name)
        if owned is not None and str(owned.get("user_id")) == self.owner:
            return owned
        for bucket in self.fallback.values():
            row = bucket.get(name)
            if row and row.get("is_builtin") and not row.get("deleted"):
                return row
        return None

    def get(self, name: str) -> dict | None:
        with self.lock:
            local = self._local(name)
        if local is not None:
            self.used_fallback = True
            return None if local.get("deleted") else local
        if GET not in self.missing:
            template: dict | None = self.db.get_chunking_template(name=name, owner_user_id=self.owner)
            return template
        if LIST not in self.missing:
            # Older adapters expose a scoped list as their only read operation.
            rows = self.db.list_chunking_templates(
                include_builtin=True,
                include_custom=True,
                tags=None,
                user_id=self.owner,
                include_deleted=False,
            )
            return next(
                (
                    row
                    for row in rows
                    if row["name"] == name
                    and not row.get("deleted")
                    and (row.get("is_builtin") or str(row.get("user_id") or "") == self.owner)
                ),
                None,
            )
        self.used_fallback = True
        return None

    def list(self, include_builtin: bool, include_custom: bool, tags: list[str] | None) -> list[dict]:
        rows = []
        self.used_fallback = LIST in self.missing
        if LIST not in self.missing:
            rows = self.db.list_chunking_templates(
                include_builtin=include_builtin,
                include_custom=include_custom,
                tags=tags,
                user_id=self.owner,
                include_deleted=False,
            )
        if self.fallback is None:
            return rows
        by_name = {row["name"]: row for row in rows}
        with self.lock:
            for bucket in self.fallback.values():
                for name, row in bucket.items():
                    if not row.get("is_builtin") and str(row.get("user_id") or "") != self.owner:
                        continue
                    self.used_fallback = True
                    by_name.pop(name, None)
                    if row.get("deleted") or not (include_builtin if row.get("is_builtin") else include_custom):
                        continue
                    if not tags or any(tag in (row.get("tags") or []) for tag in tags):
                        by_name[name] = row
        return sorted(by_name.values(), key=lambda row: (not row.get("is_builtin"), row["name"]))

    def create(self, name: str, template_json: str, description: str | None, tags: builtins.list[str] | None) -> dict:
        fields: dict[str, object] = {
            "name": name,
            "template_json": template_json,
            "description": description,
            "tags": tags or [],
            "user_id": self.owner,
            "is_builtin": False,
        }
        # With no listing method, keep new records discoverable to match/list
        # when fallback is enabled. A disabled fallback can still serve native writes.
        if not self.missing.intersection((CREATE, GET)) and (LIST not in self.missing or self.fallback is None):
            with self.lock:
                local = self._local(name)
            if local and not local.get("deleted"):
                raise TemplateNameConflict(name)
            if not local:
                try:
                    self.db.create_chunking_template(**fields)
                except ValueError as exc:
                    if not isinstance(exc, TemplateNameConflict) and "already exists" in str(exc):
                        raise TemplateNameConflict(name) from exc
                    raise
                created: dict = self.db.get_chunking_template(name=name, owner_user_id=self.owner)
                return created
        if self.fallback is None:
            raise RuntimeError("Template creation requires a readable catalog")
        with self.lock:
            if self.get(name) is not None:
                raise TemplateNameConflict(name)
            self.used_fallback = True
            bucket = self.fallback.setdefault(self.owner, {})
            now = datetime.now(timezone.utc).isoformat()
            row = dict(fields, id=next(_fallback_ids), uuid=str(uuid4()), created_at=now, updated_at=now, version=1)
            bucket[name] = row
            return row

    def _mutable(self, name: str) -> dict | None:
        if name.lower().startswith("builtin_"):
            raise BuiltinTemplate(name)
        row = self.get(name)
        if row is not None and row.get("is_builtin"):
            raise BuiltinTemplate(name)
        return row

    def update(self, name: str, fields: dict[str, Any]) -> dict | None:
        """Return the persisted revision, or None when the owned custom row is gone."""
        with self.lock:
            row = self._mutable(name)
            if row is None:
                return None
            if not fields:
                raise RuntimeError("No template fields to update")
            if self.used_fallback or UPDATE in self.missing:
                if self.fallback is None:
                    raise RuntimeError("Template updates require a writable catalog")
                self.used_fallback = True
                changed = {
                    **row,
                    **fields,
                    "version": row["version"] + 1,
                    "updated_at": datetime.now(timezone.utc).isoformat(),
                }
                self.fallback.setdefault(self.owner, {})[name] = changed
                return changed
        if isinstance(self.native_db, MediaDatabase):
            result = chunk_template_ops.update_resolved_chunking_template(
                self.native_db,
                row,
                owner_user_id=self.owner,
                return_row=True,
                **fields,
            )
        else:
            result = self.db.update_chunking_template(name=name, owner_user_id=self.owner, **fields)
        if isinstance(result, dict):
            return result
        if not result:
            return None
        return self.get(name)

    def delete(self, name: str, hard: bool) -> bool:
        """Delete the resolved custom row while keeping partial native reads consistent."""
        with self.lock:
            row = self._mutable(name)
            if row is None:
                return False
            if self.used_fallback or DELETE in self.missing:
                if self.fallback is None:
                    raise RuntimeError("Template deletion requires a writable catalog")
                self.used_fallback = True
                bucket = self.fallback.setdefault(self.owner, {})
                if GET in self.missing and LIST in self.missing:
                    bucket.pop(name, None)
                else:
                    # A partial adapter's native read may still return this name.
                    bucket[name] = {"user_id": self.owner, "deleted": True}
                return True
        if isinstance(self.native_db, MediaDatabase):
            return chunk_template_ops.delete_resolved_chunking_template(
                self.native_db,
                row,
                hard_delete=hard,
                owner_user_id=self.owner,
            )
        return bool(self.db.delete_chunking_template(name=name, hard_delete=hard, owner_user_id=self.owner))
