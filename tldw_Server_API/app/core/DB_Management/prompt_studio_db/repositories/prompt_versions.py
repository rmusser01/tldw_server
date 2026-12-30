"""Prompt Studio prompt versions: each edit or revert inserts a new prompt row."""

from __future__ import annotations

import uuid
from dataclasses import dataclass
from typing import Any

from tldw_Server_API.app.core.DB_Management.backends.base import BackendType
from tldw_Server_API.app.core.DB_Management.prompt_studio_db.prompt_fields import (
    _prepare_prompt_record_fields as prepare_prompt_record_fields,
)
from tldw_Server_API.app.core.DB_Management.prompt_studio_db.repositories._common import (
    DB_ERRORS,
    is_unique_violation,
    json_or_none,
)
from tldw_Server_API.app.core.DB_Management.prompt_studio_db.repositories.lineage import (
    history_families,
    inherited_family,
)
from tldw_Server_API.app.core.DB_Management.prompt_studio_db.repositories.signatures import SignaturesRepository
from tldw_Server_API.app.core.DB_Management.Prompts_DB import ConflictError, DatabaseError, InputError
from tldw_Server_API.app.core.DB_Management.retry_policy import run_with_contention_retry

_INSERT_VERSION_SQL = """
    INSERT INTO prompt_studio_prompts (
        uuid, project_id, signature_id, version_number, name,
        system_prompt, user_prompt, prompt_format, prompt_schema_version,
        prompt_definition, few_shot_examples, modules_config,
        parent_version_id, change_description, client_id, family_uuid
    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    RETURNING *
"""

_SELECT_LIVE_PROMPT_SQL = "SELECT * FROM prompt_studio_prompts WHERE id = ? AND deleted = FALSE LIMIT 1"


class _VersionConflict(ConflictError):
    """The requested source or target cannot be used for this version change."""


@dataclass(frozen=True)
class _History:
    """One project and its verified family IDs. Only placeholder count varies in SQL."""

    project_id: int
    families: tuple[str, ...]
    family: str = ""

    @property
    def where(self) -> str:
        slots = ", ".join("?" for _ in self.families)
        return f"project_id = ? AND lineage_error IS NULL AND family_uuid IN ({slots})"

    @property
    def params(self) -> tuple[Any, ...]:
        return (self.project_id, *self.families)


class PromptVersionsRepository:
    def __init__(self, session: Any):
        self.session = session

    def inherited_training(self, source: dict[str, Any]) -> list[dict[str, Any]]:
        """Read only known example identities on the selected project's live parent chain."""
        # A hard delete detaches direct children but preserves their original family UUID.
        family = source.get("family_uuid")
        if not family:
            raise InputError("Incomplete training provenance")

        def check_root(identity: str | None) -> None:
            """Compare compact legacy SQLite IDs and canonical family IDs as UUID values."""
            try:
                matches = uuid.UUID(str(identity)) == uuid.UUID(str(family))
            except ValueError as exc:
                raise InputError("Incomplete training provenance") from exc
            if not matches:
                raise InputError("Incomplete training provenance")

        if source.get("parent_version_id") is None:
            check_root(source.get("uuid"))
            return []
        db = self.session
        from tldw_Server_API.app.core.DB_Management.prompt_studio_db.evaluation_evidence import has_training_provenance

        fields = {"source_case_id", "source_task_digest", "source_task_digests"}
        # Follow parent links across renames. UNION deduplicates a corrupt cycle before we validate it.
        query = """
            WITH RECURSIVE ancestors(id, parent_version_id) AS (
                SELECT id, parent_version_id FROM prompt_studio_prompts
                WHERE id = ? AND project_id = ? AND family_uuid = ? AND deleted = FALSE
                UNION
                SELECT p.id, p.parent_version_id FROM prompt_studio_prompts p
                JOIN ancestors a ON p.id = a.parent_version_id
                WHERE p.project_id = ? AND p.family_uuid = ? AND p.deleted = FALSE
            )
            SELECT p.id, p.parent_version_id, p.few_shot_examples, p.uuid
            FROM prompt_studio_prompts p JOIN ancestors a ON p.id = a.id ORDER BY p.id
        """
        if db.backend_type == BackendType.POSTGRESQL:
            query += " FOR SHARE OF p"
        scope = (source["project_id"], source.get("family_uuid"))
        cursor = db._execute(query, (source["parent_version_id"], *scope, *scope))
        rows = {}
        for row in cursor.fetchall():
            item = db._row_to_dict(cursor, row)
            rows[item["id"]] = item
        current = source.get("parent_version_id")
        evidence = []
        while current is not None:
            ancestor = rows.pop(current, None)
            if not ancestor or current == source["id"]:
                raise InputError("Incomplete training provenance")
            for item in ancestor.get("few_shot_examples") or []:
                if isinstance(item, dict) and has_training_provenance(item):
                    evidence.append({key: item[key] for key in fields if key in item})
            current = ancestor["parent_version_id"]
            if current is None:
                check_root(ancestor["uuid"])
        return evidence

    def source_snapshot(self, prompt_id: int) -> dict[str, Any]:
        """Read one immutable version without retaining a pooled connection."""
        db = self.session
        if db.backend_type == BackendType.SQLITE:
            conn = db.get_connection()
            if conn.in_transaction:
                raise InputError("Stored prompt improvement must start outside a database transaction.")
            return self._load_live_prompt(conn, prompt_id)
        with db.transaction() as conn:
            return self._load_live_prompt(conn, prompt_id)

    def _load_live_prompt(
        self,
        conn: Any,
        prompt_id: int,
        *,
        expected_version: int | None = None,
    ) -> dict[str, Any]:
        db = self.session
        cursor = db._cursor_exec(conn, _SELECT_LIVE_PROMPT_SQL, (prompt_id,))
        row = cursor.fetchone()
        current: dict[str, Any] | None = db._row_to_dict(cursor, row) if row else None
        if expected_version is not None and (not current or current["version_number"] != expected_version):
            raise _VersionConflict("The source prompt changed. Reopen the latest version and reapply your changes.")
        if not current:
            raise InputError(f"Prompt {prompt_id} not found or already deleted")
        return current

    def _lock_history(self, conn: Any, current: dict[str, Any]) -> _History:
        """Serialize allocation before reading the latest number, even across renames."""
        db = self.session
        project_id = current["project_id"]
        if db.backend_type == BackendType.POSTGRESQL:
            db._cursor_exec(
                conn, "SELECT id FROM prompt_studio_projects WHERE id = ? FOR NO KEY UPDATE", (project_id,)
            ).fetchone()
        family = inherited_family(db, conn, project_id, current["id"])
        return _History(project_id, history_families(db, conn, project_id, family), family)

    def _next_history_version(self, conn: Any, scope: _History) -> int:
        """Keep deleted versions reserved, as required by the storage uniqueness constraint."""
        row = self.session._cursor_exec(
            conn,
            f"SELECT MAX(version_number) FROM prompt_studio_prompts WHERE {scope.where}",  # nosec B608 # Fixed predicate and bound UUIDs.
            scope.params,
        ).fetchone()
        return int(row[0]) + 1

    def _next_named_branch_version(self, conn: Any, project_id: int, target_name: str) -> int:
        """Allocate a fresh version number for an explicit named side branch."""
        row = self.session._cursor_exec(
            conn,
            "SELECT MAX(version_number) FROM prompt_studio_prompts WHERE project_id = ? AND name = ?",
            (project_id, target_name),
        ).fetchone()
        return int(row[0]) + 1 if row and row[0] is not None else 1

    def _next_branch_version(self, conn: Any, scope: _History, current: dict[str, Any]) -> int:
        """Allocate on current's linear branch without colliding with named side-branch variants."""
        rows = self.session._cursor_exec(
            conn,
            f"SELECT id, parent_version_id, version_number FROM prompt_studio_prompts WHERE {scope.where}",  # nosec B608 # Fixed predicate and bound UUIDs.
            scope.params,
        ).fetchall()
        by_id: dict[int, tuple[int | None, int]] = {}
        children: dict[int, list[int]] = {}
        roots: list[int] = []
        for row in rows:
            pid = int(row[0])
            parent_id = int(row[1]) if row[1] is not None else None
            ver = int(row[2])
            by_id[pid] = (parent_id, ver)
            if parent_id is None:
                roots.append(pid)
            else:
                children.setdefault(parent_id, []).append(pid)
        orphans = [
            pid for pid, (parent_id, ver) in by_id.items() if parent_id is not None and parent_id not in by_id and ver > 1
        ]
        cur_id = int(current["id"])
        branch_root = cur_id
        visited: set[int] = set()
        on_root_branch = False
        while branch_root not in visited:
            visited.add(branch_root)
            entry = by_id.get(branch_root)
            if entry is None:
                on_root_branch = True
                break
            parent_id, ver = entry
            if parent_id is None:
                on_root_branch = True
                break
            if ver <= 1:
                break
            if parent_id not in by_id:
                on_root_branch = True
                break
            branch_root = parent_id
        stack = [*roots, *orphans] if on_root_branch else [branch_root]
        if branch_root not in stack:
            stack.append(branch_root)
        seen: set[int] = set()
        max_ver = int(current["version_number"])
        while stack:
            node = stack.pop()
            if node in seen:
                continue
            seen.add(node)
            entry = by_id.get(node)
            if entry is not None:
                max_ver = max(max_ver, entry[1])
            for child_id in children.get(node, ()):
                child_entry = by_id.get(child_id)
                if child_entry is not None and child_entry[1] > 1:
                    stack.append(child_id)
        return max_ver + 1

    def _insert(
        self,
        conn: Any,
        *,
        source: dict[str, Any],
        version: int,
        fields: dict[str, Any],
        few_shot_examples: Any,
        modules_config: Any,
        parent: dict[str, Any],
        family_uuid: str,
        change_description: str,
        client_id: str,
        name: str | None = None,
    ) -> dict[str, Any]:
        db = self.session
        cursor = db._cursor_exec(
            conn,
            _INSERT_VERSION_SQL,
            (
                str(uuid.uuid4()),
                source.get("project_id"),
                source.get("signature_id"),
                version,
                name if name is not None else source.get("name"),
                fields["system_prompt"],
                fields["user_prompt"],
                fields["prompt_format"],
                fields["prompt_schema_version"],
                json_or_none(fields["prompt_definition"]),
                json_or_none(few_shot_examples),
                json_or_none(modules_config),
                parent["id"],
                change_description,
                client_id,
                family_uuid,
            ),
        )
        return db._row_to_dict(cursor, cursor.fetchone()) or {}

    def _run(self, fn: Any, failure: str) -> dict[str, Any]:
        try:
            return run_with_contention_retry(fn)
        except _VersionConflict:
            raise
        except (*DB_ERRORS, ConflictError) as exc:
            if is_unique_violation(exc):
                raise ConflictError(
                    "Prompt version already exists. Reopen the latest version and reapply your changes."
                ) from exc
            raise DatabaseError(f"{failure}: {exc}") from exc  # noqa: TRY003

    def create(
        self,
        prompt_id: int,
        *,
        change_description: str,
        expected_version: int | None = None,
        name: str | None = None,
        system_prompt: str | None = None,
        user_prompt: str | None = None,
        prompt_format: str | None = None,
        prompt_schema_version: int | None = None,
        prompt_definition: Any | None = None,
        few_shot_examples: Any | None = None,
        modules_config: Any | None = None,
        client_id: str | None = None,
        allow_historical_parent: bool = False,
        frozen_signature: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        if not change_description:
            raise InputError("change_description is required")  # noqa: TRY003
        db = self.session

        def _create() -> dict[str, Any]:
            with db._write_lock, db.transaction() as conn:
                current = self._load_live_prompt(conn, prompt_id, expected_version=expected_version)
                scope = self._lock_history(conn, current)
                # Experimental / historical named side branches keep the parent's family_uuid
                # for lineage without advancing the authored prompt's linear version counter.
                if allow_historical_parent and name is not None and name != current["name"]:
                    version = self._next_named_branch_version(conn, current["project_id"], name)
                else:
                    version = self._next_branch_version(conn, scope, current)
                # The lower-level API permits explicit named branches from older
                # versions. Interactive edits and improvements supply a revision.
                branch = expected_version is None and name is not None and name != current["name"]
                if not allow_historical_parent and not branch and version != current["version_number"] + 1:
                    raise _VersionConflict(
                        "Prompt version already exists. Reopen the latest version and reapply your changes."
                    )
                if frozen_signature is not None:
                    # The measured version must keep rendering the admitted contract
                    # even if the shared source signature changes during the run.
                    if frozen_signature.get("project_id") != current["project_id"] or frozen_signature.get(
                        "id"
                    ) != current.get("signature_id"):
                        raise InputError("The frozen signature does not belong to this prompt.")
                    signature = SignaturesRepository(db).create(
                        current["project_id"],
                        f"{frozen_signature['name'][:190]} (Bootstrap {uuid.uuid4()})",
                        input_schema=frozen_signature["input_schema"],
                        output_schema=frozen_signature["output_schema"],
                        constraints=frozen_signature.get("constraints"),
                        validation_rules=frozen_signature.get("validation_rules"),
                    )
                    current = {**current, "signature_id": signature["id"]}
                fields = prepare_prompt_record_fields(
                    prompt_format=prompt_format,
                    prompt_schema_version=prompt_schema_version,
                    prompt_definition=prompt_definition,
                    system_prompt=system_prompt,
                    user_prompt=user_prompt,
                    current_prompt=current,
                )
                return self._insert(
                    conn,
                    source=current,
                    name=name,
                    version=version,
                    fields=fields,
                    few_shot_examples=(
                        few_shot_examples if few_shot_examples is not None else current.get("few_shot_examples")
                    ),
                    modules_config=modules_config if modules_config is not None else current.get("modules_config"),
                    parent=current,
                    family_uuid=scope.family,
                    change_description=change_description,
                    client_id=client_id or current.get("client_id") or db.client_id,
                )

        prompt = self._run(_create, "Failed to create prompt version")
        db._log_sync_event(
            "prompt_studio_prompt",
            prompt.get("uuid", ""),
            "create",
            {
                "prompt_id": prompt_id,
                "new_version": prompt.get("version_number"),
                "change_description": change_description,
                "version_operation": "create",
            },
        )
        return prompt

    def revert(self, prompt_id: int, target_version: int, *, client_id: str | None = None) -> dict[str, Any]:
        if target_version < 1:
            raise InputError("target_version must be >= 1")  # noqa: TRY003
        db = self.session

        def _revert() -> dict[str, Any]:
            with db._write_lock, db.transaction() as conn:
                current = self._load_live_prompt(conn, prompt_id)
                scope = self._lock_history(conn, current)
                cursor = db._cursor_exec(
                    conn,
                    f"SELECT * FROM prompt_studio_prompts WHERE {scope.where} "  # nosec B608 # Fixed predicate and bound UUIDs.
                    "AND version_number = ? AND deleted = FALSE LIMIT 2",
                    (*scope.params, target_version),
                )
                rows = cursor.fetchall()
                if not rows:
                    raise InputError(f"Version {target_version} not found for prompt {current.get('name')}")
                if len(rows) != 1:
                    raise _VersionConflict("Multiple prompt versions have this number. Select a unique version.")
                target = db._row_to_dict(cursor, rows[0]) or {}
                version = self._next_history_version(conn, scope)
                fields = prepare_prompt_record_fields(
                    prompt_format=target.get("prompt_format"),
                    prompt_schema_version=target.get("prompt_schema_version"),
                    prompt_definition=target.get("prompt_definition"),
                    system_prompt=target.get("system_prompt"),
                    user_prompt=target.get("user_prompt"),
                )
                return self._insert(
                    conn,
                    source=target,
                    version=version,
                    fields=fields,
                    few_shot_examples=target.get("few_shot_examples"),
                    modules_config=target.get("modules_config"),
                    parent=current,
                    family_uuid=scope.family,
                    change_description=f"Reverted to version {target_version}",
                    client_id=client_id or current.get("client_id") or db.client_id,
                )

        prompt = self._run(_revert, "Failed to revert prompt")
        db._log_sync_event(
            "prompt_studio_prompt",
            prompt.get("uuid", ""),
            "create",
            {
                "prompt_id": prompt_id,
                "target_version": target_version,
                "new_version": prompt.get("version_number"),
                "version_operation": "revert",
            },
        )
        return prompt

    def list(
        self,
        project_id: int,
        prompt_name: str | None = None,
        *,
        prompt_id: int | None = None,
        include_deleted: bool = False,
    ) -> list[dict[str, Any]]:
        """Anchor public history to the requested row. Retain unambiguous name lookups for older callers."""
        db = self.session
        try:
            conn = db._active_write_connection or db.get_connection()
            lookup = "SELECT DISTINCT family_uuid, lineage_error FROM prompt_studio_prompts WHERE project_id = ?"
            if prompt_id is not None:
                lookup += " AND id = ?"
            elif prompt_name is not None:
                lookup += " AND name = ?"
            else:
                raise InputError("A prompt ID or name is required.")
            if not include_deleted:
                lookup += " AND deleted = FALSE"
            anchors = db._cursor_exec(
                conn, lookup, (project_id, prompt_id if prompt_id is not None else prompt_name)
            ).fetchall()
            if not anchors:
                return []
            if any(not row[0] or row[1] for row in anchors):
                raise InputError("Prompt has no verified family.")
            scope = _History(project_id, history_families(db, conn, project_id, anchors[0][0]))
            if not {row[0] for row in anchors}.issubset(scope.families):
                raise ConflictError("Prompt name matches multiple families. Use a prompt ID.")
            query = (
                "SELECT id, uuid, version_number, name, change_description, created_at, parent_version_id, "  # nosec B608 # Fixed predicate and bound UUIDs.
                "prompt_format, prompt_schema_version, prompt_definition, system_prompt, user_prompt "
                f"FROM prompt_studio_prompts WHERE {scope.where}"
            )
            if not include_deleted:
                query += " AND deleted = FALSE"
            query += " ORDER BY version_number DESC, id DESC"
            cursor = db._cursor_exec(conn, query, scope.params)
            return [db._row_to_dict(cursor, row) for row in cursor.fetchall() if row]
        except DB_ERRORS as exc:
            raise DatabaseError(f"Failed to list prompt versions in project {project_id}") from exc
