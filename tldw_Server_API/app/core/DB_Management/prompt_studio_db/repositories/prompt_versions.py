"""Prompt Studio prompt versions: each edit or revert inserts a new prompt row."""

from __future__ import annotations

import uuid
from typing import Any, Optional

from tldw_Server_API.app.core.DB_Management.backends.base import BackendType
from tldw_Server_API.app.core.DB_Management.prompt_studio_db.prompt_fields import (
    _prepare_prompt_record_fields as prepare_prompt_record_fields,
)
from tldw_Server_API.app.core.DB_Management.prompt_studio_db.repositories._common import (
    DB_ERRORS,
    is_unique_violation,
    json_or_none,
)
from tldw_Server_API.app.core.DB_Management.prompt_studio_db.repositories.lineage import inherited_family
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


class _SourceVersionChanged(ConflictError):
    """The immutable source being improved is no longer the latest live version."""


class PromptVersionsRepository:
    def __init__(self, session: Any):
        self.session = session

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
        self, conn: Any, prompt_id: int, *, expected_version: int | None = None,
    ) -> dict[str, Any]:
        db = self.session
        if expected_version is None:
            cursor = db._cursor_exec(conn, _SELECT_LIVE_PROMPT_SQL, (prompt_id,))
        else:
            query = """
                SELECT p.* FROM prompt_studio_prompts p
                WHERE p.id = ? AND p.version_number = ? AND p.deleted = FALSE
                  AND NOT EXISTS (
                    SELECT 1 FROM prompt_studio_prompts v
                    WHERE v.project_id = p.project_id AND v.name = p.name AND v.version_number > p.version_number
                  )
            """
            if db.backend_type == BackendType.POSTGRESQL:
                query += " FOR SHARE OF p"
            cursor = db._cursor_exec(conn, query, (prompt_id, expected_version))
        row = cursor.fetchone()
        if not row:
            if expected_version is not None:
                raise _SourceVersionChanged("The source prompt changed. Reopen the latest version and reapply your changes.")
            raise InputError(f"Prompt {prompt_id} not found or already deleted")  # noqa: TRY003
        return db._row_to_dict(cursor, row) or {}

    def _next_history_version(self, conn: Any, project_id: int, name: str) -> int:
        """Allocate the next number when explicitly deriving from a historical version."""
        db = self.session
        if db.backend_type == BackendType.POSTGRESQL:
            # Serialize competing allocations, including conversions from different parents.
            db._cursor_exec(
                conn, "SELECT id FROM prompt_studio_projects WHERE id = ? FOR NO KEY UPDATE", (project_id,)
            )
        cursor = db._cursor_exec(
            conn,
            "SELECT COALESCE(MAX(version_number), 0) FROM prompt_studio_prompts WHERE project_id = ? AND name = ?",
            (project_id, name),
        )
        return int(cursor.fetchone()[0]) + 1

    def _insert(self, conn: Any, *, source: dict[str, Any], version: int, fields: dict[str, Any],
                few_shot_examples: Any, modules_config: Any, parent_id: int, change_description: str,
                client_id: str, name: Optional[str] = None) -> dict[str, Any]:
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
                parent_id,
                change_description,
                client_id,
                inherited_family(db, conn, source["project_id"], parent_id),
            ),
        )
        return db._row_to_dict(cursor, cursor.fetchone()) or {}

    def _run(self, fn: Any, failure: str) -> dict[str, Any]:
        try:
            return run_with_contention_retry(fn)
        except _SourceVersionChanged:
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
        name: Optional[str] = None,
        system_prompt: Optional[str] = None,
        user_prompt: Optional[str] = None,
        prompt_format: Optional[str] = None,
        prompt_schema_version: Optional[int] = None,
        prompt_definition: Optional[Any] = None,
        few_shot_examples: Optional[Any] = None,
        modules_config: Optional[Any] = None,
        client_id: Optional[str] = None,
        allow_historical_parent: bool = False,
        optimizer_label: str | None = None,
        frozen_signature: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        if not change_description:
            raise InputError("change_description is required")  # noqa: TRY003
        db = self.session

        def _create() -> dict[str, Any]:
            with db._write_lock, db.transaction() as conn:
                current = self._load_live_prompt(conn, prompt_id, expected_version=expected_version)
                if optimizer_label is not None and current.get("prompt_format") == "structured":
                    raise InputError("Text optimizers cannot edit structured prompt definitions")
                if frozen_signature is not None:
                    # The measured version must keep rendering the admitted contract
                    # even if the shared source signature changes during the run.
                    if (
                        frozen_signature.get("project_id") != current["project_id"]
                        or frozen_signature.get("id") != current.get("signature_id")
                    ):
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
                target_name = name if name is not None else current["name"]
                version = int(current["version_number"]) + 1
                if optimizer_label is not None:
                    # Siblings share a version sequence but always point to the
                    # evaluated parent, never to the previous alternative.
                    target_name = f"{current['name']} ({optimizer_label})"
                    version = max(version, self._next_history_version(conn, current["project_id"], target_name))
                elif allow_historical_parent:
                    version = self._next_history_version(conn, current["project_id"], target_name)
                return self._insert(
                    conn,
                    source=current,
                    name=target_name,
                    version=version,
                    fields=fields,
                    few_shot_examples=(
                        few_shot_examples if few_shot_examples is not None else current.get("few_shot_examples")
                    ),
                    modules_config=modules_config if modules_config is not None else current.get("modules_config"),
                    parent_id=prompt_id,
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

    def revert(self, prompt_id: int, target_version: int, *, client_id: Optional[str] = None) -> dict[str, Any]:
        if target_version < 1:
            raise InputError("target_version must be >= 1")  # noqa: TRY003
        db = self.session

        def _revert() -> dict[str, Any]:
            with db._write_lock, db.transaction() as conn:
                current = self._load_live_prompt(conn, prompt_id)
                key = (current.get("project_id"), current.get("name"))
                cursor = db._cursor_exec(
                    conn,
                    "SELECT * FROM prompt_studio_prompts"
                    " WHERE project_id = ? AND name = ? AND version_number = ? AND deleted = FALSE LIMIT 1",
                    (*key, target_version),
                )
                target_row = cursor.fetchone()
                if not target_row:
                    raise InputError(  # noqa: TRY003
                        f"Version {target_version} not found for prompt {current.get('name')}"
                    )
                target = db._row_to_dict(cursor, target_row) or {}
                version = self._next_history_version(conn, *key)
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
                    parent_id=prompt_id,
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

    def list(self, project_id: int, prompt_name: str, *, include_deleted: bool = False) -> list[dict[str, Any]]:
        db = self.session
        query = """
            SELECT id, uuid, version_number, name, change_description,
                   created_at, parent_version_id, prompt_format,
                   prompt_schema_version, prompt_definition,
                   system_prompt, user_prompt
            FROM prompt_studio_prompts
            WHERE project_id = ? AND name = ?
        """
        if not include_deleted:
            query += " AND deleted = FALSE"
        query += " ORDER BY version_number DESC"
        try:
            cursor = db._execute(query, (project_id, prompt_name))
            return [db._row_to_dict(cursor, row) for row in cursor.fetchall() if row]
        except DB_ERRORS as exc:
            raise DatabaseError(  # noqa: TRY003
                f"Failed to list versions for prompt '{prompt_name}' in project {project_id}: {exc}"
            ) from exc
