"""Native, tenant-scoped persistence for generated Chatbook documents and prompts."""

from __future__ import annotations

import json
from collections.abc import Iterator
from contextlib import contextmanager
from typing import TYPE_CHECKING, Any

from loguru import logger

from tldw_Server_API.app.core.DB_Management.backends.base import BackendType

if TYPE_CHECKING:
    from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB

_DOCUMENT_SELECT = """SELECT id, conversation_id, document_type, title, content, provider, model,
    generation_time_ms, token_count, created_at, metadata FROM generated_documents"""


class DocumentGenerationStore:
    """Store documents and prompt revisions on the current ChaCha checkout."""

    def __init__(self, db: CharactersRAGDB) -> None:
        self.db = db

    def _scoped(self, statement: str, suffix: str = "", **filters: Any) -> tuple[str, tuple[Any, ...]]:
        """Add predicates from fixed store column names. Bind every value, including the tenant."""
        if self.db.backend_type == BackendType.POSTGRESQL:
            filters["client_id"] = self.db.client_id
        where = " WHERE " + " AND ".join(name + " = ?" for name in filters) if filters else ""
        return statement + where + suffix, tuple(filters.values())

    def _document_query(
        self, statement: str, conversation_id: str | None, kind: str | None, suffix: str = ""
    ) -> tuple[str, tuple[Any, ...]]:
        optional = {"conversation_id": conversation_id, "document_type": kind}
        return self._scoped(statement, suffix, **{name: value for name, value in optional.items() if value is not None})

    def _read(self, query: str, params: tuple = ()) -> Any:
        return self.db.execute_query(query, params, read_only=True, log_params=False)

    @contextmanager
    def _prompt_transaction(self) -> Iterator[Any]:
        """Roll back the entire prompt change even when the caller owns the transaction."""
        with self.db.transaction(preserve_existing=True) as conn:
            conn.execute("SAVEPOINT document_prompt_edit")
            try:
                yield conn
            except BaseException:
                conn.execute("ROLLBACK TO SAVEPOINT document_prompt_edit")
                raise
            finally:
                conn.execute("RELEASE SAVEPOINT document_prompt_edit")

    def active_prompt(self, kind: str) -> dict | None:
        query = self._scoped(
            "SELECT system_prompt, user_prompt, temperature, max_tokens FROM user_prompts",
            document_type=kind,
            is_active=True,
        )
        row = self._read(*query).fetchone()
        return dict(row) if row else None

    def replace_prompt(self, kind: str, system: str, user: str, temperature: float, max_tokens: int) -> None:
        deactivate = self._scoped("UPDATE user_prompts SET is_active = FALSE", document_type=kind, is_active=True)
        with self._prompt_transaction() as conn:
            conn.execute(*deactivate)
            conn.execute(
                """INSERT INTO user_prompts(document_type,system_prompt,user_prompt,temperature,max_tokens,is_active)
                            VALUES (?,?,?,?,?,TRUE)""",
                (kind, system, user, temperature, max_tokens),
            )

    def insert_document(
        self,
        *,
        conversation_id: str | None,
        document_type: str,
        title: str,
        content: str,
        provider: str,
        model: str,
        generation_time_ms: int,
        token_count: int | None,
        metadata: dict | None = None,
    ) -> dict[str, Any]:
        try:
            serialized_metadata = json.dumps(metadata or {})
        except (TypeError, ValueError, RecursionError) as exc:
            # Manual publishers historically retained valid content when optional metadata could not be encoded.
            logger.warning("Discarding unserializable generated document metadata: {}", type(exc).__name__)
            serialized_metadata = "{}"
        values = (
            conversation_id,
            document_type,
            title,
            content,
            provider,
            model,
            generation_time_ms,
            token_count,
            serialized_metadata,
        )
        with self.db.transaction(preserve_existing=True) as conn:
            row = conn.execute(
                """INSERT INTO generated_documents
                (conversation_id,document_type,title,content,provider,model,generation_time_ms,token_count,metadata)
                VALUES (?,?,?,?,?,?,?,?,?) RETURNING id, conversation_id, document_type, title, content,
                provider, model, generation_time_ms, token_count, created_at, metadata""",
                values,
            ).fetchone()
        return dict(row)

    def documents(
        self, conversation_id: str | None, kind: str | None, limit: int | None = None, offset: int = 0
    ) -> list[dict]:
        query, params = self._document_query(
            _DOCUMENT_SELECT, conversation_id, kind, " ORDER BY created_at DESC, id DESC"
        )
        if limit is not None:
            query += " LIMIT ? OFFSET ?"
            params += (limit, offset)
        return [dict(row) for row in self._read(query, params).fetchall()]

    def document_count(self, conversation_id: str | None = None, kind: str | None = None) -> int:
        query = self._document_query("SELECT COUNT(*) AS total FROM generated_documents", conversation_id, kind)
        return self._read(*query).fetchone()["total"]

    def document(self, document_id: int | str) -> dict | None:
        row = self._read(*self._scoped(_DOCUMENT_SELECT, id=document_id)).fetchone()
        return dict(row) if row else None

    def delete(self, document_id: int | str) -> bool:
        with self.db.transaction(preserve_existing=True):
            query, params = self._scoped("DELETE FROM generated_documents", id=document_id)
            return self.db.execute_query(query, params, log_params=False).rowcount > 0

    def create_job(
        self, job_id: str, conversation_id: str | None, kind: str, provider: str, model: str, config: dict
    ) -> None:
        with self.db.transaction(preserve_existing=True) as conn:
            conn.execute(
                """INSERT INTO generation_jobs(job_id,conversation_id,document_type,status,provider,model,prompt_config)
                VALUES (?,?,?,'pending',?,?,?)""",
                (job_id, conversation_id, kind, provider, model, json.dumps(config)),
            )

    def job(self, job_id: str) -> dict | None:
        query = self._scoped(
            """SELECT job_id, conversation_id, document_type, status, provider, model,
                result_content, error_message, created_at, started_at, completed_at, prompt_config FROM generation_jobs""",
            job_id=job_id,
        )
        row = self._read(*query).fetchone()
        if row is None:
            return None
        job = dict(row)
        config = job["prompt_config"] or {}
        job["prompt_config"] = json.loads(config) if isinstance(config, str) else config
        return job

    def begin_attempt(self, job_id: str) -> bool:
        """A replacement lease may resume a generation interrupted before publication."""
        query = self._scoped(
            "UPDATE generation_jobs SET status='in_progress', started_at=COALESCE(started_at, CURRENT_TIMESTAMP)",
            " AND status IN ('pending','in_progress')",
            job_id=job_id,
        )
        with self.db.transaction() as conn:
            return conn.execute(*query).rowcount == 1

    def finish_attempt(self, job: dict[str, Any], content: str | None, elapsed_ms: int) -> bool:
        """Publish the document and its receipt together, unless cancellation already won."""
        query, params = self._scoped(
            "UPDATE generation_jobs SET status=?, completed_at=CURRENT_TIMESTAMP, result_content=?, error_message=?",
            " AND status='in_progress'",
            job_id=job["job_id"],
        )
        values = ("completed", content, None) if content else ("failed", None, "Document generation failed.")
        with self.db.transaction() as conn:
            if conn.execute(query, (*values, *params)).rowcount != 1:
                return False
            if content:
                kind = job["document_type"]
                record = self.insert_document(
                    conversation_id=job["conversation_id"],
                    document_type=kind,
                    title=kind.replace("_", " ").title(),
                    content=content,
                    provider=job["provider"],
                    model=job["model"],
                    generation_time_ms=elapsed_ms,
                    token_count=None,
                    metadata={"generation_job_id": job["job_id"]},
                )
                update, args = self._scoped(
                    "UPDATE generation_jobs SET prompt_config=?", job_id=job["job_id"]
                )
                config = {**job["prompt_config"], "document_id": record["id"]}
                conn.execute(update, (json.dumps(config), *args))
        return True

    def fail_unsettled(self, job_id: str) -> None:
        """Reflect exhausted shared work without replacing a committed item or cancellation."""
        query = self._scoped(
            "UPDATE generation_jobs SET status='failed', completed_at=CURRENT_TIMESTAMP, "
            "error_message='Document worker could not complete the job.'",
            " AND status IN ('pending','in_progress')",
            job_id=job_id,
        )
        with self.db.transaction() as conn:
            conn.execute(*query)

    def update_job(self, job_id: str, status: str, content: str | None, error: str | None) -> bool:
        updates, values = ["status = ?"], [status]
        if status == "in_progress":
            updates.append("started_at = CURRENT_TIMESTAMP")
        elif status in ("completed", "failed", "cancelled"):
            updates.append("completed_at = CURRENT_TIMESTAMP")
        if content:
            updates.append("result_content = ?")
            values.append(content)
        if error:
            updates.append("error_message = ?")
            values.append(error)
        # Assignment fragments are fixed above. Result values and the job identity remain parameters.
        statement = "UPDATE generation_jobs SET " + ", ".join(updates)  # nosec B608
        query, params = self._scoped(statement, job_id=job_id)
        with self.db.transaction(preserve_existing=True) as conn:
            return conn.execute(query, (*values, *params)).rowcount > 0

    def cancel_job(self, job_id: str) -> bool:
        query = self._scoped(
            "UPDATE generation_jobs SET status='cancelled', completed_at=CURRENT_TIMESTAMP",
            " AND status IN ('pending','in_progress')",
            job_id=job_id,
        )
        with self.db.transaction(preserve_existing=True) as conn:
            return conn.execute(*query).rowcount > 0

    def save_prompt_config(self, user: str, prompts: dict[str, str]) -> None:
        key = (
            "client_id, user_id, document_type"
            if self.db.backend_type == BackendType.POSTGRESQL
            else "user_id, document_type"
        )
        # The conflict columns match the backend's unique constraint. Every prompt is bound below.
        query = f"""INSERT INTO user_prompt_configs(user_id,document_type,custom_prompt) VALUES (?,?,?)
            ON CONFLICT ({key}) DO UPDATE SET custom_prompt=excluded.custom_prompt, updated_at=CURRENT_TIMESTAMP"""  # nosec B608
        with self._prompt_transaction() as conn:
            for kind, prompt in prompts.items():
                conn.execute(query, (user, kind, prompt))

    def custom_prompt(self, user: str, kind: str) -> str | None:
        query = self._scoped("SELECT custom_prompt FROM user_prompt_configs", user_id=user, document_type=kind)
        row = self._read(*query).fetchone()
        return row["custom_prompt"] if row else None

    def statistics(self) -> dict:
        document_counts = self._scoped(
            "SELECT document_type, COUNT(*) AS count FROM generated_documents", " GROUP BY document_type"
        )
        by_type = self._read(*document_counts).fetchall()
        counts = {row["document_type"]: row["count"] for row in by_type}
        job_counts = self._scoped("""SELECT COUNT(*) AS total_jobs,
            COUNT(CASE WHEN status='completed' THEN 1 END) AS completed_jobs,
            COUNT(CASE WHEN status='failed' THEN 1 END) AS failed_jobs FROM generation_jobs""")
        jobs = self._read(*job_counts).fetchone()
        return {
            "total_documents": sum(counts.values()),
            "documents_by_type": counts,
            **dict(jobs),
            "success_rate": jobs["completed_jobs"] / jobs["total_jobs"] if jobs["total_jobs"] else 0,
        }
