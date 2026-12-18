"""Persistence operations for generated quizzes and their questions."""

from __future__ import annotations

import sqlite3
from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

from tldw_Server_API.app.core.DB_Management.backends.base import (
    DatabaseError as BackendDatabaseError,
)
from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import BackendType, CharactersRAGDBError

if TYPE_CHECKING:
    from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB


class QuizStore:
    """Focused persistence seam for quiz question writes."""

    def __init__(self, db: CharactersRAGDB) -> None:
        self._db = db

    def create_quiz_with_questions(
        self,
        quiz_data: dict[str, Any],
        questions: Sequence[dict[str, Any]],
    ) -> tuple[dict[str, Any], list[dict[str, Any]]]:
        """Publish a generated quiz, its ordered questions and final count in one transaction."""
        try:
            with self._db.transaction() as conn:
                quiz_id = self._db.create_quiz(**quiz_data)
                for index, question in enumerate(questions):
                    self.insert_question_row(conn, quiz_id=quiz_id, order_index=index, **question)
                if questions:
                    self._db._recount_quiz_questions(conn, quiz_id, version_increment=len(questions))
                quiz = self._db.get_quiz(quiz_id)
                if quiz is None:
                    raise CharactersRAGDBError("Failed to load generated quiz")
                items = self._db.list_questions(quiz_id, include_answers=True, limit=None)["items"]
                return quiz, items
        except (sqlite3.Error, BackendDatabaseError) as exc:
            raise CharactersRAGDBError(f"Failed to create generated quiz: {exc}") from exc

    def insert_question_row(
        self,
        conn: Any,
        *,
        quiz_id: int,
        question_type: str,
        question_text: str,
        correct_answer: int | str | list[int] | dict[str, str],
        options: list[str] | None = None,
        explanation: str | None = None,
        hint: str | None = None,
        hint_penalty_points: int = 0,
        source_citations: list[dict[str, Any]] | None = None,
        points: int = 1,
        order_index: int = 0,
        tags: list[str] | None = None,
        client_id: str = "unknown",
        group_id: str | None = None,
        group_prompt: str | None = None,
    ) -> int:
        """Insert a question on the caller’s transaction."""
        now = self._db.ctx.utc_now_iso()
        norm_correct = self._db._normalize_quiz_correct_answer(question_type, correct_answer)
        options_json = self._db._ensure_json_string(options)
        tags_json = self._db._ensure_json_string(tags)
        source_citations_json = self._db._ensure_json_string(source_citations)
        normalized_hint = (hint or "").strip() or None
        normalized_hint_penalty = max(0, int(hint_penalty_points or 0))
        insert_sql = (
            "INSERT INTO quiz_questions(quiz_id, question_type, question_text, group_id, group_prompt, options, correct_answer, "
            "explanation, hint, hint_penalty_points, source_citations_json, points, order_index, tags_json, deleted, client_id, "
            "version, created_at, last_modified) "
            "VALUES(?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)"
        )
        params = (
            quiz_id,
            question_type,
            question_text,
            group_id,
            group_prompt,
            options_json,
            norm_correct,
            explanation,
            normalized_hint,
            normalized_hint_penalty,
            source_citations_json,
            points,
            order_index,
            tags_json,
            False,
            self._db.client_id
            if self._db.backend_type == BackendType.POSTGRESQL
            else client_id or self._db.client_id,
            1,
            now,
            now,
        )
        if self._db.backend_type == BackendType.POSTGRESQL:
            cursor = conn.execute(insert_sql + " RETURNING id", params)
            row = cursor.fetchone()
            question_id = int(row["id"]) if row else None
        else:
            cursor = conn.execute(insert_sql, params)
            question_id = cursor.lastrowid
        if question_id is None:
            raise CharactersRAGDBError("Failed to determine question ID after insert")  # noqa: TRY003
        return int(question_id)
