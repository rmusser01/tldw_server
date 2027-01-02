"""Read pages of quiz evidence from the graded attempt's immutable JSON snapshot."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from typing import TYPE_CHECKING, Any

from tldw_Server_API.app.core.DB_Management.backends.base import BackendType
from tldw_Server_API.app.core.DB_Management.chacha.quiz_evidence_read import STRIP_CHARS, evidence_cursor

if TYPE_CHECKING:
    from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB


def _postgres_snapshot_arrays(db: CharactersRAGDB, attempt_id: int) -> tuple[str, str]:
    """Select only valid arrays, including malformed historical TEXT on PG 13–15."""
    columns = ("questions_snapshot", "answers")
    connection = db.get_connection()
    if connection._connection.info.server_version >= 160000:
        questions, answers = (
            f"CASE WHEN qa.{col} IS JSON ARRAY THEN CAST(qa.{col} AS json) END" for col in columns
        )
        return questions, answers

    # Older Postgres has no nonthrowing text-to-JSON predicate. Probe shape
    # inside a savepoint, catching only the driver's invalid input exception.
    # A caller's transaction keeps both its writes and its ownership.
    from psycopg.errors import InvalidTextRepresentation

    expressions: list[str] = []
    with db.transaction(preserve_existing=True) as conn:
        if not hasattr(conn, "_connection"):
            raise RuntimeError("PostgreSQL evidence requires a backend connection")
        raw = conn._connection
        if raw.info.transaction_status.name == "IDLE":
            conn.execute("BEGIN")
        for col in columns:
            try:
                with raw.transaction(), raw.cursor() as cursor:
                    cursor.execute(
                        f"SELECT json_typeof(CAST(qa.{col} AS json)) AS kind "  # nosec B608 -- Two fixed column names.
                        "FROM quiz_attempts qa JOIN quizzes quiz ON quiz.id = qa.quiz_id "
                        "WHERE qa.id = %s AND quiz.client_id = %s",
                        (attempt_id, db.client_id),
                    )
                    row = cursor.fetchone()
                is_array = row is not None and row["kind"] == "array"
            except InvalidTextRepresentation:
                is_array = False
            expressions.append(f"CAST(qa.{col} AS json)" if is_array else "NULL::json")
    return expressions[0], expressions[1]


def _evidence_projection(postgres: bool) -> tuple[str, str]:
    """Keep only the snapshot fields used by quiz evidence and cap scalar text before transfer."""
    obj = "json_build_object" if postgres else "json_object"
    quote = "to_json" if postgres else "json_quote"
    trim = "btrim" if postgres else "trim"
    string_kind = "string" if postgres else "text"

    def text_field(value: str) -> str:
        # The lookahead also protects internal whitespace at an excerpt boundary
        # from a later Python strip(). The suffix never enters the retained prefix.
        stripped = f"{trim}({value}, b.spaces)"
        return (f"CASE WHEN length({stripped}) > b.n "
                f"THEN substr({stripped}, 1, b.n + 1) || '.' ELSE {stripped} END")

    def answer_value(row: str, field: str) -> str:
        value = f"{row} -> '{field}'"
        kind = f"json_typeof({value})" if postgres else f"json_type({row}, '$.{field}')"
        scalar = f"substr({row} ->> '{field}', 1, b.n + 1)"
        bounded = f"CASE WHEN {kind} = '{string_kind}' THEN {quote}({scalar}) ELSE {value} END"
        # SQLite loses JSON subtypes through CASE on some engine versions.
        return bounded if postgres else f"json({bounded})"

    qtext = text_field("s.question ->> 'question_text'")
    qexplain = text_field("s.question ->> 'explanation'")
    aexplain = text_field("s.answer ->> 'explanation'")
    q = (f"{obj}('id', s.question -> 'id', 'question_text', {qtext}, "
         f"'correct_answer', {answer_value('s.question', 'correct_answer')}, 'explanation', {qexplain}, "
         "'source_citations', s.question -> 'source_citations')")
    a = (f"{obj}('user_answer', {answer_value('s.answer', 'user_answer')}, 'is_correct', s.answer -> 'is_correct', "
         f"'correct_answer', {answer_value('s.answer', 'correct_answer')}, 'explanation', {aexplain}, "
         "'source_citations', s.answer -> 'source_citations')")
    # A long question exhausts the item before any answer or citations. Avoid
    # projecting those possibly structured fields at all in that common case.
    qhead = f"{obj}('id', s.question -> 'id', 'question_text', {qtext})"
    truncated = f"COALESCE(length({qtext}), 0) > b.n"
    return (
        f"CASE WHEN s.question IS NULL THEN NULL WHEN {truncated} THEN CAST({qhead} AS text) "
        f"ELSE CAST({q} AS text) END",
        f"CASE WHEN s.answer IS NOT NULL AND NOT ({truncated}) THEN CAST({a} AS text) END",
    )


@contextmanager
def attempt_evidence_cursor(
    db: CharactersRAGDB,
    attempt_id: int,
    *,
    question_id: int | None,
    max_text_chars: int,
) -> Iterator[Any]:
    """Stream selected question/answer pairs in snapshot order.

    Rank the whole snapshot once using compact positions and grades. An absent
    attempt has zero rows. A present attempt with no match has one null row.
    """
    params: list[Any] = [attempt_id]
    postgres = db.backend_type == BackendType.POSTGRESQL
    if postgres:
        qarray, aarray = _postgres_snapshot_arrays(db, attempt_id)
        attempt_sql = f"""
            SELECT {qarray} AS questions, {aarray} AS answers
            FROM quiz_attempts qa JOIN quizzes quiz ON quiz.id = qa.quiz_id
            WHERE qa.id = ? AND quiz.client_id = ?
        """  # nosec B608 -- Array expressions are fixed dialect syntax.
        params.append(db.client_id)
        questions = "json_array_elements(t.questions) WITH ORDINALITY AS q(value, ord)"
        answers = "json_array_elements(t.answers) WITH ORDINALITY AS a(value, ord)"
        qpos, apos = "q.ord - 1", "a.ord - 1"
        selection = """
            ordered AS (
                SELECT p.qpos, p.apos FROM attempt t LEFT JOIN page p ON TRUE
                ORDER BY p.qpos OFFSET 0
            ),
            selected AS (
                SELECT p.qpos, t.questions -> CAST(p.qpos AS integer) AS question,
                       t.answers -> CAST(p.apos AS integer) AS answer
                FROM ordered p CROSS JOIN attempt t
            )
        """
        snapshot = "FROM (SELECT p.question, p.answer) s"
        rank = ""
    else:
        attempt_sql = """
            SELECT CASE WHEN json_valid(questions_snapshot) THEN
                          CASE WHEN json_type(questions_snapshot) = 'array' THEN questions_snapshot END END AS questions,
                   CASE WHEN json_valid(answers) THEN
                          CASE WHEN json_type(answers) = 'array' THEN answers END END AS answers
            FROM quiz_attempts WHERE id = ?
        """
        questions, answers = "json_each(t.questions) q", "json_each(t.answers) a"
        qpos, apos = "q.key", "a.key"
        # Older SQLite versions can sort fully projected rows even when an
        # inner query sorted positions. Use a matching window to sort just the
        # positions before the correlated subqueries extract snapshot JSON.
        # No caller reads snapshot_rank. SQLite drops the outer ORDER BY when it
        # matches the window's, so this column keeps the sort on compact position
        # rows. LIMIT -1 stops the extraction being flattened into each reference.
        # Removing either still passes on newer SQLite; only older versions such
        # as CI's 3.45.3 fail the bounded-read test.
        selection = "selected AS (SELECT p.qpos, p.apos FROM attempt t LEFT JOIN page p ON TRUE)"
        rank = ", ROW_NUMBER() OVER (ORDER BY p.qpos) AS snapshot_rank"
        snapshot = """
            FROM (
                SELECT json_extract(t.questions, '$[' || p.qpos || ']') AS question,
                       json_extract(t.answers, '$[' || p.apos || ']') AS answer
                FROM attempt t LIMIT -1
            ) s
        """

    # The breakdown indexed the last answer per question. An explicit question
    # lookup selected the first answer, including on old duplicate submissions.
    answer_order = "DESC" if question_id is None else "ASC"
    question_filter = ""
    if question_id is not None:
        question_filter = "AND CAST(q.value ->> 'id' AS bigint) = ?"
        params.append(question_id)
    missed_filter = "WHERE missed = any_missed" if question_id is None else ""
    question, answer = _evidence_projection(postgres)
    params.extend((max_text_chars, STRIP_CHARS))
    sql = f"""
        WITH attempt AS ({attempt_sql}),
        grades AS (
            SELECT CAST(a.value ->> 'question_id' AS bigint) AS question_id,
                   {apos} AS apos,
                   CASE WHEN CAST(a.value -> 'is_correct' AS text) = 'false' THEN 1 ELSE 0 END AS missed,
                   ROW_NUMBER() OVER (PARTITION BY CAST(a.value ->> 'question_id' AS bigint)
                                      ORDER BY {apos} {answer_order}) AS answer_number
            FROM attempt t CROSS JOIN {answers}
        ),
        candidates AS (
            SELECT {qpos} AS qpos, g.apos, COALESCE(g.missed, 0) AS missed,
                   MAX(COALESCE(g.missed, 0)) OVER () AS any_missed
            FROM attempt t CROSS JOIN {questions}
            LEFT JOIN grades g ON g.question_id = CAST(q.value ->> 'id' AS bigint) AND g.answer_number = 1
            WHERE q.value ->> 'id' IS NOT NULL {question_filter}
        ),
        page AS (
            SELECT qpos, apos FROM candidates {missed_filter}
        ),
        {selection}
        SELECT (SELECT {question} {snapshot}) AS question, (SELECT {answer} {snapshot}) AS answer {rank}
        FROM selected p
        CROSS JOIN (SELECT CAST(? AS integer) AS n, CAST(? AS text) AS spaces) b ORDER BY p.qpos
    """  # nosec B608 -- SQL fragments select fixed dialect syntax; inputs are bound below.
    with evidence_cursor(db, sql, tuple(params)) as cursor:
        yield cursor
