"""Exercise the same search corpus through the SQLite and PostgreSQL FTS backends."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import pytest
from hypothesis import given
from hypothesis import strategies as st

from tldw_Server_API.app.core.DB_Management.backends.base import (
    BackendType,
    DatabaseBackend,
    DatabaseConfig,
    DatabaseError,
    FTSQuery,
)
from tldw_Server_API.app.core.DB_Management.backends.fts_translator import MAX_FTS_QUERY_LENGTH, FTSQueryTranslator
from tldw_Server_API.app.core.DB_Management.backends.postgresql_backend import PostgreSQLBackend
from tldw_Server_API.app.core.DB_Management.backends.sqlite_backend import SQLiteBackend

DOCUMENTS = (
    "alpha beta",
    "beta alpha",
    "alpha gamma beta",
    "alphabet soup",
    "alpha gamma",
    "beta",
    "delta",
    "alpha",
)


@pytest.fixture(params=["sqlite", pytest.param("postgresql", marks=pytest.mark.postgres)])
def corpus(request: pytest.FixtureRequest, tmp_path: Path) -> Iterator[DatabaseBackend]:
    """Put indexed documents in an isolated test database."""
    backend: DatabaseBackend
    if request.param == "postgresql":
        backend = PostgreSQLBackend(request.getfixturevalue("pg_database_config"))
        backend.execute(
            "CREATE TABLE docs (body text, docs_tsv tsvector GENERATED ALWAYS AS (to_tsvector('english', body)) STORED)"
        )
    else:
        backend = SQLiteBackend(DatabaseConfig(backend_type=BackendType.SQLITE, sqlite_path=str(tmp_path / "fts.db")))
        backend.execute("CREATE VIRTUAL TABLE docs USING fts5(body)")
    for body in DOCUMENTS:
        backend.execute("INSERT INTO docs(body) VALUES (?)", (body,))
    try:
        yield backend
    finally:
        backend.get_pool().close_all()


def _matches(backend: DatabaseBackend, query: str) -> set[str]:
    """Use the application search entry point, including its normalization and escaping."""
    return {row["body"] for row in backend.fts_search(FTSQuery(table="docs", query=query))}


@pytest.mark.integration
def test_search_dialect_parity(corpus: DatabaseBackend) -> None:
    """Each supported spelling must select exactly the same documents on both engines."""
    for sqlite, postgres, indices in (
        ('"alpha beta"', "alpha <-> beta", {0}),
        ("alpha + beta", "alpha <-> beta", {0}),
        ("alph*", "alph:*", {0, 1, 2, 3, 4, 7}),
        ("alpha beta", "alpha & beta", {0, 1, 2}),
        ("alpha AND beta", "alpha & beta", {0, 1, 2}),
        ("alpha OR delta", "alpha | delta", {0, 1, 2, 4, 6, 7}),
        ("alpha NOT beta", "alpha & !beta", {4, 7}),
        ("alpha AND -beta", "alpha & !beta", {4, 7}),
        ("alpha -beta", "alpha & !beta", {4, 7}),
        ('"alpha ""beta"""', "'alpha' <-> 'beta'", {0}),
        ('"alpha beta" OR delta', "alpha<->beta|delta", {0, 6}),
        ('"alpha gam"*', "alpha <-> gam:*", {2, 4}),
        ('alpha -"gamma beta"', "alpha & !(gamma <-> beta)", {0, 1, 4, 7}),
        ("alpha NOT (beta OR gamma)", "alpha & !(beta | gamma)", {7}),
    ):
        for query in (sqlite, postgres):
            assert _matches(corpus, query) == {DOCUMENTS[i] for i in indices}, query


@pytest.mark.integration
def test_negation_round_trip(corpus: DatabaseBackend) -> None:
    """An implicit conjunction binds before NOT. Minus excludes only the next term."""
    for query, indices in (
        ("alpha NOT beta gamma", {0, 1, 4, 7}),
        ("alpha NOT beta + gamma", {0, 1, 2, 4, 7}),
        ("alpha -beta gamma", {4}),
    ):
        translated = FTSQueryTranslator.sqlite_to_postgres(query)
        expected = {DOCUMENTS[i] for i in indices}
        assert _matches(corpus, query) == expected, query
        assert _matches(corpus, translated) == expected, translated


@pytest.mark.integration
def test_sqlite_unrepresentable_tsqueries_match_nothing(tmp_path: Path) -> None:
    """An unsupported complement or distance must never broaden the result or break the next search."""
    backend = SQLiteBackend(DatabaseConfig(backend_type=BackendType.SQLITE, sqlite_path=str(tmp_path / "fts.db")))
    try:
        backend.execute("CREATE VIRTUAL TABLE docs USING fts5(body)")
        backend.execute("INSERT INTO docs(body) VALUES ('alpha beta')")
        assert _matches(backend, "NEAR(beta alpha, 1)") == {"alpha beta"}
        for query in ("!beta", "alpha OR -beta", "alpha | !beta", "alpha <2> beta", "alpha &", "alpha:A & beta"):
            assert _matches(backend, query) == set(), query
        assert _matches(backend, "alpha") == {"alpha beta"}
    finally:
        backend.get_pool().close_all()


def test_cross_dialect_quoting_and_caps() -> None:
    """Embedded punctuation is data, and truncation never parses operators beyond the cap."""
    assert FTSQueryTranslator.normalize_query('"alpha | beta"', "sqlite") == '"alpha | beta"'
    for engine in ("sqlite", "postgresql"):
        term = "x" * MAX_FTS_QUERY_LENGTH
        assert FTSQueryTranslator.normalize_query(term + "|delta", engine) == term


@pytest.mark.parametrize("prose", ["hello!", "x < 10", "<html>", "hello 'world'", "'", "!!!"])
def test_prose_punctuation_is_not_classified_as_tsquery(prose: str) -> None:
    """Trailing bangs, bare angle brackets, and prose apostrophes stay plain text, not tsquery."""
    from tldw_Server_API.app.core.DB_Management.backends.fts_translator import (
        _has_tsquery_syntax,
        sqlite_match_expression,
    )

    assert not _has_tsquery_syntax(prose), prose
    assert sqlite_match_expression(prose) == prose
    pg = FTSQueryTranslator.normalize_query(prose, "postgresql")
    assert pg and pg != prose, (prose, pg)


@pytest.mark.integration
@pytest.mark.postgres
def test_pg_rejects_unordered_near_before_execution(pg_database_config: DatabaseConfig) -> None:
    """An unordered FTS5 proximity group cannot be expressed by one ordered tsquery chain."""
    backend = PostgreSQLBackend(pg_database_config)
    with pytest.raises(DatabaseError, match="normalized to empty"):
        _matches(backend, "NEAR(alpha beta, 2)")


@given(st.lists(st.sampled_from(["alpha", "beta", "delta", "gamma"]), min_size=2, max_size=8))
def test_ordered_phrase_round_trip(words: list[str]) -> None:
    """Repeated terms and each adjacency remain in order in both directions."""
    tsquery = " <-> ".join(words)
    phrase = FTSQueryTranslator.postgres_to_sqlite(tsquery)
    assert FTSQueryTranslator.sqlite_to_postgres(phrase) == tsquery
