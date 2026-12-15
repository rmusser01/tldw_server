"""Search must bind the query and page, regardless of how many prompts match."""

import sqlite3
from collections.abc import Iterator
from pathlib import Path

import pytest

from tldw_Server_API.app.core.DB_Management.Prompts_DB import DatabaseError, PromptsDatabase


@pytest.fixture
def library(tmp_path: Path) -> Iterator[PromptsDatabase]:
    """Exercise the same SQLite connection and FTS indexes as the personal library."""
    db = PromptsDatabase(tmp_path / "prompts.db", client_id="search-test")
    try:
        yield db
    finally:
        db.close_connection()


@pytest.mark.parametrize(
    ("query", "fields"),
    [
        ("common", ["name"]),
        ("shared", ["keywords"]),
        ("common", ["name", "keywords"]),
        ("keyword: STRASSE", ["details"]),
    ],
)
@pytest.mark.parametrize("count", [4, 64])
def test_one_row_page_is_bounded_as_matches_grow(
    library: PromptsDatabase, query: str, fields: list[str], count: int
) -> None:
    """Count and page through more matches than can fit in a bind list."""
    conn = library.get_connection()
    for index in range(count):
        library.add_prompt(f"common{index}", "reader", "body", keywords=["Straße", "common", f"shared{index}"])
    trace: list[str] = []
    old = conn.setlimit(sqlite3.SQLITE_LIMIT_VARIABLE_NUMBER, 24)
    conn.set_trace_callback(trace.append)
    try:
        rows, total = library.search_prompts(query, fields, page=2, results_per_page=1)
    finally:
        conn.set_trace_callback(None)
        conn.setlimit(sqlite3.SQLITE_LIMIT_VARIABLE_NUMBER, old)
    assert total == count
    assert [row["name"] for row in rows] == [f"common{count - 2}"]
    assert rows[0]["keywords"] == ["common", f"shared{count - 2}", "Straße"]
    reads = [s for s in trace if s.startswith("SELECT ") and s != "SELECT 1"]
    assert len(reads) <= 3, reads
    assert all("LIMIT 1 OFFSET 1" in s for s in reads if "SELECT p.*" in s)


@pytest.mark.parametrize("query", ["alpha", "author:Alice", "keyword:alpha", None])
def test_broken_store_is_not_an_empty_search(library: PromptsDatabase, query: str | None) -> None:
    library.add_prompt("alpha", "Alice", "text", keywords=["alpha"])
    library.get_connection().execute("DROP TABLE Prompts")
    with pytest.raises(DatabaseError):
        library.search_prompts(query, ["name"])


def test_missing_index_falls_back_to_unicode_substrings_and_keeps_page_scope(library: PromptsDatabase) -> None:
    definition = {
        "schema_version": 1,
        "blocks": [{"id": "note", "name": "Note", "order": 0, "role": "user", "content": "Vorstraße"}],
    }
    library.add_prompt("first", "Ada", "Vorstraße")
    library.add_prompt("second", "Ada", "", prompt_definition=definition, keywords=["Zwei"])
    library.add_prompt("Vorstraße", "Bob", "other")
    removed, _, _ = library.add_prompt("hidden", "Ada", "Vorstraße")
    library.soft_delete_prompt(removed)
    assert library.search_prompts("STRASSE", ["details"]) == ([], 0)
    library.get_connection().execute("DROP TABLE prompts_fts")
    for page, expected in enumerate(["second", "first"], start=1):
        rows, total = library.search_prompts("STRASSE", ["details"], page=page, results_per_page=1)
        assert total == 2
        assert [row["name"] for row in rows] == [expected]
    assert library.search_prompts("STRASSE", ["details"], include_deleted=True)[1] == 3
    # Authored definition text participates whenever a text field is selected.
    assert library.search_prompts("STRASSE", ["author"])[1] == 1
    assert library.search_prompts("STRASSE", ["keywords"]) == ([], 0)
    assert library.search_prompts("author:ada")[1] == 2


def test_fts_combines_keyword_and_body_only_matches_without_duplicates(library: PromptsDatabase) -> None:
    library.add_prompt("one", "Ada", "sunshine")
    library.add_prompt("two", "Ada", "rain", keywords=["sunlit"])
    library.add_prompt("three", "Ada", "sun", keywords=["sunset"])
    for page, expected in enumerate(["three", "two", "one"], start=1):
        rows, total = library.search_prompts("sun", ["details", "keywords"], page=page, results_per_page=1)
        assert total == 3
        assert [row["name"] for row in rows] == [expected]
    assert library.search_prompts("sun", ["name"]) == ([], 0)
    assert library.search_prompts("sun", ["details"])[1] == 2
    assert library.search_prompts("keyword:sun")[1] == 0
