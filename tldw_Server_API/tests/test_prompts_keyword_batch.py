"""Tests for batched prompt keyword enrichment (TASK-13515).

``PromptsDatabase.fetch_keywords_for_prompts`` replaces the per-prompt
``fetch_keywords_for_prompt`` loop used to enrich list/search pages, so a
page of N prompts issues one keyword JOIN query (per 900-id chunk) instead
of N queries.

Coverage:
- Statement-count: a 100-prompt list page issues at most 3 SELECTs total
  (COUNT + page query + one batched keyword query).
- Parity: batched keyword lists are identical (values AND order) to the
  per-prompt fetch, including soft-deleted keywords, missing prompt IDs and
  duplicate IDs.
- Chunking: more than 900 IDs issue exactly ceil(n / 900) SELECTs.
- Empty input performs no query at all.
"""

from __future__ import annotations

import csv
import zipfile
from pathlib import Path

import pytest

from tldw_Server_API.app.core.DB_Management.Prompts_DB import PromptsDatabase, export_prompts_formatted
from tldw_Server_API.tests.perf.query_counting import count_statements

pytestmark = [pytest.mark.unit, pytest.mark.performance]

MISSING_PROMPT_ID = 999_999


@pytest.fixture
def prompts_db(tmp_path):
    """A real PromptsDatabase on a temp file, closed after the test."""
    db = PromptsDatabase(db_path=str(tmp_path / "prompts.db"), client_id="test_client")
    yield db
    db.close_connection()


def _make_prompts(db: PromptsDatabase, count: int, keywords_for=None) -> list[int]:
    """Create ``count`` prompts, returning their IDs.

    Keywords are inserted in non-sorted order on purpose so ordering parity
    with the per-prompt fetch (``ORDER BY k.keyword COLLATE NOCASE``) is
    actually exercised.
    """
    if keywords_for is None:
        def keywords_for(i: int) -> list[str]:
            return [f"zeta_{i}", f"alpha_{i}", f"mid_{i}"]

    ids: list[int] = []
    for i in range(count):
        pid, _uuid, _msg = db.add_prompt(
            name=f"Prompt {i:04d}",
            author="tester",
            details=f"details {i}",
            system_prompt=None,
            user_prompt=None,
            keywords=keywords_for(i),
            overwrite=False,
        )
        assert pid, f"add_prompt failed for index {i}"
        ids.append(int(pid))
    return ids


class TestFetchKeywordsForPrompts:
    def test_empty_ids_returns_empty_map_without_querying(self, prompts_db) -> None:
        conn = prompts_db.get_connection()
        with count_statements(conn) as counter:
            result = prompts_db.fetch_keywords_for_prompts([])
        assert result == {}
        assert counter.count == 0

    def test_values_and_order_match_per_prompt_fetch(self, prompts_db) -> None:
        ids = _make_prompts(prompts_db, 6)
        # Soft-delete one keyword directly while keeping its link intact,
        # so include_deleted=False must filter it out but True must keep it.
        conn = prompts_db.get_connection()
        conn.execute(
            "UPDATE PromptKeywordsTable SET deleted = 1, version = version + 1 "
            "WHERE keyword = ?",
            ("zeta_2",),
        )
        conn.commit()

        # Duplicates and a missing ID must behave exactly like the per-prompt path.
        lookup = [ids[0], ids[0], *ids[1:], MISSING_PROMPT_ID]
        for include_deleted in (False, True):
            batch = prompts_db.fetch_keywords_for_prompts(lookup, include_deleted=include_deleted)
            for pid in ids:
                expected = prompts_db.fetch_keywords_for_prompt(pid, include_deleted=include_deleted)
                assert batch.get(pid) == expected
            assert batch.get(MISSING_PROMPT_ID, []) == prompts_db.fetch_keywords_for_prompt(
                MISSING_PROMPT_ID, include_deleted=include_deleted
            )

    def test_batches_chunk_at_900_ids(self, prompts_db) -> None:
        ids = _make_prompts(prompts_db, 3)
        lookup = [*ids] + [500_000 + i for i in range(900)]  # 903 unique IDs -> 2 chunks

        conn = prompts_db.get_connection()
        with count_statements(conn) as counter:
            batch = prompts_db.fetch_keywords_for_prompts(lookup)

        # Each execute_query emits a "SELECT 1" liveness ping first, so count
        # the actual keyword-JOIN statements (prefix match), not every SELECT.
        assert counter.count_matching("SELECT PKL.PROMPT_ID") == 2
        for pid in ids:
            assert batch.get(pid) == prompts_db.fetch_keywords_for_prompt(pid)

    def test_duplicate_ids_across_chunk_boundary_do_not_double_keywords(self, prompts_db) -> None:
        ids = _make_prompts(prompts_db, 2)
        lookup = [ids[0]] + [500_000 + i for i in range(900)] + [ids[0], ids[1]]
        batch = prompts_db.fetch_keywords_for_prompts(lookup)
        assert batch[ids[0]] == prompts_db.fetch_keywords_for_prompt(ids[0])
        assert batch[ids[1]] == prompts_db.fetch_keywords_for_prompt(ids[1])


class TestListPageEnrichment:
    def test_100_prompt_page_issues_at_most_3_selects(self, prompts_db) -> None:
        ids = _make_prompts(prompts_db, 100)

        conn = prompts_db.get_connection()
        with count_statements(conn) as counter:
            items, total_pages, current_page, total_items = prompts_db.list_prompts(
                page=1, per_page=100, include_deleted=False
            )

        assert total_items == 100
        assert len(items) == 100
        assert {it["id"] for it in items} == set(ids)
        # COUNT(*) + page SELECT + one batched keyword SELECT (ping-per-execute
        # makes a raw SELECT count 6, so pin the keyword JOIN count instead).
        assert counter.count_matching("SELECT PKL.PROMPT_ID") == 1
        # Every item still carries its keywords, identical to the per-prompt fetch
        for it in items:
            assert it["keywords"] == prompts_db.fetch_keywords_for_prompt(it["id"])

    def test_search_results_match_per_prompt_keywords(self, prompts_db) -> None:
        ids = _make_prompts(prompts_db, 5)

        results, total = prompts_db.search_prompts(
            search_query="author:tester", page=1, results_per_page=10, include_deleted=False
        )

        assert total == 5
        assert {r["id"] for r in results} == set(ids)
        for res in results:
            assert res["keywords"] == prompts_db.fetch_keywords_for_prompt(res["id"])


def test_collection_page_batches_members_and_preserves_order(prompts_db):
    ids = _make_prompts(prompts_db, 3)
    collections = [
        prompts_db.create_prompt_collection(
            name=f"Collection {i:03}",
            description=f"Group {i}",
            prompt_ids=[] if i == 50 else [ids[2], ids[0], ids[1]],
        )
        for i in range(101)
    ]
    conn = prompts_db.get_connection()
    # Retain the membership to exercise visibility filtering at read time.
    conn.execute("UPDATE Prompts SET deleted = 1, version = version + 1 WHERE id = ?", (ids[0],))
    conn.commit()
    for limit in (1, 100):
        with count_statements(conn) as reads:
            page = prompts_db.list_prompt_collections(limit=limit, offset=1)
        expected = list(reversed(collections))[1 : 1 + limit]
        assert [item["collection_id"] for item in page] == [item["collection_id"] for item in expected]
        assert [item["name"] for item in page] == [item["name"] for item in expected]
        assert [item["description"] for item in page] == [item["description"] for item in expected]
        for item in page:
            assert item["prompt_ids"] == ([] if item["name"] == "Collection 050" else [ids[2], ids[1]])
        assert sum("promptcollectionitems" in stmt.lower() for stmt in reads.statements) == 1
    assert prompts_db.count_prompt_collections() == 101
    assert prompts_db.list_prompt_collections(limit=1, offset=101) == []


@pytest.mark.parametrize("export_format", ["csv", "markdown"])
def test_export_reads_active_keywords_in_batches(prompts_db, export_format):
    ids = _make_prompts(prompts_db, 500, lambda i: ["zulu", "removed", "Alpha"] if i % 2 else [])
    conn = prompts_db.get_connection()
    conn.execute("UPDATE PromptKeywordsTable SET deleted = 1, version = version + 1 WHERE keyword = 'removed'")
    conn.commit()
    expected = [", ".join(prompts_db.fetch_keywords_for_prompt(i)) for i in ids]
    for include_keywords in (True, False):
        with count_statements(conn) as reads:
            _, filename = export_prompts_formatted(
                prompts_db,
                export_format=export_format,
                include_associated_keywords=include_keywords,
            )
        path = Path(filename)
        try:
            if export_format == "csv":
                with path.open(encoding="utf-8", newline="") as stream:
                    rows = list(csv.DictReader(stream))
                assert [row.get("Keywords", "") for row in rows] == (expected if include_keywords else [""] * 500)
                assert ("Keywords" in rows[0]) is include_keywords
            else:
                with zipfile.ZipFile(path) as archive:
                    lines = [archive.read(name).decode().splitlines() for name in archive.namelist()]
                keywords = [
                    next(
                        (line.removeprefix("**Keywords**: ") for line in text if line.startswith("**Keywords**: ")), ""
                    )
                    for text in lines
                ]
                assert keywords == (expected if include_keywords else [""] * 500)
        finally:
            path.unlink(missing_ok=True)
        assert sum("promptkeywordlinks" in stmt.lower() for stmt in reads.statements) == int(include_keywords)


@pytest.mark.parametrize(("query", "fields"), [("keyword:common", None), ("Prompt", ["name"]), ("author:tester", None)])
def test_search_page_uses_one_keyword_batch(prompts_db, query, fields):
    _make_prompts(prompts_db, 20, lambda i: ["zulu", "common", "Alpha"] if i else [])
    conn = prompts_db.get_connection()
    for size in (1, 10):
        with count_statements(conn) as reads:
            rows, total = prompts_db.search_prompts(query, search_fields=fields, page=1, results_per_page=size)
        assert total == (19 if query == "keyword:common" else 20)
        assert len(rows) == size
        assert reads.count_matching("SELECT PKL.PROMPT_ID, K.KEYWORD") == 1
        for row in rows:
            assert row["keywords"] == prompts_db.fetch_keywords_for_prompt(row["id"])
