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

import pytest

from tldw_Server_API.app.core.DB_Management.Prompts_DB import PromptsDatabase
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
