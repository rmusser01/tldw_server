"""Batch 4 Stages 2+3+4 performance guards (TASK-13516).

Stage 2 — Prompts search naive fallback is bounded:
- A zero-match FTS search returns the empty page quickly: bounded statement
  count, the FTS index (not a full Prompts dump) is consulted, and no
  unbounded ``SELECT p.* FROM Prompts`` executes.
- The naive path (explicit test-mode / no-search-fields listing) paginates
  in SQL (``LIMIT ? OFFSET ?``) and never fetches every row to slice in
  Python.

Stage 3 — Chat analytics via SQL GROUP BY:
- ``ConversationStore.count_conversations_grouped`` mirrors the endpoint's
  old Python bucketing exactly (day and week granularities) on a
  randomized fixture; the reference implementation is kept inline below.
- The analytics endpoint never materializes conversation rows: only
  aggregate (GROUP BY) queries are executed.

Stage 4 — Keyword autocomplete is bounded:
- ``media_db.api.search_keywords`` returns at most ``limit`` rows using at
  most two bounded ``SELECT keyword FROM Keywords ... LIMIT`` statements,
  with prefix matches ranked before infix-only matches.
- The media keywords endpoint uses it instead of the full-table filter
  loop, and the prompts keyword listing endpoint paginates in SQL.
"""

from __future__ import annotations

import asyncio
import json
import random
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from typing import Any

import pytest

from tldw_Server_API.app.api.v1.endpoints.chat import get_chat_analytics
from tldw_Server_API.app.api.v1.endpoints.media.listing import list_media_keywords
from tldw_Server_API.app.api.v1.endpoints.prompts import list_all_keywords
from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB
from tldw_Server_API.app.core.DB_Management.Prompts_DB import PromptsDatabase
from tldw_Server_API.app.core.DB_Management.media_db.api import search_keywords
from tldw_Server_API.app.core.DB_Management.media_db.native_class import MediaDatabase
from tldw_Server_API.app.core.DB_Management.prompts_db_helpers import build_structured_prompt_searchable_text
from tldw_Server_API.tests.perf.query_counting import count_statements

pytestmark = [pytest.mark.unit, pytest.mark.performance]

# PromptsDatabase/ChaCha connection keep-alive pings one "SELECT 1" per
# execute_query call; FTS5 internals surface in the trace as "--"-prefixed
# shadow-table statements. Statement bounds below count real issued SQL only.
_PING = "SELECT 1"


def _work_statements(counter) -> list[str]:
    """Recorded statements excluding pings and FTS5 internal shadow queries."""
    return [
        s
        for s in counter.statements
        if s.strip() != _PING and not s.lstrip().startswith("--")
    ]


# =========================================================================
# Stage 2 — Prompts search naive fallback
# =========================================================================


class TestStage2PromptsSearchNaiveFallback:
    @pytest.fixture
    def prompts_db(self, tmp_path):
        db = PromptsDatabase(db_path=str(tmp_path / "stage2_prompts.db"), client_id="stage2_client")
        try:
            yield db
        finally:
            db.close_connection()

    @staticmethod
    def _seed(db: PromptsDatabase, filler: int, needle: str = "", needle_count: int = 0) -> list[int]:
        ids: list[int] = []
        for i in range(filler):
            pid, _, _ = db.add_prompt(
                name=f"Filler {i:04d}",
                author="tester",
                details=f"filler details {i:04d}",
                keywords=[f"filler_kw_{i:04d}"],
                overwrite=False,
            )
            ids.append(int(pid))
        for i in range(needle_count):
            pid, _, _ = db.add_prompt(
                name=f"Needle {i:02d} {needle}",
                author="tester",
                details=f"needle details {i:02d} {needle}",
                keywords=[f"needle_kw_{i:02d}"],
                overwrite=False,
            )
            ids.append(int(pid))
        return ids

    def test_zero_fts_matches_returns_empty_fast(self, prompts_db) -> None:
        self._seed(prompts_db, filler=250)
        conn = prompts_db.get_connection()

        with count_statements(conn) as counter:
            results, total = prompts_db.search_prompts(
                "zzz_totally_absent", search_fields=["name", "details"]
            )

        assert (results, total) == ([], 0)
        statements = _work_statements(counter)
        assert len(statements) <= 3, statements
        # No naive full dump: any Prompts ROW-materializing SELECT must be
        # LIMIT-bounded (COUNT aggregates are fine without one).
        for statement in statements:
            if "FROM Prompts" in statement and not statement.strip().upper().startswith("SELECT COUNT"):
                assert "LIMIT" in statement, statement
        # The miss is served by the FTS index, not a table scan.
        plan_rows = conn.execute(
            "EXPLAIN QUERY PLAN SELECT rowid FROM prompts_fts WHERE prompts_fts MATCH ?",
            ('"zzz_totally_absent"',),
        ).fetchall()
        assert any("VIRTUAL TABLE" in row["detail"] for row in plan_rows), [dict(r) for r in plan_rows]

    def test_fts_zero_match_does_not_trigger_naive_full_scan(self, prompts_db) -> None:
        """A miss must not degrade into the Python naive full-table dump."""
        self._seed(prompts_db, filler=120)
        conn = prompts_db.get_connection()

        with count_statements(conn) as counter:
            results, total = prompts_db.search_prompts("absentterm", search_fields=["name"])

        assert (results, total) == ([], 0)
        work = _work_statements(counter)
        # The naive dump would SELECT every prompt row and then fetch
        # keywords per prompt; assert neither shape ran.
        assert not any(
            statement.lstrip().upper().startswith("SELECT P.* FROM PROMPTS") and "LIMIT" not in statement.upper()
            for statement in work
        ), work
        assert len(work) <= 3, work

    def test_listing_mode_still_paginates_in_sql(self, prompts_db, monkeypatch) -> None:
        monkeypatch.setenv("TEST_MODE", "1")
        self._seed(prompts_db, filler=10, needle="sharedneedle", needle_count=6)
        conn = prompts_db.get_connection()

        with count_statements(conn) as counter:
            page_one, total_one = prompts_db.search_prompts("sharedneedle", page=1, results_per_page=2)
            page_two, total_two = prompts_db.search_prompts("sharedneedle", page=2, results_per_page=2)

        assert (total_one, total_two) == (6, 6)
        assert len(page_one) == len(page_two) == 2
        page_one_ids = {item["id"] for item in page_one}
        page_two_ids = {item["id"] for item in page_two}
        assert page_one_ids.isdisjoint(page_two_ids)

        work = _work_statements(counter)
        # Pagination happened in SQL: a Prompts SELECT with LIMIT ? OFFSET ?.
        assert any(
            "FROM Prompts" in statement and "LIMIT" in statement and "OFFSET" in statement
            for statement in work
        ), work
        # ...and no unbounded naive dump ran.
        assert not any(
            statement.lstrip().upper().startswith("SELECT P.* FROM PROMPTS") and "LIMIT" not in statement.upper()
            for statement in work
        ), work

    def test_listing_mode_matches_the_authored_snapshot_not_the_raw_definition(
        self, prompts_db, monkeypatch
    ) -> None:
        """The SQL listing path searches a definition's authored text, as ``build_structured_prompt_searchable_text`` does.

        A v1 definition is searched through its variables' name/label/description
        and its enabled blocks: never a variable's default value or a disabled
        block, which the raw JSON does contain. A recipe (``schema_version`` 2)
        contributes nothing. Each term's SQL result must equal the Python rule
        applied to every stored definition.
        """
        monkeypatch.setenv("TEST_MODE", "1")
        definition = {
            "schema_version": 1,
            "format": "structured",
            "variables": [
                {
                    "name": "Topicvarname",
                    "label": "Topicvarlabel",
                    "description": "Topicvardescription",
                    "default_value": "Vardefaulttoken",
                    "required": True,
                    "input_type": "textarea",
                }
            ],
            "blocks": [
                {
                    "id": "enabled",
                    "name": "Enabledblockname",
                    "role": "system",
                    "content": "Enabledblockcontent",
                    "enabled": True,
                    "order": 10,
                    "is_template": False,
                },
                {
                    "id": "disabled",
                    "name": "Disabledblockname",
                    "role": "system",
                    "content": "Disabledblockcontent",
                    "enabled": False,
                    "order": 20,
                    "is_template": False,
                },
            ],
        }
        v1_id, _, _ = prompts_db.add_prompt(
            name="Plain Title One",
            author="tester",
            details=None,
            prompt_format="structured",
            prompt_schema_version=1,
            prompt_definition=definition,
            overwrite=False,
        )
        # Same shape stored as a recipe: it is found only through its authored
        # snapshot in the text columns, which here mention none of the terms.
        recipe_id, _, _ = prompts_db.add_prompt(
            name="Plain Title Two",
            author="tester",
            details=None,
            prompt_format="structured",
            prompt_schema_version=1,
            prompt_definition=definition,
            overwrite=False,
        )
        with prompts_db.transaction() as conn:
            conn.execute(
                "UPDATE Prompts SET prompt_definition_json = ?, version = version + 1 WHERE id = ?",
                (json.dumps({**definition, "schema_version": 2}), recipe_id),
            )
        stored = {
            int(row["id"]): row["prompt_definition_json"]
            for row in prompts_db.execute_query("SELECT id, prompt_definition_json FROM Prompts").fetchall()
        }
        assert set(stored) == {int(v1_id), int(recipe_id)}

        def python_rule(term: str) -> set[int]:
            return {
                prompt_id
                for prompt_id, definition_json in stored.items()
                if term.lower() in build_structured_prompt_searchable_text(definition_json).lower()
            }

        for term in (
            "Topicvarname",
            "topicvarlabel",
            "TOPICVARDESCRIPTION",
            "Enabledblockname",
            "enabledblockcontent",
            "Vardefaulttoken",
            "Disabledblockname",
            "Disabledblockcontent",
        ):
            page, total = prompts_db.search_prompts(term)
            found = {int(item["id"]) for item in page}
            assert found == python_rule(term), term
            assert total == len(found), term

        # And spelled out, so the intent survives a change to the Python rule:
        page, _ = prompts_db.search_prompts("Topicvarname")
        assert [int(item["id"]) for item in page] == [int(v1_id)]
        for unsearchable in ("Vardefaulttoken", "Disabledblockcontent", "Disabledblockname"):
            assert prompts_db.search_prompts(unsearchable) == ([], 0), unsearchable

    def test_fts_token_prefix_matches_non_adjacent_and_prefixes(self, prompts_db, monkeypatch) -> None:
        monkeypatch.delenv("TEST_MODE", raising=False)
        pid, _, _ = prompts_db.add_prompt(
            name="Summarize any python script",
            author="tester",
            details="A complete developer guide",
            keywords=["python-guide"],
            overwrite=False,
        )
        # Multi-word non-adjacent query matches via FTS5 token prefix.
        rows, total = prompts_db.search_prompts("summarize python", search_fields=["name", "details"])
        assert total == 1
        assert [int(r["id"]) for r in rows] == [int(pid)]

        # Partial-word prefix query matches via FTS5 token prefix.
        rows, total = prompts_db.search_prompts("guid", search_fields=["name", "details"])
        assert total == 1
        assert [int(r["id"]) for r in rows] == [int(pid)]

        # Punctuation-only query returns empty cleanly without FTS syntax error.
        assert prompts_db.search_prompts("--- !!!", search_fields=["name", "details"]) == ([], 0)

    def test_unicode_case_insensitive_search_in_listing_mode(self, prompts_db, monkeypatch) -> None:
        monkeypatch.setenv("TEST_MODE", "1")
        pid, _, _ = prompts_db.add_prompt(
            name="Café Éclair Guide",
            author="tester",
            details="Résumé notes",
            overwrite=False,
        )
        for query in ("éclair", "ÉCLAIR", "café", "CAFÉ"):
            rows, total = prompts_db.search_prompts(query)
            assert total == 1, query
            assert [int(r["id"]) for r in rows] == [int(pid)], query


# =========================================================================
# Stage 3 — Chat analytics GROUP BY
# =========================================================================

_ALLOWED_STATES = ("in-progress", "resolved", "backlog", "non-viable")
_ANALYTICS_START = datetime(2026, 3, 1, tzinfo=timezone.utc)
_ANALYTICS_END = datetime(2026, 3, 28, 23, 59, 59, tzinfo=timezone.utc)


def _reference_bucketing(
    rows: list[dict[str, Any]],
    start_dt: datetime,
    end_dt: datetime,
    granularity: str,
) -> dict[tuple[str, str | None, str], int]:
    """The endpoint's old Python bucketing, kept verbatim as the reference.

    Keys are ``(bucket_date.isoformat(), topic_label, state)``.
    """
    buckets: dict[tuple[str, str | None, str], int] = {}
    for row in rows:
        raw_lm = str(row.get("last_modified") or "").strip()
        if raw_lm.endswith("Z"):
            raw_lm = raw_lm[:-1] + "+00:00"
        raw_ca = str(row.get("created_at") or "").strip()
        if raw_ca.endswith("Z"):
            raw_ca = raw_ca[:-1] + "+00:00"
        dt = None
        for candidate in (raw_lm, raw_ca):
            try:
                parsed = datetime.fromisoformat(candidate)
            except ValueError:
                continue
            dt = parsed.replace(tzinfo=timezone.utc) if parsed.tzinfo is None else parsed.astimezone(timezone.utc)
            break
        if not dt:
            continue
        if dt < start_dt or dt > end_dt:
            continue
        bucket_date = (dt - timedelta(days=dt.weekday())).date() if granularity == "week" else dt.date()
        state_val = row.get("state") or "in-progress"
        topic_val = row.get("topic_label")
        key = (bucket_date.isoformat(), topic_val, state_val)
        buckets[key] = buckets.get(key, 0) + 1
    return buckets


class TestStage3ChatAnalyticsGroupBy:
    @pytest.fixture
    def chacha_db(self, tmp_path):
        db = CharactersRAGDB(
            db_path=str(tmp_path / "stage3_chacha.db"),
            client_id="1",
            owner_user_id="1",
        )
        try:
            yield db
        finally:
            db.close_all_connections()

    @staticmethod
    def _seed_randomized(db: CharactersRAGDB, seed: int = 20261006) -> None:
        rng = random.Random(seed)
        character_id = db.add_character_card(
            {
                "name": "Stage 3 Character",
                "description": "desc",
                "personality": "helpful",
                "system_prompt": "You are helpful.",
                "client_id": db.client_id,
            }
        )
        ids = [
            db.add_conversation(
                {
                    "character_id": character_id,
                    "title": f"Conv {i:03d}",
                    "state": rng.choice(_ALLOWED_STATES),
                    "topic_label": rng.choice([None, "alpha", "beta", "gamma"]),
                }
            )
            for i in range(80)
        ]
        conn = db.get_connection()
        formats = ["{iso}", "{iso}", "{space}", "{offset}", "{zulu}"]
        for index, conversation_id in enumerate(ids):
            if index % 8 == 0:  # strictly outside the range on both ends
                base = _ANALYTICS_END + timedelta(days=rng.randint(1, 30)) if index % 16 == 0 else _ANALYTICS_START - timedelta(days=rng.randint(1, 30))
            elif index % 8 == 1:  # boundary-inclusive instants
                base = _ANALYTICS_START if index % 2 else _ANALYTICS_END
            else:
                base = _ANALYTICS_START + timedelta(seconds=rng.randint(0, int((_ANALYTICS_END - _ANALYTICS_START).total_seconds())))
            fmt = formats[index % len(formats)]
            if fmt == "{space}":
                last_modified = base.strftime("%Y-%m-%d %H:%M:%S")
            elif fmt == "{offset}":
                last_modified = base.astimezone(timezone(timedelta(hours=5, minutes=30))).isoformat()
            elif fmt == "{zulu}":
                last_modified = base.strftime("%Y-%m-%dT%H:%M:%SZ")
            else:
                last_modified = base.isoformat()
            # A few rows exercise the created_at fallback (empty last_modified).
            value = "" if index % 17 == 0 else last_modified
            conn.execute(
                "UPDATE conversations SET last_modified = ? WHERE id = ?",
                (value, conversation_id),
            )
        conn.commit()

    def test_groupby_matches_reference_python_impl(self, chacha_db) -> None:
        self._seed_randomized(chacha_db)
        rows = chacha_db.search_conversations(None, client_id="1")
        assert rows, "fixture must seed conversations"

        for granularity in ("day", "week"):
            grouped = chacha_db.conversation_store.count_conversations_grouped(
                client_id="1",
                start_date=_ANALYTICS_START.isoformat(),
                end_date=_ANALYTICS_END.isoformat(),
                group_expr=granularity,
            )
            got = {
                (row["bucket_date"], row["topic_label"], row["state"]): int(row["cnt"])
                for row in grouped
            }
            expected = _reference_bucketing(rows, _ANALYTICS_START, _ANALYTICS_END, granularity)
            assert got == expected, f"granularity={granularity}"

    def test_analytics_endpoint_never_loads_rows(self, chacha_db, monkeypatch) -> None:
        from threading import get_ident

        self._seed_randomized(chacha_db)
        loop_thread = get_ident()
        execute = chacha_db.execute_query
        work: list[str] = []
        query_threads: list[int] = []

        def traced_execute(*args, **kwargs):
            # SQLite connections and their trace callbacks are thread-local.
            query_threads.append(get_ident())
            with count_statements(chacha_db.get_connection()) as counter:
                result = execute(*args, **kwargs)
            work.extend(_work_statements(counter))
            return result

        with monkeypatch.context() as patch:
            patch.setattr(chacha_db, "execute_query", traced_execute)
            response = asyncio.run(
                get_chat_analytics(
                    start_date=_ANALYTICS_START.isoformat(),
                    end_date=_ANALYTICS_END.isoformat(),
                    bucket_granularity="day",
                    limit=1000,
                    offset=0,
                    db=chacha_db,
                    current_user=SimpleNamespace(id=1),
                )
            )

        assert work, "expected the grouped aggregate query to execute"
        assert loop_thread not in query_threads
        for statement in work:
            assert "SELECT c.*" not in statement, statement
            assert not statement.lstrip().upper().startswith("SELECT * FROM CONVERSATIONS"), statement
            if "FROM conversations" in statement:
                assert "GROUP BY" in statement.upper(), statement

        # Response parity: bucket counts sum to the reference in-range total.
        rows = chacha_db.search_conversations(None, client_id="1")
        reference = _reference_bucketing(rows, _ANALYTICS_START, _ANALYTICS_END, "day")
        assert sum(bucket.count for bucket in response.buckets) == sum(reference.values())
        assert response.pagination.total == len(reference)


# =========================================================================
# Stage 4 — Keyword autocomplete + prompt keyword listing
# =========================================================================


class TestStage4KeywordAutocomplete:
    @pytest.fixture
    def media_db(self):
        db = MediaDatabase(db_path=":memory:", client_id="stage4_kw_client")
        try:
            yield db
        finally:
            db.close_connection()

    @pytest.fixture
    def prompts_db(self, tmp_path):
        db = PromptsDatabase(db_path=str(tmp_path / "stage4_prompts.db"), client_id="stage4_client")
        try:
            yield db
        finally:
            db.close_connection()

    @staticmethod
    def _seed_media_keywords(db: MediaDatabase, filler: int) -> None:
        for i in range(filler):
            db.add_keyword(f"filler{i:04d}")
        for keyword in ("graph-theory", "graphics", "graphite", "photograph", "paragraph"):
            db.add_keyword(keyword)

    def test_autocomplete_bounded_query(self, media_db) -> None:
        self._seed_media_keywords(media_db, filler=300)
        conn = media_db.get_connection()

        with count_statements(conn) as counter:
            rows = search_keywords(media_db, "graph", limit=10)

        assert 0 < len(rows) <= 10
        assert all("graph" in keyword.lower() for keyword in rows)
        keyword_selects = [
            statement
            for statement in _work_statements(counter)
            if statement.strip().upper().startswith("SELECT KEYWORD FROM KEYWORDS")
        ]
        assert len(keyword_selects) <= 2, keyword_selects
        assert all("LIMIT" in statement.upper() for statement in keyword_selects), keyword_selects

    def test_prefix_preferred_over_substring(self, media_db) -> None:
        self._seed_media_keywords(media_db, filler=5)

        rows = search_keywords(media_db, "graph", limit=10)

        assert set(rows) >= {"graph-theory", "graphics", "graphite", "photograph", "paragraph"}
        first_infix = min(rows.index("photograph"), rows.index("paragraph"))
        assert max(rows.index("graph-theory"), rows.index("graphics"), rows.index("graphite")) < first_infix

    def test_media_keywords_endpoint_uses_bounded_search(self, media_db) -> None:
        self._seed_media_keywords(media_db, filler=50)
        conn = media_db.get_connection()

        with count_statements(conn) as counter:
            payload = asyncio.run(list_media_keywords(query="graph", limit=4, db=media_db))

        assert set(payload["keywords"]) <= {"graph-theory", "graphics", "graphite", "photograph", "paragraph"}
        assert len(payload["keywords"]) == 4
        assert payload["keywords"][0] in {"graph-theory", "graphics", "graphite"}
        # The full-table filter loop would SELECT every keyword unbounded.
        keyword_selects = [
            statement
            for statement in _work_statements(counter)
            if statement.strip().upper().startswith("SELECT KEYWORD FROM KEYWORDS")
        ]
        assert keyword_selects, "expected a bounded keyword query"
        assert all("LIMIT" in statement.upper() for statement in keyword_selects), keyword_selects

    def test_prompt_keyword_listing_paginates_in_sql(self, prompts_db) -> None:
        for i in range(12):
            prompts_db.add_keyword(f"tag{i:02d}")
        conn = prompts_db.get_connection()
        full = prompts_db.fetch_all_keywords(include_deleted=False)
        assert len(full) == 12

        with count_statements(conn) as counter:
            middle = prompts_db.fetch_all_keywords(include_deleted=False, limit=5, offset=5)
        assert middle == full[5:10]
        selects = [
            statement
            for statement in _work_statements(counter)
            if statement.strip().upper().startswith("SELECT KEYWORD FROM PROMPTKEYWORDSTABLE")
        ]
        assert len(selects) == 1, selects
        assert "LIMIT" in selects[0].upper(), selects

    def test_prompt_keywords_endpoint_paginates(self, prompts_db) -> None:
        for i in range(9):
            prompts_db.add_keyword(f"tag{i:02d}")

        page = asyncio.run(list_all_keywords(db=prompts_db, limit=4, offset=4))

        full = prompts_db.fetch_all_keywords(include_deleted=False)
        assert page == [k.lower() for k in full[4:8]]

    def test_reader_with_only_the_legacy_keyword_list_still_works(self) -> None:
        """A reader that lists keywords but has no ``search_keywords`` is filtered, not rejected."""
        from types import SimpleNamespace

        reader = SimpleNamespace(fetch_all_keywords=lambda: ["alpha", "almanac", "beta", "Beta-2"])

        assert search_keywords(reader, "al", limit=100) == ["alpha", "almanac"]
        assert search_keywords(reader, "BETA", limit=1) == ["beta"]
        assert search_keywords(reader, "", limit=2) == ["alpha", "almanac"]

        prefix_reader = SimpleNamespace(
            fetch_all_keywords=lambda: ["photograph", "graph-theory", "paragraph", "graphics"]
        )
        assert search_keywords(prefix_reader, "graph", limit=4) == [
            "graph-theory",
            "graphics",
            "photograph",
            "paragraph",
        ]

    def test_keyword_endpoint_serves_a_reader_with_only_the_legacy_keyword_list(self) -> None:
        from types import SimpleNamespace

        payload = asyncio.run(
            list_media_keywords(
                query="al", limit=100, db=SimpleNamespace(fetch_all_keywords=lambda: ["alpha", "almanac", "gamma"])
            )
        )

        assert payload == {"keywords": ["alpha", "almanac"]}
