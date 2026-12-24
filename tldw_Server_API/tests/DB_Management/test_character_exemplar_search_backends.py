"""Real exemplar search keeps optional filters typed and search results intact."""

from typing import Any

import pytest

from tldw_Server_API.app.core.Character_Chat.modules import persona_exemplar_embeddings
from tldw_Server_API.app.core.DB_Management.backends.factory import DatabaseBackendFactory
from tldw_Server_API.app.core.DB_Management.chacha.operation_scope import chacha_operation
from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import (
    CharactersRAGDB,
    CharactersRAGDBError,
)

pytestmark = pytest.mark.integration


@pytest.fixture(params=["sqlite", pytest.param("postgres", marks=pytest.mark.postgres)])
def exemplar_db(request, tmp_path):
    backend = None
    if request.param == "postgres":
        backend = DatabaseBackendFactory.create_backend(request.getfixturevalue("pg_database_config"))
    db = CharactersRAGDB(tmp_path / "exemplars.db", client_id="1", backend=backend)
    try:
        yield db
    finally:
        db.close_all_connections()
        if backend is not None:
            backend.get_pool().close_all()


@pytest.mark.parametrize("filters", [{}, {"emotion": "other"}, {"scenario": "other"}, {"emotion": "other", "scenario": "other"}, {"emotion": "", "scenario": ""}], ids=["absent", "emotion-only", "scenario-only", "both", "empty"])
@pytest.mark.parametrize("query", [None, "Citrine"], ids=["browse", "text-search"])
def test_owned_search_optional_filters_return_matching_exemplar(exemplar_db, filters, query):
    character = exemplar_db.add_character_card({"name": "Search owner"})
    item = exemplar_db.add_character_exemplar(character, {"text": "Citrine archive", "emotion": "other", "scenario": "other"})
    rows, total = exemplar_db.search_character_exemplars(character, query=query, **filters)
    assert total == 1
    assert [row["id"] for row in rows] == [item["id"]]


def test_search_filters_deleted_rows_and_preserves_total_before_pagination(exemplar_db):
    character = exemplar_db.add_character_card({"name": "Paged search owner"})
    one = exemplar_db.add_character_exemplar(character, {"text": "Citrine first", "rhetorical": ["metaphor"]})
    two = exemplar_db.add_character_exemplar(character, {"text": "Citrine second", "rhetorical": ["metaphor"]})
    removed = exemplar_db.add_character_exemplar(character, {"text": "Citrine removed", "rhetorical": ["metaphor"]})
    assert exemplar_db.soft_delete_character_exemplar(character, removed["id"])
    rows, total = exemplar_db.search_character_exemplars(character, query="Citrine", rhetorical=["metaphor"], limit=1, offset=1)
    assert total == 2
    assert len(rows) == 1 and rows[0]["id"] in {one["id"], two["id"]}
    assert exemplar_db.search_character_exemplars(character, query="NoMatchingWord") == ([], 0)


@pytest.mark.parametrize(
    "query",
    [
        "media: Rowan Observatory",
        "Booking starts at 18:00.",
        'Mira said "Cedar Ridge".',
        "Mira's archive (ORBIT-742)",
        "Citrine & cedar | quartz ! amber",
    ],
)
def test_exemplar_search_treats_source_prose_as_literal_text(exemplar_db, query):
    character = exemplar_db.add_character_card({"name": "Prose owner"})
    matching = exemplar_db.add_character_exemplar(character, {"text": query})
    exemplar_db.add_character_exemplar(character, {"text": "Unrelated ocean diary"})

    rows, total = exemplar_db.search_character_exemplars(character, query=query)

    assert total == 1
    assert [row["id"] for row in rows] == [matching["id"]]
    assert exemplar_db.get_character_card_by_id(character)["name"] == "Prose owner"


@pytest.mark.parametrize("query", ["::: !!! ()", "the and of"])
def test_exemplar_search_without_searchable_words_keeps_connection_usable(
    exemplar_db, query
):
    character = exemplar_db.add_character_card({"name": "Empty query owner"})
    exemplar_db.add_character_exemplar(character, {"text": "Citrine archive"})

    assert exemplar_db.search_character_exemplars(character, query=query) == ([], 0)
    assert exemplar_db.get_character_card_by_id(character)["name"] == "Empty query owner"


@pytest.mark.parametrize("pending_write", [False, True], ids=["idle", "pending-write"])
def test_failed_exemplar_read_preserves_connection_and_caller_transaction(
    exemplar_db, monkeypatch, pending_write
):
    character = exemplar_db.add_character_card({"name": "Recovery owner"})
    item = exemplar_db.add_character_exemplar(character, {"text": "Citrine archive"})
    connection = exemplar_db.get_connection()
    connection.commit()
    if pending_write:
        # Deliberately leave caller-owned work uncommitted around the lookup.
        # SQLite connections are otherwise in autocommit mode.
        connection.execute("BEGIN")
        exemplar_db.execute_query(
            "UPDATE character_cards SET description = ? WHERE id = ?",
            ("pending caller write", character),
        )

    original = exemplar_db.execute_query
    fail_next_search = True

    def fail_search_once(*args: Any, **kwargs: Any) -> Any:
        """Fail one real database operation without depending on generated SQL."""
        nonlocal fail_next_search
        if fail_next_search:
            fail_next_search = False
            return original("SELECT missing_uat296_lookup_column")
        return original(*args, **kwargs)

    monkeypatch.setattr(exemplar_db, "execute_query", fail_search_once)
    with pytest.raises(CharactersRAGDBError):
        exemplar_db.search_character_exemplars(character, query="Citrine")

    assert [row["id"] for row in exemplar_db.list_character_exemplars(character)] == [
        item["id"]
    ]
    if pending_write:
        assert exemplar_db.get_character_card_by_id(character)["description"] == (
            "pending caller write"
        )
    connection.rollback()
    assert exemplar_db.get_character_card_by_id(character)["description"] != (
        "pending caller write"
    )


@pytest.mark.parametrize("failed_lookup", [False, True], ids=["success", "failure"])
def test_exemplar_lookup_preserves_owned_outer_rollback(
    exemplar_db, monkeypatch, failed_lookup
):
    character = exemplar_db.add_character_card({"name": "Managed transaction owner"})
    exemplar_db.add_character_exemplar(character, {"text": "Citrine archive"})
    exemplar_db.close_connection()

    class CallerRollback(Exception):
        pass

    with pytest.raises(CallerRollback):
        with chacha_operation(independent=True), exemplar_db.transaction():
            # A managed transaction may not yet have sent BEGIN to PostgreSQL.
            if failed_lookup:
                original = exemplar_db.execute_query

                def fail_search(*args: Any, **kwargs: Any) -> Any:
                    """Cause a real statement failure inside the search savepoint."""
                    return original("SELECT missing_uat296_lookup_column")

                with monkeypatch.context() as patch:
                    patch.setattr(exemplar_db, "execute_query", fail_search)
                    with pytest.raises(CharactersRAGDBError):
                        exemplar_db.search_character_exemplars(character, query="Citrine")
            else:
                assert exemplar_db.search_character_exemplars(character, query="Citrine")[1] == 1

            connection = exemplar_db.get_connection()
            if exemplar_db.backend_type.value == "postgresql":
                assert connection._connection.info.transaction_status.name == "INTRANS"
            else:
                assert connection.in_transaction
            exemplar_db.execute_query(
                "UPDATE character_cards SET description = ? WHERE id = ?",
                ("uncommitted managed write", character),
            )
            assert exemplar_db.search_character_exemplars(character, query="Citrine")[1] == 1
            assert exemplar_db.get_character_card_by_id(character)["description"] == (
                "uncommitted managed write"
            )
            raise CallerRollback

    with chacha_operation(independent=True):
        assert exemplar_db.get_character_card_by_id(character)["description"] != (
            "uncommitted managed write"
        )


@pytest.mark.asyncio
async def test_batch_create_rolls_back_duplicate_and_retries(exemplar_db, monkeypatch):
    """Run the batch transaction contract against both supported stores."""
    from fastapi import HTTPException

    from tldw_Server_API.app.api.v1.endpoints import characters_endpoint as endpoint
    from tldw_Server_API.app.api.v1.schemas.character_schemas import CharacterExemplarIn

    character = exemplar_db.add_character_card({"name": "Atomic batch owner"})
    payload = [CharacterExemplarIn(text=text) for text in ("One", "Two", "Three")]
    observed = []
    monkeypatch.setattr(
        persona_exemplar_embeddings, "upsert_character_exemplar_embeddings",
        lambda **kwargs: observed.append(kwargs["exemplars"]),
    )
    with monkeypatch.context() as patch:
        duplicate_id = exemplar_db._generate_uuid()
        patch.setattr(exemplar_db, "_generate_uuid", lambda: duplicate_id)
        with pytest.raises(HTTPException) as failure:
            await endpoint.create_character_exemplars_endpoint(character, payload, exemplar_db)
    assert failure.value.status_code == 409
    assert exemplar_db.list_character_exemplars(character) == []
    assert observed == []

    result = await endpoint.create_character_exemplars_endpoint(character, payload, exemplar_db)
    persisted = exemplar_db.list_character_exemplars(character)
    assert sorted(row["id"] for row in persisted) == sorted(item.id for item in result)
    assert [[row["text"] for row in batch] for batch in observed] == [["One", "Two", "Three"]]


@pytest.mark.parametrize("query", ["Citrine", None])
def test_lexical_pages_break_equal_rank_and_time_ties_by_id(exemplar_db, monkeypatch, query):
    character = exemplar_db.add_character_card({"name": "Equal rank and time"})
    monkeypatch.setattr(exemplar_db, "_get_current_utc_timestamp_iso", lambda: "2026-01-01T00:00:00Z")
    ids = [f"00000000-0000-4000-8000-{i:012d}" for i in (3, 1, 2)]
    for item_id in ids:
        exemplar_db.add_character_exemplar(character, {"id": item_id, "text": "Citrine"})
    page_ids = []
    for offset in range(3):
        page, total = exemplar_db.search_character_exemplars(character, query=query, limit=1, offset=offset)
        assert total == 3
        page_ids.append(page[0]["id"])
    assert page_ids == sorted(ids)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("filters", "eligible_supplements"),
    [
        ({}, ["emotion", "scenario", "rhetorical", "eligible"]),
        ({"emotion": "happy"}, ["scenario", "rhetorical", "eligible"]),
        ({"scenario": "debate"}, ["emotion", "rhetorical", "eligible"]),
        ({"rhetorical": ["opener", "metaphor"]}, ["emotion", "scenario", "eligible"]),
        ({"emotion": "happy", "scenario": "debate"}, ["rhetorical", "eligible"]),
        ({"emotion": "happy", "rhetorical": ["opener", "metaphor"]}, ["scenario", "eligible"]),
        ({"scenario": "debate", "rhetorical": ["opener", "metaphor"]}, ["emotion", "eligible"]),
        ({"emotion": "happy", "scenario": "debate", "rhetorical": ["opener", "metaphor"]}, ["eligible"]),
    ],
    ids=["none", "emotion", "scenario", "rhetoric", "emotion-scenario", "emotion-rhetoric", "scenario-rhetoric", "all"],
)
async def test_hybrid_pages_rank_only_filter_eligible_exemplars(
    exemplar_db: CharactersRAGDB, monkeypatch: pytest.MonkeyPatch, filters: dict, eligible_supplements: list[str]
) -> None:
    """An otherwise highest-scoring mismatch cannot displace eligible semantic or lexical hits."""
    from tldw_Server_API.app.api.v1.endpoints import characters_endpoint as endpoint
    from tldw_Server_API.app.api.v1.schemas.character_schemas import CharacterExemplarSearchRequest

    character = exemplar_db.add_character_card({"name": "Hybrid owner"})
    matching = {"emotion": "happy", "scenario": "debate", "rhetorical": ["opener", "metaphor"]}
    overrides = {
        "lexical": {"text": "Citrine archive"},
        "eligible": {},
        "emotion": {"emotion": "angry"},
        "scenario": {"scenario": "small_talk"},
        "rhetorical": {"rhetorical": ["opener"]},
    }
    ids = {
        name: exemplar_db.add_character_exemplar(character, {"text": name, **matching, **fields})["id"]
        for name, fields in overrides.items()
    }
    expected_ids = [ids[name] for name in [*eligible_supplements, "lexical"]]
    if len(filters) == 3:
        # Recent ineligible rows would fill an unfiltered two-row supplemental pool.
        monkeypatch.setattr(persona_exemplar_embeddings, "HYBRID_CANDIDATE_CAP", 2)
    scores = {
        ids[name]: score
        for name, score in (("emotion", 1.0), ("scenario", 0.99), ("rhetorical", 0.98), ("eligible", 0.97))
    }
    observed = set()

    def score(_query: str, candidates: list[dict], **kwargs: Any) -> dict[str, float]:
        observed.update(row["id"] for row in candidates)
        return {row["id"]: scores.get(row["id"], 0.0) for row in candidates}

    monkeypatch.setattr(persona_exemplar_embeddings, "score_exemplars_with_embeddings", score)
    request = CharacterExemplarSearchRequest(query="Citrine", filter=filters, limit=1, use_embedding_scores=True)
    for offset in range(len(expected_ids) + 1):
        page = await endpoint.search_character_exemplars_endpoint(
            request.model_copy(update={"offset": offset}), character, exemplar_db
        )
        assert page.total == len(expected_ids)
        assert [row.id for row in page.items] == expected_ids[offset : offset + 1]
        assert page.pagination.has_more == (offset + 1 < len(expected_ids))
    assert observed == set(expected_ids)

    monkeypatch.setattr(
        persona_exemplar_embeddings, "score_exemplars_with_embeddings", lambda *args, **kwargs: {}
    )
    for offset in (0, 1):
        page_request = request.model_copy(update={"offset": offset})
        hybrid = await endpoint.search_character_exemplars_endpoint(page_request, character, exemplar_db)
        lexical = await endpoint.search_character_exemplars_endpoint(
            page_request.model_copy(update={"use_embedding_scores": False}), character, exemplar_db
        )
        assert hybrid == lexical
        assert hybrid.total == 1


@pytest.mark.parametrize("query", [None, "Citrine"])
def test_rhetorical_pages_match_all_terms_before_count_and_offset(exemplar_db, monkeypatch, query):
    """All requested terms must match, including when a tie spans multiple pages."""
    character = exemplar_db.add_character_card({"name": "Rhetorical paging"})
    monkeypatch.setattr(exemplar_db, "_get_current_utc_timestamp_iso", lambda: "2026-01-01T00:00:00Z")
    tags = {
        "d": ["Écho", "Opener", "extra"],
        "c": ["opener", "opener"],
        "b": ["OPENER", "écho"],
        "a": [],
    }
    for item_id, values in tags.items():
        exemplar_db.add_character_exemplar(character, {"id": item_id, "text": "Citrine", "rhetorical": values})

    for requested in ([], [" ", ""], ["Opener"], [" opener ", "ÉCHO", "opener"], ["missing"]):
        required = {term.strip().lower() for term in requested if term.strip()}
        expected = sorted(key for key, values in tags.items() if required <= {v.lower() for v in values})
        for offset in range(len(expected) + 2):
            rows, total = exemplar_db.search_character_exemplars(
                character, query=query, rhetorical=requested, limit=1, offset=offset
            )
            assert total == len(expected)
            assert [row["id"] for row in rows] == expected[offset : offset + 1]
            if rows:
                assert rows[0]["rhetorical"] == tags[rows[0]["id"]]


def test_exemplar_page_fetches_only_requested_full_rows(exemplar_db, monkeypatch):
    """A strong early lexical hit outranks later matches without transferring the pool."""
    character = exemplar_db.add_character_card({"name": "Bounded exemplar read"})
    with exemplar_db.transaction():
        best = exemplar_db.add_character_exemplar(character, {"text": "Citrine " * 10, "rhetorical": ["opener"]})
        for _ in range(100):
            exemplar_db.add_character_exemplar(character, {"text": "Citrine archive", "rhetorical": ["opener"]})

    execute = exemplar_db.execute_query
    fetched = []

    class ObservedCursor:
        def __init__(self, cursor):
            self.cursor = cursor

        def fetchall(self):
            rows = self.cursor.fetchall()
            fetched.extend(row["id"] for row in map(dict, rows) if "text" in row and row["id"] is not None)
            return rows

    monkeypatch.setattr(exemplar_db, "execute_query", lambda *a, **kw: ObservedCursor(execute(*a, **kw)))
    for query in ("Citrine", None):
        for rhetorical in ([], ["OPENER"]):
            fetched.clear()
            rows, total = exemplar_db.search_character_exemplars(character, query=query, rhetorical=rhetorical, limit=1)
            assert total == 101
            assert len(rows) == 1
            if query:
                assert rows[0]["id"] == best["id"]
                score = "rank" if exemplar_db.backend_type.value == "postgresql" else "bm25_score"
                assert isinstance(rows[0][score], float)
            assert fetched == [rows[0]["id"]]


def test_exemplar_page_past_backend_integer_limit_still_reports_total(exemplar_db):
    """The public offset is nonnegative but has no 64-bit maximum."""
    character = exemplar_db.add_character_card({"name": "Large offset"})
    exemplar_db.add_character_exemplar(character, {"text": "Citrine"})
    assert exemplar_db.search_character_exemplars(character, offset=2**63) == ([], 1)
