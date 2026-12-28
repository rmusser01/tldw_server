"""Study pack creation must reserve new deck names even across concurrent writes."""

from concurrent.futures import ThreadPoolExecutor
from threading import Barrier
from types import SimpleNamespace
from typing import Any

import pytest

from tldw_Server_API.app.core.DB_Management.chacha.operation_scope import chacha_operation
from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB
from tldw_Server_API.app.core.StudyPacks.generation_service import StudyPackGenerationService
from tldw_Server_API.app.core.StudyPacks.study_pack_schemas import StudyPackCreateJobRequest, StudyPackSourceSelection
from tldw_Server_API.app.core.StudyPacks.types import (
    StudyCitationDraft,
    StudyPackCardDraft,
    StudyPackCreationResult,
    StudyPackGenerationResult,
    StudySourceBundle,
    StudySourceBundleItem,
)
from tldw_Server_API.tests.StudyPacks.test_study_pack_response_timestamps import pack_api as pack_api

pytestmark = pytest.mark.integration
TITLE = "Zoology"


def _create(db: CharactersRAGDB, note: str, *, job: bool = False) -> StudyPackCreationResult:
    """Persist a validated one-card result using the same transaction as generation."""
    service = StudyPackGenerationService(note_db=db, media_db=SimpleNamespace(), provider="openai", model="test")
    source = StudyPackSourceSelection(source_type="note", source_id=note)
    request = StudyPackCreateJobRequest(title=TITLE, source_items=[source])
    item = StudySourceBundleItem("note", note, "Bats", "Bats fly.", {"note_id": note})
    citation = StudyCitationDraft(
        source_type="note", source_id=note, citation_text=item.evidence_text, locator=item.locator
    )
    card = StudyPackCardDraft(front="What flies?", back="Bats", citations=[citation])
    return service._persist_generated_cards(
        request=request,
        bundle=StudySourceBundle(items=[item]),
        generated=StudyPackGenerationResult(cards=[card]),
        regenerate_from_pack_id=None,
        expected_regenerate_version=None,
        inside_job_transaction=job,
    )


def test_allocation_beyond_ten_thousand_uses_index(pack_api, monkeypatch: pytest.MonkeyPatch) -> None:
    db, _, _, kind = pack_api
    with chacha_operation(independent=True):
        note = db.add_note(title="Bats", content="Bats fly.")
        with db.transaction() as conn:
            conn.execute(
                "WITH RECURSIVE n(i) AS (SELECT 1 UNION ALL SELECT i+1 FROM n WHERE i<10000) "
                "INSERT INTO decks(name, client_id) SELECT 'Biology ' || i, '2' FROM n"
            )
        db.flashcard_store.add_deck(TITLE)
        deleted = db.flashcard_store.add_deck(f"{TITLE} (2)")
        db.flashcard_store.soft_delete_deck_by_id(deleted)
        reads = []
        execute = db.execute_query

        def trace(query: str, params: Any = None, **kwargs: Any) -> Any:
            if "from decks" in query.lower():
                reads.append((query, params))
            return execute(query, params, **kwargs)

        monkeypatch.setattr(db, "execute_query", trace)
        result = _create(db, note)
        assert result.deck_name == f"{TITLE} (3)"
        assert [params[0] for _, params in reads] == [TITLE, f"{TITLE} (2)", f"{TITLE} (3)"]
        for sql, params in reads:
            prefix = "EXPLAIN " if kind == "postgres" else "EXPLAIN QUERY PLAN "
            plan = execute(prefix + sql, params, read_only=True).fetchall()
            details = " ".join(str(dict(row)) for row in plan).lower()
            assert "index" in details and "name" in details


def test_concurrent_allocations_advance_past_contested_name(pack_api, monkeypatch: pytest.MonkeyPatch) -> None:
    db, *_ = pack_api
    with chacha_operation(independent=True):
        note = db.add_note(title="Bats", content="Bats fly.")
    store = db.flashcard_store
    lookup = store.get_deck_by_name
    barrier = Barrier(2)
    reads = []

    def synchronize(name: str, **kwargs: Any) -> dict[str, Any] | None:
        result = lookup(name, **kwargs)
        reads.append(name)
        if name == TITLE and result is None:
            barrier.wait(timeout=10)
        return result

    def create() -> StudyPackCreationResult:
        with chacha_operation(independent=True):
            return _create(db, note)

    monkeypatch.setattr(store, "get_deck_by_name", synchronize)
    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = [pool.submit(create) for _ in range(2)]
        first, second = [future.result(timeout=30) for future in futures]
    assert {first.deck_name, second.deck_name} == {TITLE, f"{TITLE} (2)"}
    assert first.deck_id != second.deck_id
    with chacha_operation(independent=True):
        for result in (first, second):
            assert store.get_study_pack(result.pack_id)["deck_id"] == result.deck_id
    assert reads == [TITLE, TITLE, f"{TITLE} (2)"]


def test_job_savepoint_does_not_restore_a_racing_tombstone(pack_api, monkeypatch: pytest.MonkeyPatch) -> None:
    db, *_ = pack_api
    store = db.flashcard_store
    lookup = store.get_deck_by_name
    with chacha_operation(independent=True), db.transaction():
        note = db.add_note(title="Bats", content="Bats fly.")
        tombstone = store.add_deck(TITLE)
        store.soft_delete_deck_by_id(tombstone)
        original = lookup(TITLE, include_deleted=True)

        # Simulate a stale negative read just before the other writer commits.
        def miss_once(name: str, **kwargs: Any) -> dict[str, Any] | None:
            monkeypatch.setattr(store, "get_deck_by_name", lookup)
            return None

        monkeypatch.setattr(store, "get_deck_by_name", miss_once)
        created = _create(db, note, job=True)
        assert created.deck_name == f"{TITLE} (2)"
        assert created.deck_id != tombstone
        assert lookup(TITLE, include_deleted=True) == original
