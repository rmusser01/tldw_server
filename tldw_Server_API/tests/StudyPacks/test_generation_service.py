from __future__ import annotations

import json
from contextlib import contextmanager
from dataclasses import replace
from importlib import import_module
from types import SimpleNamespace
from typing import Any

import pytest

from tldw_Server_API.app.api.v1.schemas.study_packs import StudyPackCreateJobRequest, StudyPackSourceSelection
from tldw_Server_API.app.core.DB_Management.chacha.operation_scope import chacha_operation
from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB, CharactersRAGDBError
from tldw_Server_API.app.core.DB_Management.media_db.native_class import MediaDatabase
from tldw_Server_API.app.core.StudyPacks.chapter_browser import browse_deck_cards
from tldw_Server_API.app.core.StudyPacks.jobs import extract_study_pack_source_items
from tldw_Server_API.app.core.StudyPacks.media_sections import plan_media_sections

pytestmark = [pytest.mark.asyncio, pytest.mark.unit]


def _load_generation_modules():
    try:
        types_mod = import_module("tldw_Server_API.app.core.StudyPacks.types")
        service_mod = import_module("tldw_Server_API.app.core.StudyPacks.generation_service")
    except ModuleNotFoundError as exc:
        pytest.fail(f"Study pack generation modules are missing: {exc}")
    except ImportError as exc:
        pytest.fail(f"Study pack generation imports are not yet usable: {exc}")
    return types_mod, service_mod


@pytest.fixture
def db(tmp_path):
    chacha = CharactersRAGDB(str(tmp_path / "study-pack-generation.db"), client_id="study-pack-generation-tests")
    chacha.workspace_store.upsert_workspace("ws-1", "Workspace 1")
    try:
        yield chacha
    finally:
        chacha.close_connection()


@pytest.fixture
def study_pack_request() -> StudyPackCreateJobRequest:
    return StudyPackCreateJobRequest(
        title="TCP Fundamentals",
        workspace_id="ws-1",
        source_items=[
            StudyPackSourceSelection(source_type="note", source_id="note-1"),
            StudyPackSourceSelection(source_type="media", source_id="42"),
            StudyPackSourceSelection(source_type="message", source_id="msg-1"),
        ],
    )


@pytest.fixture
def bundle():
    types_mod, _ = _load_generation_modules()
    return types_mod.StudySourceBundle(
        items=[
            types_mod.StudySourceBundleItem(
                source_type="note",
                source_id="note-1",
                label="Slow Start Notes",
                evidence_text="Slow start doubles the congestion window each RTT.",
                locator={"note_id": "note-1"},
            ),
            types_mod.StudySourceBundleItem(
                source_type="media",
                source_id="42",
                label="Lecture 42",
                evidence_text="At 61 seconds the lecture explains exponential growth.",
                locator={"media_id": 42, "timestamp_seconds": 61},
            ),
            types_mod.StudySourceBundleItem(
                source_type="message",
                source_id="msg-1",
                label="Chat message",
                evidence_text="The message ties slow start to packet loss recovery.",
                locator={"conversation_id": "conv-1", "message_id": "msg-1"},
            ),
        ]
    )


def _build_service(db: CharactersRAGDB, monkeypatch: pytest.MonkeyPatch, responses: list[str]):
    _, service_mod = _load_generation_modules()
    service = service_mod.StudyPackGenerationService(
        note_db=db,
        media_db=SimpleNamespace(),
        provider="openai",
        model="gpt-test",
    )

    calls: list[dict[str, Any]] = []

    async def fake_call_generation_model(**kwargs: Any) -> str:
        calls.append(kwargs)
        if not responses:
            raise AssertionError("No fake study-pack generation response remaining")
        return responses.pop(0)

    monkeypatch.setattr(service, "_call_generation_model", fake_call_generation_model)
    return service, calls


def _valid_generation_payload(*, source_id: str = "note-1", source_type: str = "note") -> str:
    return (
        '{"cards":[{"front":"What is TCP slow start?","back":"It doubles the congestion window each RTT.",'
        '"citations":[{"source_type":"'
        + source_type
        + '","source_id":"'
        + source_id
        + '","citation_text":"Slow start doubles the congestion window each RTT."}]}]}'
    )


def _generation_result(types_mod: Any):
    return types_mod.StudyPackGenerationResult(
        cards=[
            types_mod.StudyPackCardDraft(
                front="What is TCP slow start?",
                back="It doubles the congestion window each RTT.",
                citations=[
                    types_mod.StudyCitationDraft(
                        source_type="note",
                        source_id="note-1",
                        citation_text="Slow start doubles the congestion window each RTT.",
                        locator={"note_id": "note-1"},
                    )
                ],
            )
        ]
    )


async def test_generate_validated_cards_rejects_uncited_cards(
    db: CharactersRAGDB,
    bundle: Any,
    study_pack_request: StudyPackCreateJobRequest,
    monkeypatch: pytest.MonkeyPatch,
):
    _, service_mod = _load_generation_modules()
    service, _ = _build_service(
        db,
        monkeypatch,
        [
            '{"cards":[{"front":"What is TCP slow start?","back":"It doubles the congestion window each RTT.","citations":[]}]}',
            '{"cards":[{"front":"What is TCP slow start?","back":"It doubles the congestion window each RTT.","citations":[]}]}',
        ],
    )

    with pytest.raises(service_mod.StudyPackValidationError, match="citation"):
        await service.generate_validated_cards(bundle, study_pack_request)


async def test_generate_validated_cards_rejects_citations_outside_source_bundle(
    db: CharactersRAGDB,
    bundle: Any,
    study_pack_request: StudyPackCreateJobRequest,
    monkeypatch: pytest.MonkeyPatch,
):
    _, service_mod = _load_generation_modules()
    service, _ = _build_service(
        db,
        monkeypatch,
        [
          _valid_generation_payload(source_id="note-does-not-exist"),
          _valid_generation_payload(source_id="note-does-not-exist"),
        ],
    )

    with pytest.raises(service_mod.StudyPackValidationError, match="source bundle"):
        await service.generate_validated_cards(bundle, study_pack_request)


async def test_generate_validated_cards_repairs_malformed_output_exactly_once(
    db: CharactersRAGDB,
    bundle: Any,
    study_pack_request: StudyPackCreateJobRequest,
    monkeypatch: pytest.MonkeyPatch,
):
    service, calls = _build_service(
        db,
        monkeypatch,
        [
            '```json\n{"cards":[{"front":"What is TCP slow start?","back":"It doubles the congestion window each RTT.","citations":[{"source_type":"note","source_id":"note-1","citation_text":"Slow start doubles the congestion window each RTT."}]}\n```',
            _valid_generation_payload(),
            '{"supported":[true]}',
        ],
    )

    result = await service.generate_validated_cards(bundle, study_pack_request)

    assert len(calls) == 3  # nosec B101
    assert result.cards[0].front  # nosec B101
    assert result.cards[0].back  # nosec B101
    assert result.cards[0].citations[0].source_id in {"note-1", "42", "msg-1"}  # nosec B101


@pytest.mark.parametrize(
    ("provider", "model", "expected_max_tokens"),
    [("deepseek", "deepseek-flash", 4_000), ("openai", "gpt-test", 4_000), ("huggingface", "hf-test", 2_048)],
)
async def test_generation_repair_and_verification_send_the_model_output_cap(
    db: CharactersRAGDB,
    bundle: Any,
    study_pack_request: StudyPackCreateJobRequest,
    monkeypatch: pytest.MonkeyPatch,
    provider: str,
    model: str,
    expected_max_tokens: int,
):
    _, service_mod = _load_generation_modules()
    service = service_mod.StudyPackGenerationService(
        note_db=db,
        media_db=SimpleNamespace(),
        provider=provider,
        model=model,
    )
    responses = iter(("invalid JSON", _valid_generation_payload(), '{"supported":[true]}'))
    calls = []

    async def fake_chat_call(**kwargs):
        calls.append((kwargs["api_provider"], kwargs["model"], kwargs["max_tokens"]))
        return {"choices": [{"message": {"content": next(responses)}}]}

    monkeypatch.setattr(service_mod, "perform_chat_api_call_async", fake_chat_call)

    result = await service.generate_validated_cards(bundle, study_pack_request)

    assert result.repair_attempted  # nosec B101
    assert calls == [(provider, model, expected_max_tokens)] * 3  # nosec B101


async def test_generate_validated_cards_repairs_validation_failures_exactly_once(
    db: CharactersRAGDB,
    bundle: Any,
    study_pack_request: StudyPackCreateJobRequest,
    monkeypatch: pytest.MonkeyPatch,
):
    service, calls = _build_service(
        db,
        monkeypatch,
        [
            '{"cards":[{"front":"What is TCP slow start?","back":"It doubles the congestion window each RTT.","citations":[]}]}',
            _valid_generation_payload(),
            '{"supported":[true]}',
        ],
    )

    result = await service.generate_validated_cards(bundle, study_pack_request)

    assert len(calls) == 3  # nosec B101
    assert result.repair_attempted is True  # nosec B101
    assert result.cards[0].citations[0].source_id == "note-1"  # nosec B101


@pytest.mark.parametrize("verdict", ['{"supported":[false]}', '{"supported":[]}', '{"supported":[1]}'])
async def test_generate_validated_cards_rejects_an_unverified_answer(
    db: CharactersRAGDB,
    bundle: Any,
    study_pack_request: StudyPackCreateJobRequest,
    monkeypatch: pytest.MonkeyPatch,
    verdict: str,
):
    _, service_mod = _load_generation_modules()
    contradictory = _valid_generation_payload().replace(
        "It doubles the congestion window each RTT.", "It halves the congestion window each RTT.",
    )
    service, calls = _build_service(db, monkeypatch, [contradictory, verdict] * 2)

    with pytest.raises(service_mod.StudyPackCitationError):
        await service.generate_validated_cards(bundle, study_pack_request)
    assert len(calls) == 4  # nosec B101
    verification_request = json.loads(calls[1]["user_prompt"])
    assert verification_request[0]["back"] == "It halves the congestion window each RTT."  # nosec B101
    assert verification_request[0]["quotes"] == ["Slow start doubles the congestion window each RTT."]  # nosec B101


def test_validate_citation_payload_preserves_bundle_locator_over_conflicting_model_locator(
    db: CharactersRAGDB,
    bundle: Any,
    monkeypatch: pytest.MonkeyPatch,
):
    service, _ = _build_service(db, monkeypatch, [])
    citation = service._validate_citation_payload(
        {
            "source_type": "media",
            "source_id": "42",
            "citation_text": "At 61 seconds the lecture explains exponential growth.",
            "locator": {
                "media_id": 999,
                "timestamp_seconds": 999,
                "chunk_id": "chunk-99",
            },
        },
        bundle_lookup={
            ("media", "42"): [bundle.items[1]],
        },
    )

    assert citation["locator"]["media_id"] == 42  # nosec B101
    assert citation["locator"]["timestamp_seconds"] == 61  # nosec B101
    assert citation["locator"]["chunk_id"] == "chunk-99"  # nosec B101


def test_validate_citation_payload_requires_citation_text_to_match_bundle_evidence(
    db: CharactersRAGDB,
    bundle: Any,
    monkeypatch: pytest.MonkeyPatch,
):
    _, service_mod = _load_generation_modules()
    service, _ = _build_service(db, monkeypatch, [])

    with pytest.raises(service_mod.StudyPackValidationError, match="citation_text"):
        service._validate_citation_payload(
            {
                "source_type": "note",
                "source_id": "note-1",
                "citation_text": "This unsupported citation is not in the note evidence.",
            },
            bundle_lookup={
                ("note", "note-1"): [bundle.items[0]],
            },
        )


def test_extract_json_payload_rejects_embedded_or_trailing_json(
    db: CharactersRAGDB,
    monkeypatch: pytest.MonkeyPatch,
):
    _, service_mod = _load_generation_modules()
    service, _ = _build_service(db, monkeypatch, [])

    with pytest.raises(service_mod.StudyPackMalformedResponseError, match="valid JSON"):
        service._extract_json_payload('preface {"cards": []} trailing prose')


def test_destination_deck_name_checks_exact_candidates_beyond_list_window(
    db: CharactersRAGDB,
    monkeypatch: pytest.MonkeyPatch,
):
    service, _ = _build_service(db, monkeypatch, [])

    class WindowedDeckDb:
        flashcard_store = property(lambda self: self)  # the fake defines the flashcard methods itself
        def list_decks(self, **_: Any) -> list[dict[str, str]]:
            return [{"name": f"aaa-{index:05d}"} for index in range(10_000)]

        def get_deck_by_name(self, name: str, *, include_deleted: bool = False) -> dict[str, str] | None:
            if name == "zzzz-existing":
                return {"name": name}
            return None

    service.note_db = WindowedDeckDb()

    assert next(service._destination_deck_names("zzzz-existing")) == "zzzz-existing (2)"  # nosec B101


def test_destination_deck_name_without_lookup_reserves_at_insert(
    db: CharactersRAGDB,
    bundle: Any,
    study_pack_request: StudyPackCreateJobRequest,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A list-only adapter must advance on a conflict without enumerating decks."""
    types_mod, _ = _load_generation_modules()
    service, _ = _build_service(db, monkeypatch, [])
    store = db.flashcard_store
    store.add_deck("TCP Fundamentals")
    deleted = store.add_deck("TCP Fundamentals (2)")
    store.soft_delete_deck_by_id(deleted)

    def reject_scan(**_: Any) -> None:
        pytest.fail("Choosing a new deck must not list existing decks")

    monkeypatch.setattr(store, "get_deck_by_name", None)
    monkeypatch.setattr(store, "list_decks", reject_scan)
    result = service._persist_generated_cards(
        bundle=bundle,
        request=study_pack_request,
        generated=_generation_result(types_mod),
        regenerate_from_pack_id=None,
        expected_regenerate_version=None,
    )
    assert result.deck_name == "TCP Fundamentals (3)"  # nosec B101


async def test_create_study_pack_from_request_uses_collision_safe_deck_suffixing(
    db: CharactersRAGDB,
    bundle: Any,
    study_pack_request: StudyPackCreateJobRequest,
    monkeypatch: pytest.MonkeyPatch,
):
    types_mod, service_mod = _load_generation_modules()
    db.flashcard_store.add_deck("TCP Fundamentals", workspace_id="ws-1")
    db.flashcard_store.add_deck("TCP Fundamentals (2)", workspace_id="ws-1")

    monkeypatch.setattr(service_mod.StudySourceResolver, "resolve", lambda self, selections: bundle)

    async def fake_generate_validated_cards(self, resolved_bundle: Any, generation_request: Any):
        assert resolved_bundle == bundle  # nosec B101
        assert generation_request.title == study_pack_request.title  # nosec B101
        return _generation_result(types_mod)

    monkeypatch.setattr(
        service_mod.StudyPackGenerationService,
        "generate_validated_cards",
        fake_generate_validated_cards,
    )

    result = await service_mod.create_study_pack_from_request(
        note_db=db,
        media_db=SimpleNamespace(),
        request=study_pack_request,
        regenerate_from_pack_id=None,
        provider="openai",
        model="gpt-test",
    )

    deck = db.flashcard_store.get_deck(result.deck_id)

    assert deck is not None  # nosec B101
    assert deck["name"] == "TCP Fundamentals (3)"  # nosec B101


async def test_create_study_pack_from_request_rolls_back_empty_deck_on_persistence_failure(
    db: CharactersRAGDB,
    bundle: Any,
    study_pack_request: StudyPackCreateJobRequest,
    monkeypatch: pytest.MonkeyPatch,
):
    types_mod, service_mod = _load_generation_modules()
    monkeypatch.setattr(service_mod.StudySourceResolver, "resolve", lambda self, selections: bundle)

    async def fake_generate_validated_cards(self, resolved_bundle: Any, generation_request: Any):
        return _generation_result(types_mod)

    monkeypatch.setattr(
        service_mod.StudyPackGenerationService,
        "generate_validated_cards",
        fake_generate_validated_cards,
    )

    original_add_study_pack_cards = db.flashcard_store.add_study_pack_cards

    def fail_membership_insert(study_pack_id: int, flashcard_uuids: list[str]) -> int:
        original_add_study_pack_cards(study_pack_id, flashcard_uuids)
        raise CharactersRAGDBError("membership write failed")

    monkeypatch.setattr(db.flashcard_store, "add_study_pack_cards", fail_membership_insert)

    with pytest.raises(CharactersRAGDBError, match="membership write failed"):
        await service_mod.create_study_pack_from_request(
            note_db=db,
            media_db=SimpleNamespace(),
            request=study_pack_request,
            regenerate_from_pack_id=None,
            provider="openai",
            model="gpt-test",
        )

    deck_names = [deck["name"] for deck in db.flashcard_store.list_decks(include_workspace_items=True)]
    study_packs = db.execute_query("SELECT COUNT(*) AS count FROM study_packs WHERE deleted = 0").fetchone()

    assert "TCP Fundamentals" not in deck_names  # nosec B101
    assert int(study_packs["count"]) == 0  # nosec B101


@pytest.mark.parametrize("engine", ["sqlite", pytest.param("postgres", marks=pytest.mark.postgres)])
async def test_tagged_study_pack_generation_is_atomic(
    tmp_path, request, engine, bundle, study_pack_request, monkeypatch,
):
    """A late regeneration failure must leave neither a replacement nor orphaned tags."""
    backend = request.getfixturevalue("pg_restricted_backend") if engine == "postgres" else None
    database = CharactersRAGDB(str(tmp_path / "tagged.db"), client_id="1", backend=backend)
    request.addfinalizer(database.close_all_connections)
    database.workspace_store.upsert_workspace("ws-1", "Workspace 1")
    store = database.flashcard_store
    old_id = store.create_study_pack(
        title="Original", workspace_id="ws-1", deck_id=store.add_deck("Original", workspace_id="ws-1"),
        source_bundle_json={"items": [{"source_type": "note", "source_id": "note-1"}]},
        generation_options_json={"deck_mode": "new"},
    )
    database.merge_keywords(
        source_keyword_id=database.add_keyword("Alias"),
        target_keyword_id=database.add_keyword("Canonical"),
        expected_source_version=1,
    )
    types_mod, service = _load_generation_modules()
    monkeypatch.setattr(service.StudySourceResolver, "resolve", lambda self, selections: bundle)

    async def generate(self, resolved_bundle, generation_request):
        draft = _generation_result(types_mod).cards[0]
        return types_mod.StudyPackGenerationResult(cards=[
            replace(draft, tags=["New", "Alias", "Canonical"]), replace(draft, front="Other", tags=[]),
        ])

    monkeypatch.setattr(service.StudyPackGenerationService, "generate_validated_cards", generate)

    async def regenerate():
        return await service.create_study_pack_from_request(
            note_db=database, media_db=SimpleNamespace(), request=study_pack_request,
            regenerate_from_pack_id=old_id, provider="openai", model="gpt-test",
        )

    def check_replacement(pack_id):
        assert store.get_study_pack(old_id)["superseded_by_pack_id"] == pack_id
        rows = store.list_study_pack_cards(pack_id)
        assert len(rows) == 2
        ids = [row["flashcard_uuid"] for row in rows]
        for uid in ids:
            assert store.list_flashcard_citations(uid)[0]["source_id"] == "note-1"
        assert {row["keyword"] for row in store.get_keywords_for_flashcard(ids[0])} == {"Canonical", "New"}
        assert store.get_keywords_for_flashcard(ids[1]) == []
        return ids

    supersede = store.supersede_study_pack
    attempted = {}

    def fail_after_supersession(*args, **kwargs):
        supersede(*args, **kwargs)
        attempted["pack"] = kwargs["superseded_by_pack_id"]
        attempted["cards"] = check_replacement(attempted["pack"])
        raise CharactersRAGDBError("Injected after supersession")

    with monkeypatch.context() as patch:
        patch.setattr(store, "supersede_study_pack", fail_after_supersession)
        with pytest.raises(CharactersRAGDBError, match="Injected after supersession"):
            await regenerate()

    with chacha_operation(independent=True):
        old = store.get_study_pack(old_id)
        assert (old["status"], old["version"], old["superseded_by_pack_id"]) == ("active", 1, None)
        assert store.get_deck_by_name(study_pack_request.title) is None
        assert store.get_study_pack(attempted["pack"]) is None
        assert store.list_study_pack_cards(attempted["pack"]) == []
        assert database.get_keyword_by_text("New") is None
        for uid in attempted["cards"]:
            assert store.get_flashcard(uid) is None
            assert store.list_flashcard_citations(uid) == []
            assert store.get_keywords_for_flashcard(uid) == []

    result = await regenerate()
    with chacha_operation(independent=True):
        assert check_replacement(result.pack_id) == result.card_uuids
        assert store.get_deck_by_name(study_pack_request.title)["id"] == result.deck_id
        assert store.get_study_pack(result.pack_id)["deck_id"] == result.deck_id
        tags = json.loads(store.get_flashcard(result.card_uuids[0])["tags_json"])
        assert sorted(tags) == ["Canonical", "New"]
        assert result.cards[0].tags == tags
        assert result.cards[1].tags == []


async def test_tagged_pack_acknowledges_committed_cleanup_failure(db, bundle, study_pack_request, monkeypatch):
    """Cleanup after a known commit must not cause the job to create a second deck."""
    types_mod, service = _load_generation_modules()
    monkeypatch.setattr(service.StudySourceResolver, "resolve", lambda self, selections: bundle)
    publication = db._keyword_publication

    @contextmanager
    def cleanup_failure():
        with publication() as conn:
            yield conn
        raise service.KeywordPublicationCommittedCleanupError("Injected after commit")

    async def generate(self, resolved_bundle, generation_request):
        draft = _generation_result(types_mod).cards[0]
        return types_mod.StudyPackGenerationResult(cards=[replace(draft, tags=["TCP"])])

    monkeypatch.setattr(db, "_keyword_publication", cleanup_failure)
    monkeypatch.setattr(service.StudyPackGenerationService, "generate_validated_cards", generate)
    result = await service.create_study_pack_from_request(
        note_db=db, media_db=SimpleNamespace(), request=study_pack_request, provider="openai", model="gpt-test",
    )
    with chacha_operation(independent=True):
        assert db.flashcard_store.get_study_pack(result.pack_id)["deck_id"] == result.deck_id
        assert db.flashcard_store.get_keywords_for_flashcard(result.card_uuids[0])[0]["keyword"] == "TCP"


async def test_create_study_pack_from_request_only_supersedes_prior_pack_after_replacement_commit(
    db: CharactersRAGDB,
    bundle: Any,
    study_pack_request: StudyPackCreateJobRequest,
    monkeypatch: pytest.MonkeyPatch,
):
    types_mod, service_mod = _load_generation_modules()
    original_deck_id = db.flashcard_store.add_deck("TCP Fundamentals Original", workspace_id="ws-1")
    original_pack_id = db.flashcard_store.create_study_pack(
        title="TCP Fundamentals Original",
        workspace_id="ws-1",
        deck_id=original_deck_id,
        source_bundle_json={"items": [{"source_type": "note", "source_id": "note-seed"}]},
        generation_options_json={"deck_mode": "new"},
    )

    monkeypatch.setattr(service_mod.StudySourceResolver, "resolve", lambda self, selections: bundle)

    async def fake_generate_validated_cards(self, resolved_bundle: Any, generation_request: Any):
        return _generation_result(types_mod)

    monkeypatch.setattr(
        service_mod.StudyPackGenerationService,
        "generate_validated_cards",
        fake_generate_validated_cards,
    )

    original_persist = service_mod.FlashcardProvenanceStore.persist_flashcard_citations
    failure_state = {"should_fail": True}

    def fail_once(self, flashcard_uuid: str, citations: list[dict[str, Any]]) -> dict[str, Any]:
        if failure_state["should_fail"]:
            raise CharactersRAGDBError("citation persistence failed")
        return original_persist(self, flashcard_uuid, citations)

    monkeypatch.setattr(service_mod.FlashcardProvenanceStore, "persist_flashcard_citations", fail_once)

    with pytest.raises(CharactersRAGDBError, match="citation persistence failed"):
        await service_mod.create_study_pack_from_request(
            note_db=db,
            media_db=SimpleNamespace(),
            request=study_pack_request,
            regenerate_from_pack_id=original_pack_id,
            provider="openai",
            model="gpt-test",
        )

    failed_original_row = db.execute_query(
        "SELECT status, superseded_by_pack_id FROM study_packs WHERE id = ?",
        (original_pack_id,),
    ).fetchone()
    failed_pack_count = db.execute_query(
        "SELECT COUNT(*) AS count FROM study_packs WHERE deleted = 0",
    ).fetchone()

    assert failed_original_row["status"] == "active"  # nosec B101
    assert failed_original_row["superseded_by_pack_id"] is None  # nosec B101
    assert int(failed_pack_count["count"]) == 1  # nosec B101

    failure_state["should_fail"] = False
    result = await service_mod.create_study_pack_from_request(
        note_db=db,
        media_db=SimpleNamespace(),
        request=study_pack_request,
        regenerate_from_pack_id=original_pack_id,
        provider="openai",
        model="gpt-test",
    )

    original_row = db.execute_query(
        "SELECT status, superseded_by_pack_id FROM study_packs WHERE id = ?",
        (original_pack_id,),
    ).fetchone()
    replacement_pack = db.flashcard_store.get_study_pack(result.pack_id)

    assert replacement_pack is not None  # nosec B101
    assert original_row["status"] == "superseded"  # nosec B101
    assert int(original_row["superseded_by_pack_id"]) == result.pack_id  # nosec B101


async def test_create_study_pack_from_request_passes_expected_version_when_superseding(
    db: CharactersRAGDB,
    bundle: Any,
    study_pack_request: StudyPackCreateJobRequest,
    monkeypatch: pytest.MonkeyPatch,
):
    types_mod, service_mod = _load_generation_modules()
    original_deck_id = db.flashcard_store.add_deck("TCP Fundamentals Original", workspace_id="ws-1")
    original_pack_id = db.flashcard_store.create_study_pack(
        title="TCP Fundamentals Original",
        workspace_id="ws-1",
        deck_id=original_deck_id,
        source_bundle_json={"items": [{"source_type": "note", "source_id": "note-seed"}]},
        generation_options_json={"deck_mode": "new"},
    )

    monkeypatch.setattr(service_mod.StudySourceResolver, "resolve", lambda self, selections: bundle)

    async def fake_generate_validated_cards(self, resolved_bundle: Any, generation_request: Any):
        return _generation_result(types_mod)

    monkeypatch.setattr(
        service_mod.StudyPackGenerationService,
        "generate_validated_cards",
        fake_generate_validated_cards,
    )

    captured: dict[str, Any] = {}
    original_supersede = db.flashcard_store.supersede_study_pack

    def capture_supersede(
        pack_id: int,
        *,
        superseded_by_pack_id: int,
        expected_version: int | None = None,
    ) -> bool:
        captured["pack_id"] = pack_id
        captured["superseded_by_pack_id"] = superseded_by_pack_id
        captured["expected_version"] = expected_version
        return original_supersede(
            pack_id,
            superseded_by_pack_id=superseded_by_pack_id,
            expected_version=expected_version,
        )

    monkeypatch.setattr(db.flashcard_store, "supersede_study_pack", capture_supersede)

    await service_mod.create_study_pack_from_request(
        note_db=db,
        media_db=SimpleNamespace(),
        request=study_pack_request,
        regenerate_from_pack_id=original_pack_id,
        provider="openai",
        model="gpt-test",
    )

    assert captured["pack_id"] == original_pack_id  # nosec B101
    assert captured["expected_version"] == 1  # nosec B101


@pytest.mark.parametrize("selection_mode", [
    "all", "last", "stale", "empty", "empty_without_revision", "nonstudy_section",
    "bad_repair", "budget", "output_limit", "output_limit_native", "output_limit_budget", "citation_repair", "bad_citation",
])
async def test_whole_media_pack_generates_cited_cards_through_the_end(
    db: CharactersRAGDB,
    tmp_path,
    monkeypatch: pytest.MonkeyPatch,
    selection_mode: str,
):
    _, service_mod = _load_generation_modules()
    media = MediaDatabase(db_path=str(tmp_path / "book.db"), client_id="study-pack-book")
    first_chapter = "Chapter 1: Seedlings need light."
    final_chapter = "Chapter 2: Seed banks preserve biodiversity."
    book = "\n".join([first_chapter, "Plants respond to their environment. " * 450, final_chapter])
    media_id, _, _ = media.add_media_with_keywords(
        title="A study guide to plants",
        content=book,
        media_type="ebook",
        keywords=[],
    )
    service = service_mod.StudyPackGenerationService(note_db=db, media_db=media, provider="openai", model="test")
    (item,) = service.source_resolver.resolve([{"source_type": "media", "source_id": str(media_id)}]).items
    revision, _ = plan_media_sections(item.evidence_text, 12_000)
    locator = {}
    indices = [0, 1]
    if selection_mode in {"last", "stale", "empty", "empty_without_revision"}:
        indices = [] if selection_mode.startswith("empty") else [1]
        locator = {
            "section_indices": [99] if selection_mode == "stale" else indices,
            "section_revision": "stale" if selection_mode == "stale" else revision,
        }
    if selection_mode == "empty_without_revision":
        locator.pop("section_revision")
    request = StudyPackCreateJobRequest(
        title="Plant study guide",
        workspace_id="ws-1",
        source_items=[StudyPackSourceSelection(source_type="media", source_id=str(media_id), locator=locator)],
    )
    passages: list[str] = []

    repair_prompts = []
    capped_passages = []

    async def generate(**kwargs):
        user_prompt = kwargs["messages"][0]["content"]
        system_prompt = kwargs["system_message"]
        if system_prompt.startswith("Verify each flashcard"):
            return {"content": json.dumps({"supported": [True] * len(json.loads(user_prompt))})}
        is_repair = system_prompt.startswith("You repair")
        bundle_json = user_prompt.split("Allowed source bundle:\n", 1)[1].split("\n\n", 1)[0]
        excerpts = [item["evidence_text"] for item in json.loads(bundle_json)["items"]]
        is_capped = selection_mode.startswith("output_limit") and sum(map(len, excerpts)) > 6_100
        if is_capped:
            capped_passages.append("\n".join(excerpts))
        elif is_repair:
            repair_prompts.append((system_prompt, user_prompt))
        else:
            passages.extend(excerpts)
        cards = []
        for excerpt in excerpts:
            if selection_mode == "nonstudy_section" and final_chapter not in excerpt:
                continue
            citation = excerpt.splitlines()[0][:96].strip()
            citation_text = citation
            if final_chapter in excerpt and (
                selection_mode == "bad_citation" or (selection_mode == "citation_repair" and not is_repair)
            ):
                citation_text = first_chapter
            cards.append({
                "front": f"What is the focus of section {len(passages)}?",
                "back": citation,
                "citations": [{
                    "source_type": "media",
                    "source_id": str(media_id),
                    "citation_text": citation_text,
                    "locator": {"chunk_index": 99, "timestamp_seconds": 120},
                }],
            })
        content = json.dumps({"cards": cards})
        if selection_mode == "bad_repair" and any(final_chapter in excerpt for excerpt in excerpts):
            content = '{"cards":[]}' if is_repair else "malformed response"
        if not cards:
            content = '{"cards":[]}'
        cap_reason = "MAX_TOKENS" if selection_mode == "output_limit_native" else "length"
        return {"choices": [{"finish_reason": cap_reason if is_capped else "stop", "message": {"content": content}}]}

    monkeypatch.setattr(service_mod, "perform_chat_api_call_async", generate)
    if selection_mode == "budget":
        monkeypatch.setattr(service_mod, "MAX_STUDY_PACK_PASSES", 1)
    if selection_mode == "output_limit_budget":
        monkeypatch.setattr(service_mod, "MAX_STUDY_PACK_PASSES", 2)
    try:
        if selection_mode == "stale" or selection_mode.startswith("empty"):
            match = "Review its sections" if selection_mode == "stale" else "Select at least one"
            with pytest.raises(ValueError, match=match):
                await service.create_from_request(request)
            assert passages == []  # nosec B101
            assert not db.flashcard_store.get_deck_by_name("Plant study guide")  # nosec B101
            return
        if selection_mode == "budget":
            with pytest.raises(ValueError, match="too many generation passes"):
                await service.create_from_request(request)
            assert not passages  # nosec B101
            return
        if selection_mode == "output_limit_budget":
            with pytest.raises(ValueError, match="too many generation passes"):
                await service.create_from_request(request)
            assert len(capped_passages) == 1  # nosec B101
            assert not db.flashcard_store.get_deck_by_name("Plant study guide")  # nosec B101
            return
        if selection_mode == "bad_citation":
            with pytest.raises(ValueError, match="citation_text must match source evidence"):
                await service.create_from_request(request)
            assert len(passages) == 3 and len(repair_prompts) == 1  # nosec B101
            assert not db.flashcard_store.get_deck_by_name("Plant study guide")  # nosec B101
            assert db.flashcard_store.get_study_pack(1) is None  # nosec B101
            return
        if selection_mode == "bad_repair":
            with pytest.raises(ValueError, match="repair returned no cards"):
                await service.create_from_request(request)
            assert not db.flashcard_store.get_deck_by_name("Plant study guide")  # nosec B101
            return
        result = await service.create_from_request(request)
    finally:
        media.close_connection()

    expected_text = final_chapter if selection_mode == "last" else book
    assert "".join("".join(passage.split()) for passage in passages) == "".join(expected_text.split())  # nosec B101
    assert max(map(len, passages)) <= 12_000  # nosec B101
    citation = db.flashcard_store.list_flashcard_citations(result.card_uuids[-1])[0]
    assert citation["citation_text"] == final_chapter  # nosec B101
    saved_locator = json.loads(citation["locator"])
    assert saved_locator["study_pack_chapter"] == {  # nosec B101
        "section_index": 1,
        "section_revision": revision,
        "title": final_chapter,
        "source_title": "A study guide to plants",
    }
    assert "chunk_index" not in saved_locator and "timestamp_seconds" not in saved_locator  # nosec B101

    if selection_mode == "citation_repair":
        (system_prompt, user_prompt), = repair_prompts
        assert "citation_text must match source evidence" in user_prompt  # nosec B101
        assert "verbatim" in system_prompt  # nosec B101

    if selection_mode in {"all", "output_limit", "output_limit_native"}:
        first_chapter_cards = 2
        if selection_mode.startswith("output_limit"):
            assert len(capped_passages) == 1 and not repair_prompts  # nosec B101
            assert max(map(len, passages)) <= 6_100  # nosec B101
            first_chapter_cards = 3
            for uuid, passage in zip(result.card_uuids, passages, strict=True):
                locator = json.loads(db.flashcard_store.list_flashcard_citations(uuid)[0]["locator"])
                assert item.evidence_text[locator["start_char"]:locator["end_char"]] == passage  # nosec B101
        assert len(passages) == first_chapter_cards + 1  # nosec B101
        first_set_id = f"{media_id}:0:{revision}"
        all_cards = browse_deck_cards(db, result.deck_id, chapter_id=None, limit=20, offset=0)
        assert all_cards["all_cards_count"] == all_cards["total"] == len(passages)  # nosec B101
        assert [(chapter["title"], chapter["card_count"]) for chapter in all_cards["chapters"]] == [  # nosec B101
            (first_chapter, first_chapter_cards),
            (final_chapter, 1),
        ]
        assert [card["uuid"] for card in all_cards["items"]] == result.card_uuids  # nosec B101
        first_set = browse_deck_cards(db, result.deck_id, chapter_id=first_set_id, limit=20, offset=0)
        assert [card["uuid"] for card in first_set["items"]] == result.card_uuids[:first_chapter_cards]  # nosec B101
        assert all(card["deck_id"] == result.deck_id for card in all_cards["items"])  # nosec B101

    pack = db.flashcard_store.get_study_pack(result.pack_id)
    assert pack is not None  # nosec B101
    snapshot = pack["source_bundle_json"]
    if isinstance(snapshot, str):
        snapshot = json.loads(snapshot)
    assert len(snapshot["items"][0]["evidence_text"]) <= 12_000  # nosec B101
    (selection,) = extract_study_pack_source_items(snapshot)
    assert "excerpt_text" not in selection  # nosec B101
    assert selection["locator"]["section_indices"] == indices  # nosec B101
    assert selection["locator"]["section_revision"] == revision  # nosec B101


@pytest.mark.parametrize("headings", [300, 700])
async def test_heading_dense_media_packs_sections_into_few_passes_and_keeps_chapters(
    db: CharactersRAGDB,
    tmp_path,
    monkeypatch: pytest.MonkeyPatch,
    headings: int,
):
    _, service_mod = _load_generation_modules()
    media = MediaDatabase(db_path=str(tmp_path / "dense.db"), client_id="study-pack-dense")
    body = "\n".join(f"## Topic {number}\nFact {number} is short." for number in range(headings))
    if headings == 300:
        body += "\n" + "x" * (13_000 - len(body))  # just over the 12k limit, as in the review
    media_id, _, _ = media.add_media_with_keywords(title="Dense", content=body, media_type="ebook", keywords=[])
    service = service_mod.StudyPackGenerationService(note_db=db, media_db=media, provider="openai", model="test")
    generation_calls = []

    async def generate(**kwargs):
        user_prompt = kwargs["messages"][0]["content"]
        if kwargs["system_message"].startswith("Verify each flashcard"):
            return {"content": json.dumps({"supported": [True] * len(json.loads(user_prompt))})}
        generation_calls.append(user_prompt)
        bundle_json = user_prompt.split("Allowed source bundle:\n", 1)[1].split("\n\n", 1)[0]
        cards = [
            {
                "front": line, "back": "Yes",
                "citations": [{"source_type": "media", "source_id": str(media_id), "citation_text": line}],
            }
            for item in json.loads(bundle_json)["items"]
            for line in item["evidence_text"].splitlines()
            if line.startswith("Fact ")
        ]
        return {"choices": [{"finish_reason": "stop", "message": {"content": json.dumps({"cards": cards})}}]}

    monkeypatch.setattr(service_mod, "perform_chat_api_call_async", generate)
    request = StudyPackCreateJobRequest(
        title="Dense",
        workspace_id="ws-1",
        source_items=[StudyPackSourceSelection(source_type="media", source_id=str(media_id))],
    )
    try:
        result = await service.create_from_request(request)
    finally:
        media.close_connection()

    assert len(generation_calls) == -(-len(body) // 12_000)  # nosec B101
    page = browse_deck_cards(db, result.deck_id, chapter_id=None, limit=100, offset=0)
    assert page["all_cards_count"] == headings  # nosec B101
    cards_by_chapter = {}
    for chapter in page["chapters"]:
        chapter_page = browse_deck_cards(db, result.deck_id, chapter_id=chapter["id"], limit=100, offset=0)
        cards_by_chapter[chapter["title"]] = [card["front"] for card in chapter_page["items"]]
    if headings == 300:
        assert cards_by_chapter == {f"Topic {n}": [f"Fact {n} is short."] for n in range(headings)}  # nosec B101
    else:  # too many headings to list: fixed windows, every card still lands in some window
        assert sum(chapter["card_count"] for chapter in page["chapters"]) == headings  # nosec B101


def _two_chapter_pack(types_mod: Any):
    def item(index: int, start: int):
        return types_mod.StudySourceBundleItem(
            source_type="media", source_id="7", label=f"Book · Chapter {index}",
            evidence_text=f"Summary\nChapter {index} facts.",
            locator={"media_id": 7, "start_char": start, "end_char": start + 30, "study_pack_chapter": {
                "section_index": index, "section_revision": "a" * 64, "title": f"Chapter {index}", "source_title": "Book",
            }},
        )
    return types_mod.StudySourceBundle(items=[item(0, 0), item(1, 100)])


async def test_a_quote_in_two_chapters_of_a_packed_pass_is_ambiguous_without_a_locator(
    db: CharactersRAGDB, monkeypatch: pytest.MonkeyPatch
):
    types_mod, service_mod = _load_generation_modules()
    service, _ = _build_service(db, monkeypatch, [])
    pack = _two_chapter_pack(types_mod)
    lookup = {("media", "7"): pack.items}
    citation = {"source_type": "media", "source_id": "7", "citation_text": "Summary"}

    with pytest.raises(service_mod.StudyPackCitationError, match="ambiguous"):
        service._validate_citation_payload(citation, bundle_lookup=lookup)

    chosen = service._validate_citation_payload(
        {**citation, "locator": {"start_char": 100, "end_char": 130}}, bundle_lookup=lookup
    )
    assert chosen["locator"]["study_pack_chapter"]["section_index"] == 1  # nosec B101
    assert chosen["locator"]["start_char"] == 100  # nosec B101

    same_chapter = types_mod.StudySourceBundle(items=[pack.items[0], pack.items[0]])
    first = service._validate_citation_payload(citation, bundle_lookup={("media", "7"): same_chapter.items})
    assert first["locator"]["study_pack_chapter"]["section_index"] == 0  # nosec B101


async def test_an_ambiguous_quote_takes_the_repair_pass_and_the_repair_picks_the_chapter(
    db: CharactersRAGDB, monkeypatch: pytest.MonkeyPatch
):
    types_mod, service_mod = _load_generation_modules()
    card = '{{"cards":[{{"front":"Q","back":"A","citations":[{{"source_type":"media","source_id":"7",' \
        '"citation_text":"Summary"{locator}}}]}}]}}'
    service, calls = _build_service(
        db, monkeypatch,
        [card.format(locator=""), card.format(locator=',"locator":{"start_char":100,"end_char":130}'),
         '{"supported":[true]}'],
    )
    request = StudyPackCreateJobRequest(
        title="T", workspace_id="ws-1", source_items=[StudyPackSourceSelection(source_type="media", source_id="7")]
    )
    result = await service.generate_validated_cards(_two_chapter_pack(types_mod), request)

    assert result.repair_attempted is True  # nosec B101
    assert "ambiguous" in calls[1]["user_prompt"]  # nosec B101
    assert result.cards[0].citations[0].locator["study_pack_chapter"]["section_index"] == 1  # nosec B101


@pytest.fixture
def selected_clips():
    types_mod, _ = _load_generation_modules()
    return [
        types_mod.StudySourceBundleItem(
            source_type="media", source_id="7", label=chunk_id, evidence_text="Shared quote.",
            locator={"media_id": 7, "chunk_index": index, "chunk_id": chunk_id},
        )
        for index, chunk_id in enumerate(("clip-a", "clip-b"))
    ]


def _clip_card(locator: dict) -> str:
    return json.dumps({"cards": [{
        "front": "What was quoted?", "back": "Shared quote.",
        "citations": [{"source_type": "media", "source_id": "7", "citation_text": "Shared quote.", "locator": locator}],
    }]})


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("locator", [{"chunk_index": 1}, {"chunk_id": "clip-b", "start_char": 9999}])
async def test_shared_chunk_quote_persists_the_named_occurrence(db, monkeypatch, selected_clips, reverse, locator):
    types_mod, _ = _load_generation_modules()
    items = list(reversed(selected_clips)) if reverse else selected_clips
    bundle = types_mod.StudySourceBundle(items=items)
    service, _ = _build_service(db, monkeypatch, [_clip_card(locator), '{"supported":[true]}'])
    monkeypatch.setattr(service.source_resolver, "resolve", lambda _: bundle)
    request = StudyPackCreateJobRequest(
        title="Clip study", source_items=[{"source_type": "media", "source_id": "7", "locator": i.locator} for i in items],
    )
    result = await service.create_from_request(request)
    citation, = db.flashcard_store.list_flashcard_citations(result.card_uuids[0])
    assert json.loads(citation["locator"]) == {"media_id": 7, "chunk_index": 1, "chunk_id": "clip-b"}
    assert not result.repair_attempted


@pytest.mark.parametrize("locator", [{}, {"media_id": 7}, {"chunk_index": False}, {"chunk_index": 0, "chunk_id": "clip-b"}])
async def test_repeated_quote_requires_a_consistent_selection_before_persistence(db, monkeypatch, selected_clips, locator):
    types_mod, _ = _load_generation_modules()
    bundle = types_mod.StudySourceBundle(items=selected_clips)
    service, calls = _build_service(db, monkeypatch, [
        _clip_card(locator), _clip_card({"chunk_index": 1}), '{"supported":[true]}',
    ])
    monkeypatch.setattr(service.source_resolver, "resolve", lambda _: bundle)
    request = StudyPackCreateJobRequest(
        title="Shared clips",
        source_items=[{"source_type": "media", "source_id": "7", "locator": i.locator} for i in selected_clips],
    )
    result = await service.create_from_request(request)
    citation, = db.flashcard_store.list_flashcard_citations(result.card_uuids[0])
    assert json.loads(citation["locator"])["chunk_id"] == "clip-b"
    assert result.repair_attempted
    assert len(calls) == 3


@pytest.mark.parametrize("field,value", [("front", " "), ("back", ""), ("model_type", "essay")])
@pytest.mark.parametrize("corrected", [False, True])
async def test_invalid_draft_fields_get_one_repair_before_any_pack_is_persisted(
    db, monkeypatch, study_pack_request, bundle, field, value, corrected,
):
    _, service_mod = _load_generation_modules()
    good = _valid_generation_payload()
    malformed = json.loads(good)
    malformed["cards"][0][field] = value
    bad = json.dumps(malformed)
    responses = [bad, good, '{"supported":[true]}'] if corrected else [bad, bad]
    service, calls = _build_service(db, monkeypatch, responses)
    monkeypatch.setattr(service.source_resolver, "resolve", lambda _: bundle)
    if corrected:
        result = await service.create_from_request(study_pack_request)
        assert result.repair_attempted
        assert db.flashcard_store.get_study_pack(result.pack_id)["generation_options_json"]["repair_attempted"]
        assert len(result.card_uuids) == 1
        assert [call["system_prompt"].split()[0] for call in calls] == ["Generate", "You", "Verify"]
    else:
        with pytest.raises(service_mod.StudyPackValidationError, match=field):
            await service.create_from_request(study_pack_request)
        assert [call["system_prompt"].split()[0] for call in calls] == ["Generate", "You"]
        assert not db.flashcard_store.get_deck_by_name(study_pack_request.title)
        assert not db.flashcard_store.list_flashcards()
        assert db.flashcard_store.get_study_pack(1) is None
