"""Integration tests for character exemplar endpoints."""

import asyncio
import threading
from types import SimpleNamespace

import pytest
from anyio.to_thread import current_default_thread_limiter
from fastapi import FastAPI
from httpx import ASGITransport, AsyncClient

from tldw_Server_API.app.api.v1.endpoints import characters_endpoint as characters_endpoint_module
from tldw_Server_API.app.api.v1.schemas.character_schemas import CharacterExemplarIn, CharacterExemplarUpdate
from tldw_Server_API.app.core.Character_Chat.modules import persona_exemplar_embeddings as embeddings

pytestmark = pytest.mark.integration


@pytest.mark.asyncio
@pytest.mark.parametrize("cancel_update", [False, True], ids=["live-update", "cancelled-update"])
async def test_exemplar_delete_orders_after_pending_vector_publication(character_db, monkeypatch, cancel_update):
    char_id = character_db.add_character_card({"name": "Concurrent exemplar edits", "first_message": "Hello"})
    exemplar = character_db.add_character_exemplar(char_id, {"text": "Original exemplar"})
    exemplar_id = exemplar["id"]
    vectors = {exemplar_id: exemplar["text"]}
    loop = asyncio.get_running_loop()
    loop_thread = threading.get_ident()
    embedding_started = asyncio.Event()
    release_embedding = threading.Event()
    publication_finished = asyncio.Event()
    delete_entered = asyncio.Event()
    delete_threads = []

    def embed(texts, _config, _model):
        loop.call_soon_threadsafe(embedding_started.set)
        assert release_embedding.wait(timeout=10), "Test did not release the embedding worker"
        return [[1.0, 0.0] for _ in texts]

    def store(*, ids, texts, **_kwargs):
        vectors.update(zip(ids, texts, strict=True))
        loop.call_soon_threadsafe(publication_finished.set)

    def delete(*, ids, **_kwargs):
        delete_threads.append(threading.get_ident())
        for vector_id in ids:
            vectors.pop(vector_id, None)

    embeddings = characters_endpoint_module._persona_exemplar_embeddings
    index = SimpleNamespace(store_in_chroma=store, delete_from_collection=delete)
    monkeypatch.setattr(embeddings, "_load_embedding_helpers", lambda: (embed, dict))
    monkeypatch.setattr(embeddings, "_create_chroma_manager", lambda **_kwargs: index)

    async def delete_exemplar():
        delete_entered.set()
        return await characters_endpoint_module.delete_character_exemplar_endpoint(
            character_id=char_id, exemplar_id=exemplar_id, db=character_db
        )

    update = asyncio.create_task(characters_endpoint_module.update_character_exemplar_endpoint(
        update_data=CharacterExemplarUpdate(text="Edited exemplar"),
        character_id=char_id, exemplar_id=exemplar_id, db=character_db,
    ))
    tasks = [update]
    try:
        await asyncio.wait_for(embedding_started.wait(), timeout=5)
        if cancel_update:
            update.cancel()
        tasks.append(asyncio.create_task(delete_exemplar()))
        await asyncio.wait_for(delete_entered.wait(), timeout=5)
        # The delete task has entered its handler and run to its first suspension.
        pending_row = character_db.get_character_exemplar_by_id(char_id, exemplar_id)
        update_owns_worker = not update.done()
    finally:
        release_embedding.set()
        outcomes = await asyncio.wait_for(asyncio.gather(*tasks, return_exceptions=True), timeout=5)

    await asyncio.wait_for(publication_finished.wait(), timeout=5)
    assert vectors == {}, "An in-flight edit recreated the deleted exemplar's vector"
    assert pending_row is not None and pending_row["text"] == "Edited exemplar"
    assert update_owns_worker
    assert character_db.get_character_exemplar_by_id(char_id, exemplar_id) is None
    assert len(delete_threads) == 1 and delete_threads[0] != loop_thread
    if cancel_update:
        assert isinstance(outcomes[0], asyncio.CancelledError)
    else:
        assert outcomes[0].text == "Edited exemplar"
    assert not isinstance(outcomes[1], BaseException)


@pytest.mark.asyncio
async def test_exemplar_create_can_publish_while_another_collection_is_embedding(character_db, monkeypatch):
    slow_id = character_db.add_character_card({"name": "Slow exemplar collection", "first_message": "Hello"})
    other_id = character_db.add_character_card({"name": "Other exemplar collection", "first_message": "Hello"})
    loop = asyncio.get_running_loop()
    slow_started = asyncio.Event()
    release_slow = threading.Event()
    published = []

    def embed(texts, _config, _model):
        if texts == ["Slow exemplar"]:
            loop.call_soon_threadsafe(slow_started.set)
            assert release_slow.wait(timeout=15), "Test did not release the embedding worker"
        return [[1.0, 0.0] for _ in texts]

    def store(*, texts, **_kwargs):
        published.extend(texts)

    embeddings = characters_endpoint_module._persona_exemplar_embeddings
    monkeypatch.setattr(embeddings, "_load_embedding_helpers", lambda: (embed, dict))
    monkeypatch.setattr(embeddings, "_create_chroma_manager", lambda **_kwargs: SimpleNamespace(store_in_chroma=store))

    async def create_exemplar(character_id, text):
        return await characters_endpoint_module.create_character_exemplars_endpoint(
            character_id=character_id, exemplar_payload=CharacterExemplarIn(text=text), db=character_db
        )

    slow_create = asyncio.create_task(create_exemplar(slow_id, "Slow exemplar"))
    try:
        await asyncio.wait_for(slow_started.wait(), timeout=5)
        await asyncio.wait_for(create_exemplar(other_id, "Independent exemplar"), timeout=5)
        assert published == ["Independent exemplar"]
    finally:
        release_slow.set()
        await asyncio.wait_for(slow_create, timeout=5)


def _heartbeat(loop: asyncio.AbstractEventLoop) -> bool:
    """Wait for an unrelated callback on the ASGI loop while a synchronous hook is running."""
    beat = threading.Event()
    loop.call_soon_threadsafe(beat.set)
    return beat.wait(timeout=2)


class TestCharacterExemplarEndpoints:
    def _create_character(self, test_client, auth_headers, name: str) -> int:
        response = test_client.post(
            "/api/v1/characters/",
            json={
                "name": name,
                "description": "Character for exemplar endpoint tests",
                "personality": "Confident and concise",
                "first_message": "Hello there.",
            },
            headers=auth_headers,
        )
        assert response.status_code == 201
        return int(response.json()["id"])

    def test_character_exemplar_crud_and_search(self, test_client, auth_headers):
        char_id = self._create_character(test_client, auth_headers, "Exemplar API Character CRUD")

        create_response = test_client.post(
            f"/api/v1/characters/{char_id}/exemplars",
            json={
                "text": "Opening line for press challenge with measured confidence.",
                "source": {"type": "article", "url_or_id": "doc-1", "date": "2026-02-08"},
                "novelty_hint": "unknown",
                "labels": {
                    "emotion": "neutral",
                    "scenario": "press_challenge",
                    "rhetorical": ["opener", "emphasis"],
                    "register": "formal",
                },
                "safety": {"allowed": ["general"], "blocked": ["harmful"]},
                "rights": {"public_figure": True, "notes": "curated quote"},
            },
            headers=auth_headers,
        )

        assert create_response.status_code == 201
        created = create_response.json()
        exemplar_id = created["id"]
        assert created["character_id"] == char_id
        assert created["labels"]["scenario"] == "press_challenge"

        get_response = test_client.get(
            f"/api/v1/characters/{char_id}/exemplars/{exemplar_id}",
            headers=auth_headers,
        )
        assert get_response.status_code == 200
        assert get_response.json()["id"] == exemplar_id

        update_response = test_client.put(
            f"/api/v1/characters/{char_id}/exemplars/{exemplar_id}",
            json={
                "text": "Updated opener line for a media question.",
                "labels": {"emotion": "happy", "scenario": "press_challenge", "rhetorical": ["opener"]},
                "length_tokens": 10,
            },
            headers=auth_headers,
        )
        assert update_response.status_code == 200
        updated = update_response.json()
        assert updated["labels"]["emotion"] == "happy"
        assert updated["length_tokens"] == 10

        search_response = test_client.post(
            f"/api/v1/characters/{char_id}/exemplars/search",
            json={
                "query": "media question",
                "filter": {"emotion": "happy", "scenario": "press_challenge", "rhetorical": ["opener"]},
                "limit": 10,
                "offset": 0,
            },
            headers=auth_headers,
        )
        assert search_response.status_code == 200
        search_data = search_response.json()
        assert search_data["total"] >= 1
        assert any(item["id"] == exemplar_id for item in search_data["items"])

        delete_response = test_client.delete(
            f"/api/v1/characters/{char_id}/exemplars/{exemplar_id}",
            headers=auth_headers,
        )
        assert delete_response.status_code == 200

        missing_response = test_client.get(
            f"/api/v1/characters/{char_id}/exemplars/{exemplar_id}",
            headers=auth_headers,
        )
        assert missing_response.status_code == 404

    def test_character_exemplar_batch_create_and_debug_selection(self, test_client, auth_headers):
        char_id = self._create_character(test_client, auth_headers, "Exemplar API Character Batch")

        batch_response = test_client.post(
            f"/api/v1/characters/{char_id}/exemplars",
            json=[
                {
                    "text": "Quick opener for fan banter.",
                    "labels": {
                        "emotion": "happy",
                        "scenario": "fan_banter",
                        "rhetorical": ["opener"],
                    },
                },
                {
                    "text": "Closing line that keeps tone respectful.",
                    "labels": {
                        "emotion": "neutral",
                        "scenario": "small_talk",
                        "rhetorical": ["ender"],
                    },
                },
            ],
            headers=auth_headers,
        )

        assert batch_response.status_code == 201
        batch_items = batch_response.json()
        assert isinstance(batch_items, list)
        assert len(batch_items) == 2

        debug_response = test_client.post(
            f"/api/v1/characters/{char_id}/exemplars/select/debug",
            json={
                "user_turn": "Give me a quick fan-facing response.",
                "selection_config": {
                    "budget_tokens": 40,
                    "max_exemplar_tokens": 30,
                    "mmr_lambda": 0.7,
                },
            },
            headers=auth_headers,
        )

        assert debug_response.status_code == 200
        debug_data = debug_response.json()
        assert debug_data["budget_tokens"] <= 40
        assert len(debug_data["selected"]) >= 1
        assert len(debug_data["scores"]) == len(debug_data["selected"])

    def test_character_exemplar_search_filtering(self, test_client, auth_headers):
        char_id = self._create_character(test_client, auth_headers, "Exemplar API Character Filter")

        test_client.post(
            f"/api/v1/characters/{char_id}/exemplars",
            json={
                "text": "Boardroom guidance with measured tone.",
                "labels": {
                    "emotion": "neutral",
                    "scenario": "boardroom",
                    "rhetorical": ["emphasis"],
                },
            },
            headers=auth_headers,
        )
        test_client.post(
            f"/api/v1/characters/{char_id}/exemplars",
            json={
                "text": "Fan banter with upbeat energy.",
                "labels": {
                    "emotion": "happy",
                    "scenario": "fan_banter",
                    "rhetorical": ["opener"],
                },
            },
            headers=auth_headers,
        )

        search_response = test_client.post(
            f"/api/v1/characters/{char_id}/exemplars/search",
            json={
                "filter": {
                    "emotion": "neutral",
                    "scenario": "boardroom",
                    "rhetorical": ["emphasis"],
                },
                "limit": 10,
                "offset": 0,
            },
            headers=auth_headers,
        )

        assert search_response.status_code == 200
        payload = search_response.json()
        assert payload["total"] == 1
        assert len(payload["items"]) == 1
        assert payload["items"][0]["labels"]["scenario"] == "boardroom"

    def test_character_exemplar_search_includes_canonical_pagination(self, test_client, auth_headers) -> None:
        """Search responses expose canonical offset pagination while preserving legacy total."""
        char_id = self._create_character(test_client, auth_headers, "Exemplar API Character Pagination")

        for index in range(3):
            create_response = test_client.post(
                f"/api/v1/characters/{char_id}/exemplars",
                json={
                    "text": f"Pagination exemplar {index}",
                    "labels": {
                        "emotion": "neutral",
                        "scenario": "boardroom",
                        "rhetorical": ["opener"],
                    },
                },
                headers=auth_headers,
            )
            assert create_response.status_code == 201

        search_response = test_client.post(
            f"/api/v1/characters/{char_id}/exemplars/search",
            json={
                "filter": {"emotion": "neutral", "scenario": "boardroom"},
                "limit": 1,
                "offset": 1,
            },
            headers=auth_headers,
        )

        assert search_response.status_code == 200
        payload = search_response.json()
        assert payload["total"] == 3
        assert len(payload["items"]) == 1
        assert payload["pagination"] == {
            "mode": "offset",
            "limit": 1,
            "offset": 1,
            "total": 3,
            "has_more": True,
            "next_offset": 2,
        }

    def test_character_exemplar_debug_selection_can_use_embedding_scores(
        self,
        test_client,
        auth_headers,
        monkeypatch,
    ):
        char_id = self._create_character(test_client, auth_headers, "Exemplar API Character Embedding Debug")

        lexical_create = test_client.post(
            f"/api/v1/characters/{char_id}/exemplars",
            json={
                "text": "board meeting strategy budget plan",
                "labels": {
                    "emotion": "neutral",
                    "scenario": "boardroom",
                    "rhetorical": ["opener"],
                },
            },
            headers=auth_headers,
        )
        assert lexical_create.status_code == 201
        lexical_id = lexical_create.json()["id"]

        semantic_create = test_client.post(
            f"/api/v1/characters/{char_id}/exemplars",
            json={
                "text": "generic reply with sparse lexical overlap",
                "labels": {
                    "emotion": "neutral",
                    "scenario": "boardroom",
                    "rhetorical": ["emphasis"],
                },
            },
            headers=auth_headers,
        )
        assert semantic_create.status_code == 201
        semantic_id = semantic_create.json()["id"]

        observed: dict[str, str] = {}

        def _fake_embedding_scores(user_turn: str, candidates: list[dict], **kwargs):
            assert user_turn
            observed["model_id_override"] = str(kwargs.get("model_id_override"))
            observed["user_id"] = str(kwargs.get("user_id"))
            observed["character_id"] = str(kwargs.get("character_id"))
            candidate_ids = {str(item.get("id")) for item in candidates}
            assert lexical_id in candidate_ids
            assert semantic_id in candidate_ids
            return {
                lexical_id: 0.0,
                semantic_id: 1.0,
            }

        monkeypatch.setattr(
            "tldw_Server_API.app.core.Character_Chat.modules.persona_exemplar_embeddings.score_exemplars_with_embeddings",
            _fake_embedding_scores,
        )

        debug_response = test_client.post(
            f"/api/v1/characters/{char_id}/exemplars/select/debug",
            json={
                "user_turn": "Need boardroom guidance on strategy and budget.",
                "selection_config": {
                    "budget_tokens": 80,
                    "max_exemplar_tokens": 60,
                    "mmr_lambda": 0.9,
                    "use_embedding_scores": True,
                    "embedding_model_id": "stub:embedding-model",
                },
            },
            headers=auth_headers,
        )

        assert debug_response.status_code == 200
        payload = debug_response.json()
        assert payload["selected"]
        assert payload["selected"][0]["id"] == semantic_id
        assert observed["model_id_override"] == "stub:embedding-model"
        assert observed["user_id"]
        assert observed["character_id"] == str(char_id)

    def test_character_exemplar_debug_selection_embedding_failure_falls_back(
        self,
        test_client,
        auth_headers,
        monkeypatch,
    ):
        char_id = self._create_character(test_client, auth_headers, "Exemplar API Character Embedding Fallback")

        create_response = test_client.post(
            f"/api/v1/characters/{char_id}/exemplars",
            json={
                "text": "press response that should still be selectable",
                "labels": {
                    "emotion": "neutral",
                    "scenario": "press_challenge",
                    "rhetorical": ["opener"],
                },
            },
            headers=auth_headers,
        )
        assert create_response.status_code == 201

        def _raise_embedding_error(user_turn: str, candidates: list[dict], **kwargs):  # noqa: ARG001
            raise RuntimeError("embedding backend unavailable")

        monkeypatch.setattr(
            "tldw_Server_API.app.core.Character_Chat.modules.persona_exemplar_embeddings.score_exemplars_with_embeddings",
            _raise_embedding_error,
        )

        debug_response = test_client.post(
            f"/api/v1/characters/{char_id}/exemplars/select/debug",
            json={
                "user_turn": "How should I answer this press question?",
                "selection_config": {
                    "budget_tokens": 80,
                    "max_exemplar_tokens": 60,
                    "mmr_lambda": 0.7,
                    "use_embedding_scores": True,
                },
            },
            headers=auth_headers,
        )

        assert debug_response.status_code == 200
        payload = debug_response.json()
        assert payload["selected"]

    def test_character_exemplar_search_can_use_hybrid_embedding_rerank(
        self,
        test_client,
        auth_headers,
        monkeypatch,
    ):
        char_id = self._create_character(test_client, auth_headers, "Exemplar API Character Hybrid Search")

        lexical_create = test_client.post(
            f"/api/v1/characters/{char_id}/exemplars",
            json={
                "text": "board meeting strategy budget plan",
                "labels": {
                    "emotion": "neutral",
                    "scenario": "boardroom",
                    "rhetorical": ["opener"],
                },
            },
            headers=auth_headers,
        )
        assert lexical_create.status_code == 201
        lexical_id = lexical_create.json()["id"]

        semantic_create = test_client.post(
            f"/api/v1/characters/{char_id}/exemplars",
            json={
                "text": "generic reply with sparse lexical overlap",
                "labels": {
                    "emotion": "neutral",
                    "scenario": "boardroom",
                    "rhetorical": ["emphasis"],
                },
            },
            headers=auth_headers,
        )
        assert semantic_create.status_code == 201
        semantic_id = semantic_create.json()["id"]

        observed: dict[str, str] = {}

        def _fake_embedding_scores(user_turn: str, candidates: list[dict], **kwargs):
            assert user_turn
            observed["model_id_override"] = str(kwargs.get("model_id_override"))
            observed["user_id"] = str(kwargs.get("user_id"))
            observed["character_id"] = str(kwargs.get("character_id"))
            candidate_ids = {str(item.get("id")) for item in candidates}
            assert lexical_id in candidate_ids
            assert semantic_id in candidate_ids
            return {
                lexical_id: 0.0,
                semantic_id: 1.0,
            }

        monkeypatch.setattr(
            "tldw_Server_API.app.core.Character_Chat.modules.persona_exemplar_embeddings.score_exemplars_with_embeddings",
            _fake_embedding_scores,
        )

        search_response = test_client.post(
            f"/api/v1/characters/{char_id}/exemplars/search",
            json={
                "query": "board meeting strategy budget plan",
                "use_embedding_scores": True,
                "embedding_model_id": "stub:hybrid-search",
                "limit": 10,
                "offset": 0,
            },
            headers=auth_headers,
        )

        assert search_response.status_code == 200
        payload = search_response.json()
        assert payload["items"]
        assert payload["items"][0]["id"] == semantic_id
        assert observed["model_id_override"] == "stub:hybrid-search"
        assert observed["user_id"]
        assert observed["character_id"] == str(char_id)

    def test_character_exemplar_crud_triggers_embedding_sync_hooks(
        self,
        test_client,
        auth_headers,
        monkeypatch,
    ):
        char_id = self._create_character(test_client, auth_headers, "Exemplar API Character Embedding Sync")

        loop = test_client.portal.call(asyncio.get_running_loop)
        beats = []
        observed: dict[str, list] = {"upserts": [], "deletes": []}

        def _fake_upsert(**kwargs):
            beats.append(_heartbeat(loop))
            observed["upserts"].append(kwargs)
            raise RuntimeError("optional index unavailable")

        def _fake_delete(**kwargs):
            beats.append(_heartbeat(loop))
            observed["deletes"].append(kwargs)
            return len(kwargs.get("exemplar_ids") or [])

        monkeypatch.setattr(
            "tldw_Server_API.app.core.Character_Chat.modules.persona_exemplar_embeddings.upsert_character_exemplar_embeddings",
            _fake_upsert,
        )
        monkeypatch.setattr(
            "tldw_Server_API.app.core.Character_Chat.modules.persona_exemplar_embeddings.delete_character_exemplar_embeddings",
            _fake_delete,
        )

        create_response = test_client.post(
            f"/api/v1/characters/{char_id}/exemplars",
            json={
                "text": "Embedding sync create exemplar.",
                "labels": {"emotion": "neutral", "scenario": "press_challenge", "rhetorical": ["opener"]},
            },
            headers=auth_headers,
        )
        assert create_response.status_code == 201
        exemplar_id = str(create_response.json()["id"])

        update_response = test_client.put(
            f"/api/v1/characters/{char_id}/exemplars/{exemplar_id}",
            json={
                "text": "Embedding sync update exemplar.",
                "labels": {"emotion": "happy", "scenario": "fan_banter", "rhetorical": ["emphasis"]},
            },
            headers=auth_headers,
        )
        assert update_response.status_code == 200

        delete_response = test_client.delete(
            f"/api/v1/characters/{char_id}/exemplars/{exemplar_id}",
            headers=auth_headers,
        )
        assert delete_response.status_code == 200

        assert beats == [True, True, True]
        assert len(observed["upserts"]) == 2
        assert len(observed["deletes"]) == 1
        assert observed["deletes"][0]["character_id"] == char_id
        assert observed["deletes"][0]["exemplar_ids"] == [exemplar_id]

    def test_batch_failure_rolls_back_before_embedding_sync(self, test_client, auth_headers, character_db, monkeypatch):
        char_id = self._create_character(test_client, auth_headers, "Atomic exemplar batch")
        path = f"/api/v1/characters/{char_id}/exemplars"
        payload = [{"text": text} for text in ("First", "Second", "Third")]
        observed = []

        def sync_after_commit(**kwargs):
            ids = [row["id"] for row in kwargs["exemplars"]]
            observed.append((ids, character_db.get_connection().in_transaction))
            raise RuntimeError("Embedding service offline")

        monkeypatch.setattr(
            characters_endpoint_module._persona_exemplar_embeddings,
            "upsert_character_exemplar_embeddings",
            sync_after_commit,
        )
        with monkeypatch.context() as patch:
            # The second real insert hits the primary key of the first.
            duplicate_id = character_db._generate_uuid()
            patch.setattr(character_db, "_generate_uuid", lambda: duplicate_id)
            failed = test_client.post(path, json=payload, headers=auth_headers)

        assert failed.status_code == 409
        assert character_db.list_character_exemplars(char_id) == []
        assert observed == []
        retried = test_client.post(path, json=payload, headers=auth_headers)
        assert retried.status_code == 201
        created = retried.json()
        assert [row["text"] for row in created] == ["First", "Second", "Third"]
        created_ids = [row["id"] for row in created]
        assert observed == [(created_ids, False)]
        assert set(created_ids) == {row["id"] for row in character_db.list_character_exemplars(char_id)}

    @pytest.mark.parametrize("fallback", ["no-owner", "empty-scores", "scorer-unavailable"])
    def test_hybrid_fallback_matches_exact_filtered_pages(
        self,
        test_client,
        auth_headers,
        character_db,
        monkeypatch,
        fallback,
    ):
        char_id = self._create_character(test_client, auth_headers, "Paged exemplar fallback")
        with character_db.transaction():
            for i in range(251):
                character_db.add_character_exemplar(
                    char_id,
                    {
                        "text": f"Citrine catalog {i:03d}",
                        "emotion": "happy",
                        "rhetorical": ["opener"] if i < 250 else ["other"],
                    },
                )
        if fallback == "no-owner":
            monkeypatch.setattr(characters_endpoint_module, "_resolve_exemplar_embedding_user_id", lambda db: None)
        else:

            def score(*args, **kwargs):
                if fallback == "scorer-unavailable":
                    raise RuntimeError("Vector service unavailable")
                return {}

            monkeypatch.setattr(
                characters_endpoint_module._persona_exemplar_embeddings, "score_exemplars_with_embeddings", score
            )

        path = f"/api/v1/characters/{char_id}/exemplars/search"
        for offset in (0, 199, 200, 240, 260):
            request = {
                "query": "Citrine",
                "filter": {"emotion": "happy", "rhetorical": ["opener"]},
                "limit": 10,
                "offset": offset,
            }
            lexical = test_client.post(path, json=request, headers=auth_headers)
            hybrid = test_client.post(path, json={**request, "use_embedding_scores": True}, headers=auth_headers)
            assert lexical.status_code == hybrid.status_code == 200
            page = lexical.json()
            assert page["total"] == 250
            assert page["pagination"]["has_more"] == (offset + 10 < 250)
            assert page["pagination"]["next_offset"] == (offset + 10 if offset + 10 < 250 else None)
            assert hybrid.json() == page

    @pytest.mark.parametrize("mode", ["hit", "miss", "unavailable"])
    def test_search_and_debug_scoring_leave_the_loop_responsive(self, test_client, auth_headers, monkeypatch, mode):
        loop = test_client.portal.call(asyncio.get_running_loop)
        character = self._create_character(test_client, auth_headers, f"Search {mode}")
        path = f"/api/v1/characters/{character}/exemplars"
        monkeypatch.setattr(embeddings, "upsert_character_exemplar_embeddings", lambda **kwargs: 0)
        rows = [{"text": "Boardroom advice"}, {"text": "A semantic answer"}]
        created = test_client.post(path, json=rows, headers=auth_headers)
        assert created.status_code == 201
        lexical, semantic = [row["id"] for row in created.json()]
        beats = []
        batches = []

        def index(**kwargs):
            beats.append(_heartbeat(loop))
            return {lexical: 0.0, semantic: 1.0} if mode == "hit" else {}

        def embed(texts, *_args):
            batches.append(texts)
            beats.append(_heartbeat(loop))
            return [[-1.0, 0.0] if text == rows[0]["text"] else [1.0, 0.0] for text in texts]

        monkeypatch.setattr(embeddings, "score_exemplars_with_vector_index", index)
        helpers = (None, None) if mode == "unavailable" else (embed, lambda: {})
        monkeypatch.setattr(embeddings, "_load_embedding_helpers", lambda: helpers)
        response = test_client.post(
            path + "/search", json={"query": "Boardroom", "use_embedding_scores": True}, headers=auth_headers
        )
        assert response.status_code == 200, response.text
        assert response.json()["items"][0]["id"] == (lexical if mode == "unavailable" else semantic)
        debug = test_client.post(
            path + "/select/debug",
            json={"user_turn": "Boardroom", "selection_config": {"use_embedding_scores": True}},
            headers=auth_headers,
        )
        assert debug.status_code == 200, debug.text
        assert debug.json()["selected"] and debug.json()["scores"]
        assert len(batches) == (2 if mode == "miss" else 0)
        assert beats == [True] * (2 + len(batches))


async def test_cancelled_search_drains_worker_before_releasing_capacity(character_db, monkeypatch):
    app = FastAPI()
    app.include_router(characters_endpoint_module.router, prefix="/characters")
    app.dependency_overrides[characters_endpoint_module.get_chacha_db_for_user] = lambda: character_db
    character = character_db.add_character_card({"name": "Cancel", "system_prompt": "Respond."})
    row = character_db.add_character_exemplar(character, {"text": "Boardroom advice"})
    url = f"/characters/{character}/exemplars/search"
    loop = asyncio.get_running_loop()
    entered = asyncio.Event()
    release = threading.Event()
    finished = threading.Event()
    limiter = current_default_thread_limiter()
    initial = limiter.borrowed_tokens

    def slow(*_args, **_kwargs):
        loop.call_soon_threadsafe(entered.set)
        release.wait(timeout=10)
        finished.set()
        return {row["id"]: 1.0}

    monkeypatch.setattr(embeddings, "score_exemplars_with_embeddings", slow)
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        payload = {"query": "Boardroom", "use_embedding_scores": True}
        task = asyncio.create_task(client.post(url, json=payload))
        try:
            await asyncio.wait_for(entered.wait(), timeout=10)
            task.cancel()
            await asyncio.sleep(0)
            draining = not task.done() and not finished.is_set()
            held = limiter.borrowed_tokens
        finally:
            release.set()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert draining and finished.is_set()
        assert held > initial
        assert limiter.borrowed_tokens == initial
        assert (await client.post(url, json=payload)).status_code == 200
