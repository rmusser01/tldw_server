"""Exercise chunk publication through the mounted endpoint on independent native DB sessions."""

from concurrent.futures import ThreadPoolExecutor
from threading import Event

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from tldw_Server_API.app.api.v1.API_Deps.auth_deps import get_auth_principal
from tldw_Server_API.app.api.v1.API_Deps.DB_Deps import get_media_db_for_user
from tldw_Server_API.app.api.v1.endpoints.media import reprocess
from tldw_Server_API.app.core import Chunking
from tldw_Server_API.app.core.AuthNZ.User_DB_Handling import User, get_request_user
from tldw_Server_API.app.core.DB_Management.DB_Manager import mark_media_as_processed
from tldw_Server_API.app.core.DB_Management.media_db.errors import ConflictError, DatabaseError, InputError
from tldw_Server_API.app.core.DB_Management.media_db.native_class import MediaDatabase
from tldw_Server_API.app.core.DB_Management.scope_context import scoped_context
from tldw_Server_API.app.core.Embeddings import ChromaDB_Library, media_embeddings
from tldw_Server_API.tests.Media.test_media_reprocess_endpoint import _principal_override


@pytest.fixture(params=["sqlite", "postgres"])
def stores(request, tmp_path, monkeypatch):
    monkeypatch.setenv("USER_DB_BASE_DIR", str(tmp_path))
    backend = request.getfixturevalue("pg_restricted_backend") if request.param == "postgres" else None
    path = tmp_path / "media.db"
    with scoped_context(user_id=1, is_admin=False):
        writer = MediaDatabase(db_path=path, client_id="1", backend=backend)
        reader = MediaDatabase(db_path=path, client_id="1", backend=backend, existing_only=True)
        try:
            media_id, _, _ = writer.add_media_with_keywords(
                title="Existing source", media_type="document", content="Original content.", owner_user_id=1
            )
            writer.process_unvectorized_chunks(media_id, [{"chunk_text": "Prior generation", "chunk_index": 0}])
            mark_media_as_processed(db_instance=writer, media_id=media_id)
            writer.update_media_reprocess_state(media_id, chunking_status="prior", reset_vector_processing=False)
            yield writer, reader, media_id
        finally:
            reader.close_connection()
            writer.close_connection()


@pytest.fixture
def endpoint(stores):
    writer, _, media_id = stores
    app = FastAPI()
    app.include_router(reprocess.router, prefix="/api/v1/media")

    async def scoped_db():
        with scoped_context(user_id=1, is_admin=False):
            try:
                yield writer
            finally:
                writer.close_connection()

    app.dependency_overrides[get_media_db_for_user] = scoped_db
    app.dependency_overrides[get_request_user] = lambda: User(id=1, username="tester", is_active=True)
    app.dependency_overrides[get_auth_principal] = _principal_override()

    def post(**options):
        # Each request has its own event loop and DB connection, including competing writers.
        with TestClient(app) as client:
            return client.post(f"/api/v1/media/{media_id}/reprocess", json=options)

    return post


def snapshot(db, media_id):
    row = db.get_media_by_id(media_id)
    chunks = db.get_unvectorized_chunks_in_range(media_id, 0, 100)
    sync_count = db.execute_query("SELECT COUNT(*) AS n FROM sync_log").fetchone()["n"]
    return row["version"], row["chunking_status"], row["vector_processing"], chunks, sync_count


def texts(state):
    return [chunk["chunk_text"] for chunk in state[3]]


def observe_embeddings(monkeypatch, reader, media_id):
    observations = []

    class Collection:
        def delete(self, **_kwargs):
            observations.append(("delete", snapshot(reader, media_id), _kwargs))

        def get(self, **_kwargs):
            return {"ids": []}

    class Manager:
        def __init__(self, **_kwargs):
            pass

        def get_or_create_collection(self, _name):
            return Collection()

    async def generate(**kwargs):
        observations.append(("generate", snapshot(reader, media_id), kwargs))
        return {"status": "success", "embedding_count": 1}

    monkeypatch.setattr(ChromaDB_Library, "ChromaDBManager", Manager)
    monkeypatch.setattr(media_embeddings, "generate_embeddings_for_media", generate)
    return observations


@pytest.mark.parametrize("failure", ["insert", "state"])
def test_failure_after_writes_keeps_previous_generation_and_skips_embeddings(stores, endpoint, monkeypatch, failure):
    writer, reader, media_id = stores
    original = snapshot(reader, media_id)
    monkeypatch.setattr(Chunking, "improved_chunking_process", lambda *_args: ["First", "Second"])
    effects = observe_embeddings(monkeypatch, reader, media_id)
    if failure == "insert":
        insert = writer._executemany_with_connection

        def fail_after_first_insert(conn, sql, params):
            insert(conn, sql, params[:1])
            raise DatabaseError("Injected second insert failure")

        monkeypatch.setattr(writer, "_executemany_with_connection", fail_after_first_insert)
    else:
        log = writer._log_sync_event

        def fail_after_state_update(conn, entity, *args):
            log(conn, entity, *args)
            if entity == "Media":
                raise DatabaseError("Injected media state failure")

        monkeypatch.setattr(writer, "_log_sync_event", fail_after_state_update)

    response = endpoint(generate_embeddings=True, embedding_provider="openai", force_regenerate_embeddings=True)
    assert response.status_code == 500  # nosec B101
    assert snapshot(reader, media_id) == original  # nosec B101
    assert effects == []  # nosec B101


def test_late_native_constraint_failure_allows_retry(stores, endpoint, monkeypatch):
    _, reader, media_id = stores
    original = snapshot(reader, media_id)
    chunks = [
        {"text": "First", "chunk_index": 0, "chunk_type": "body"},
        {"text": "Second", "chunk_index": 0, "chunk_type": "body"},
    ]
    monkeypatch.setattr(Chunking, "improved_chunking_process", lambda *_args: chunks)
    assert endpoint().status_code == 500  # nosec B101
    assert snapshot(reader, media_id) == original  # nosec B101
    chunks[1]["chunk_index"] = 1
    response = endpoint()
    assert response.status_code == 200, response.text  # nosec B101
    assert texts(snapshot(reader, media_id)) == ["First", "Second"]  # nosec B101


def test_reader_keeps_prior_generation_while_replacement_is_in_flight(stores, endpoint, monkeypatch):
    writer, reader, media_id = stores
    original = snapshot(reader, media_id)
    cleared, resume = Event(), Event()
    clear = writer.clear_unvectorized_chunks

    def paused_clear(item_id):
        result = clear(item_id)
        cleared.set()
        if not resume.wait(10):
            pytest.fail("Reader did not release the writer")
        return result

    monkeypatch.setattr(writer, "clear_unvectorized_chunks", paused_clear)
    monkeypatch.setattr(Chunking, "improved_chunking_process", lambda *_args: ["First", "Second"])
    with ThreadPoolExecutor(max_workers=1) as executor:
        pending = executor.submit(endpoint)
        try:
            assert cleared.wait(10)  # nosec B101
            while_writing = snapshot(reader, media_id)
        finally:
            resume.set()
        response = pending.result(timeout=10)

    assert response.status_code == 200, response.text  # nosec B101
    assert while_writing == original  # nosec B101
    saved = snapshot(reader, media_id)
    assert (texts(saved), saved[:3], saved[4] - original[4]) == (  # nosec B101
        ["First", "Second"],
        (original[0] + 1, "completed", original[2]),
        3,
    )


def test_concurrent_publishers_cannot_mix_chunk_generations(stores, endpoint, monkeypatch):
    writer, reader, media_id = stores
    first_cleared, second_ready, resume = Event(), Event(), Event()
    clear = writer.clear_unvectorized_chunks

    def pause_first_publisher(item_id):
        result = clear(item_id)
        if not first_cleared.is_set():
            first_cleared.set()
            if not resume.wait(10):
                pytest.fail("Second request did not start publishing")
        return result

    def chunk(_content, _options):
        if first_cleared.is_set():
            second_ready.set()
            return ["Second A", "Second B"]
        return ["First A", "First B"]

    monkeypatch.setattr(writer, "clear_unvectorized_chunks", pause_first_publisher)
    monkeypatch.setattr(Chunking, "improved_chunking_process", chunk)
    with ThreadPoolExecutor(max_workers=2) as requests:
        first = requests.submit(endpoint)
        try:
            assert first_cleared.wait(10)  # nosec B101
            second = requests.submit(endpoint)
            assert second_ready.wait(10)  # nosec B101
        finally:
            resume.set()
        assert (first.result(timeout=10).status_code, second.result(timeout=10).status_code) == (200, 409)  # nosec B101

    assert texts(snapshot(reader, media_id)) == ["First A", "First B"]  # nosec B101


@pytest.mark.parametrize("edit_content", [False, True], ids=["same-revision", "changed-content"])
def test_slow_reprocess_cannot_overwrite_winning_request(stores, endpoint, monkeypatch, edit_content):
    _, reader, media_id = stores
    computing, resume = Event(), Event()
    effects = observe_embeddings(monkeypatch, reader, media_id)

    def chunk(content, _options):
        if not computing.is_set():
            computing.set()
            if not resume.wait(10):
                pytest.fail("Winning request did not release the stale chunker")
            return ["Slow " + content]
        return ["Winner " + content, "Also winner"]

    monkeypatch.setattr(Chunking, "improved_chunking_process", chunk)
    with ThreadPoolExecutor(max_workers=1) as executor:
        stale = executor.submit(
            endpoint, generate_embeddings=True, embedding_provider="openai", force_regenerate_embeddings=True
        )
        try:
            assert computing.wait(10)  # nosec B101
            if edit_content:
                reader.apply_media_item_update(media_id=media_id, fields={"content": "New content."})
            winner = endpoint()
            winning_state = snapshot(reader, media_id)
        finally:
            resume.set()
        rejected = stale.result(timeout=10)

    assert winner.status_code == 200, winner.text  # nosec B101
    assert rejected.status_code == 409, rejected.text  # nosec B101
    assert snapshot(reader, media_id) == winning_state  # nosec B101
    assert texts(winning_state) == [
        "Winner " + ("New content." if edit_content else "Original content."),
        "Also winner",
    ]  # nosec B101
    assert effects == []  # nosec B101


@pytest.mark.parametrize("output", [[], [" ", {}], ["Replacement"]], ids=["empty", "normalized-empty", "nonempty"])
def test_embeddings_observe_committed_generation_and_state(stores, endpoint, monkeypatch, output):
    _, reader, media_id = stores
    monkeypatch.setattr(Chunking, "improved_chunking_process", lambda *_args: output)
    # A stale or hard-coded first generation must not satisfy the handoff.
    reserve = reprocess.reserve_media_generation
    previous = reserve("1", media_embeddings._user_embedding_config())
    reservations = []

    def record_generation(user_id, config):
        generation = reserve(user_id, config)
        reservations.append((user_id, generation))
        return generation

    monkeypatch.setattr(reprocess, "reserve_media_generation", record_generation)
    observations = observe_embeddings(monkeypatch, reader, media_id)
    response = endpoint(generate_embeddings=True, embedding_provider="openai", force_regenerate_embeddings=True)
    expected = ["Replacement"] if output == ["Replacement"] else []
    assert response.status_code == 200, response.text  # nosec B101
    assert (response.json()["chunks_created"], response.json()["embeddings_started"]) == (len(expected), True)  # nosec B101
    # Replacement belongs to the publisher. No eager deletion may precede it.
    assert [(operation, texts(state), state[1:3]) for operation, state, _ in observations] == [  # nosec B101
        ("generate", expected, ("completed", 0)),
    ]
    handoff = observations[0][2]
    assert handoff["media_id"] == media_id and handoff["user_id"] == "1"  # nosec B101 - pytest assertion
    assert reservations == [("1", handoff["media_generation"])]  # nosec B101 - pytest assertion
    assert handoff["media_generation"] > previous  # nosec B101 - pytest assertion


def test_blank_source_returns_422_before_changing_previous_chunks(stores, endpoint):
    _, reader, media_id = stores
    reader.apply_media_item_update(media_id=media_id, fields={"content": "   "})
    original = snapshot(reader, media_id)
    assert endpoint().status_code == 422  # nosec B101
    assert snapshot(reader, media_id) == original  # nosec B101


def test_invalid_replacement_is_rejected_without_losing_prior_chunks(stores):
    writer, _, media_id = stores
    prior = snapshot(writer, media_id)
    with pytest.raises(InputError):
        writer.update_media_reprocess_state(
            media_id,
            source_revision=(writer.get_media_by_id(media_id)["uuid"], prior[0]),
            replacement_chunks=[{"chunk_text": "Missing its index"}],
            chunking_status="completed",
            reset_vector_processing=False,
        )
    assert snapshot(writer, media_id) == prior  # nosec B101


def test_replaced_source_identity_cannot_publish_matching_version(stores):
    writer, _, media_id = stores
    prior = snapshot(writer, media_id)
    with pytest.raises(ConflictError):
        writer.update_media_reprocess_state(
            media_id,
            source_revision=("different-source", prior[0]),
            replacement_chunks=[],
            chunking_status="completed",
            reset_vector_processing=True,
        )
    assert snapshot(writer, media_id) == prior  # nosec B101


@pytest.mark.parametrize("failure", ["native-constraint", "after-state-write"])
def test_caller_can_catch_failed_publication_and_commit_other_work(stores, monkeypatch, failure):
    writer, reader, media_id = stores
    original = snapshot(reader, media_id)
    source = writer.get_media_by_id(media_id)
    chunks = [{"chunk_text": "First", "chunk_index": 0, "chunk_type": "body"}]
    if failure == "native-constraint":
        chunks.append({"chunk_text": "Duplicate", "chunk_index": 0, "chunk_type": "body"})
    else:
        log = writer._log_sync_event

        def fail_after_update(conn, entity, *args):
            log(conn, entity, *args)
            if entity == "Media":
                raise DatabaseError("Injected failure after writing the state")

        monkeypatch.setattr(writer, "_log_sync_event", fail_after_update)

    writer.execute_query("CREATE TABLE caller_work (value TEXT PRIMARY KEY)", commit=True)
    with writer.transaction() as conn:
        writer.execute_query("INSERT INTO caller_work VALUES (?)", ("before",), connection=conn)
        with pytest.raises(DatabaseError):
            writer.update_media_reprocess_state(
                media_id,
                source_revision=(source["uuid"], source["version"]),
                replacement_chunks=chunks,
                chunking_status="completed",
                reset_vector_processing=True,
            )
        writer.execute_query("INSERT INTO caller_work VALUES (?)", ("after",), connection=conn)
        inside = snapshot(writer, media_id)

    assert inside == original == snapshot(reader, media_id)  # nosec B101
    markers = reader.execute_query("SELECT value FROM caller_work ORDER BY value").fetchall()
    assert [row["value"] for row in markers] == ["after", "before"]  # nosec B101


@pytest.mark.parametrize("commit", [False, True], ids=["rollback", "commit"])
def test_successful_publication_waits_for_caller_commit(stores, commit):
    writer, reader, media_id = stores
    original = snapshot(reader, media_id)
    source = writer.get_media_by_id(media_id)
    try:
        with writer.transaction():
            writer.update_media_reprocess_state(
                media_id,
                source_revision=(source["uuid"], source["version"]),
                replacement_chunks=[{"chunk_text": "Replacement", "chunk_index": 0}],
                chunking_status="completed",
                reset_vector_processing=True,
            )
            candidate = snapshot(writer, media_id)
            assert snapshot(reader, media_id) == original  # nosec B101
            if not commit:
                raise ValueError("Caller rolls back")
    except ValueError as exc:
        assert str(exc) == "Caller rolls back"  # nosec B101

    assert texts(candidate) == ["Replacement"]  # nosec B101
    assert snapshot(reader, media_id) == (candidate if commit else original)  # nosec B101


def test_embeddings_only_do_not_reset_or_schedule_for_a_stale_source(stores, endpoint, monkeypatch):
    writer, reader, media_id = stores
    get_source = writer.get_media_by_id
    effects = observe_embeddings(monkeypatch, reader, media_id)
    committed = []

    def change_after_capture(item_id):
        captured = get_source(item_id)
        reader.apply_media_item_update(media_id=item_id, fields={"content": "New content."})
        committed.append(snapshot(reader, item_id))
        return captured

    monkeypatch.setattr(writer, "get_media_by_id", change_after_capture)
    response = endpoint(
        perform_chunking=False, generate_embeddings=True, embedding_provider="openai", force_regenerate_embeddings=True
    )
    assert response.status_code == 409, response.text  # nosec B101
    assert snapshot(reader, media_id) == committed[0]  # nosec B101
    assert effects == []  # nosec B101
