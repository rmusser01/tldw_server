"""Immutable Research publication and indexed access to named artifact versions."""

import hashlib
import json
import sqlite3
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Barrier

import pytest

from tldw_Server_API.app.core.DB_Management.ResearchSessionsDB import ResearchPhaseChangedError, ResearchSessionsDB
from tldw_Server_API.app.core.Research.artifact_store import ResearchArtifactStore
from tldw_Server_API.app.core.Research.service import ResearchService


@pytest.fixture
def research(tmp_path):
    db = ResearchSessionsDB(tmp_path / "research.db")
    session = db.create_session(
        owner_user_id="1", query="sources", source_policy="balanced", autonomy_mode="autonomous", limits_json={}
    )
    store = ResearchArtifactStore(base_dir=tmp_path / "outputs", db=db)
    service = ResearchService(research_db_path=db.db_path, outputs_dir=store.base_dir, job_manager=None)
    return db, session, store, service


def write_plan(store, session, value):
    return store.write_json(
        owner_user_id="1",
        session_id=session.id,
        artifact_name="plan.json",
        payload={"value": value},
        phase=session.phase,
        job_id=None,
    )


def test_independent_writers_keep_both_checksums_and_events(research):
    db, session, store, _ = research
    ready = Barrier(2)

    def publish(value):
        writer = ResearchArtifactStore(base_dir=store.base_dir, db=ResearchSessionsDB(db.db_path))
        ready.wait(timeout=10)
        return write_plan(writer, session, value)

    with ThreadPoolExecutor(max_workers=2) as workers:
        rows = list(workers.map(publish, ["first", "second"]))
    assert {r.artifact_version for r in rows} == {1, 2}
    assert len({r.storage_path for r in rows}) == 2
    for row, value in zip(rows, ["first", "second"], strict=True):
        content = Path(row.storage_path).read_bytes()
        assert json.loads(content) == {"value": value}
        assert row.checksum == hashlib.sha256(content).hexdigest()
        assert row.byte_size == len(content)
    events = db.list_run_events_after(owner_user_id="1", session_id=session.id, after_id=0)
    assert [e.event_payload["artifact_version"] for e in events if e.event_type == "artifact"] == [1, 2]


@pytest.mark.parametrize("failure", ["stage", "cancel", "event"])
def test_failed_publication_keeps_previous_bytes_and_manifest(research, monkeypatch, failure):
    db, session, store, _ = research
    baseline = write_plan(store, session, "committed")
    path = Path(baseline.storage_path)
    if failure == "stage":

        def interrupt(staging_path, content):
            with staging_path.open("wb") as stream:
                stream.write(content[:4])
            raise OSError("staging interrupted")

        monkeypatch.setattr(Path, "write_bytes", interrupt)
        expected = OSError
    elif failure == "cancel":
        db.bind_phase_writer(session, lambda: None)
        install = store._write_bytes_atomically

        def cancel(target, content):
            install(target, content)
            ResearchSessionsDB(db.db_path).update_control_state(session.id, control_state="cancel_requested")

        monkeypatch.setattr(store, "_write_bytes_atomically", cancel)
        expected = ResearchPhaseChangedError
    else:
        with db._transaction() as conn:
            conn.execute("""CREATE TRIGGER abort_event BEFORE INSERT ON research_run_events
                            BEGIN SELECT RAISE(ABORT, 'event write interrupted'); END""")
        expected = sqlite3.IntegrityError
    with pytest.raises(expected):
        write_plan(store, session, "uncommitted")
    assert db.list_artifacts(session.id) == [baseline]
    assert set(path.parent.iterdir()) == {path}
    assert hashlib.sha256(path.read_bytes()).hexdigest() == baseline.checksum
    assert store.read_json(session_id=session.id, artifact_name="plan.json") == {"value": "committed"}


@pytest.mark.parametrize("relative", [True, False])
@pytest.mark.parametrize("leaf", ["plan.json", f"plan.v2.{'a' * 32}.json"])
def test_legacy_session_directory_read_survives_new_publication(research, tmp_path, monkeypatch, relative, leaf):
    db, session, store, service = research
    monkeypatch.chdir(tmp_path)
    path = store.base_dir / "research" / session.id / leaf
    path.parent.mkdir(parents=True)
    content = b'{"value": "legacy"}'
    path.write_bytes(content)
    db.record_artifact(
        session_id=session.id,
        artifact_name="plan.json",
        artifact_version=2,
        storage_path=str(path.relative_to(tmp_path) if relative else path),
        content_type="application/json",
        byte_size=len(content),
        checksum=hashlib.sha256(content).hexdigest(),
        phase=session.phase,
    )
    assert store.read_json(session_id=session.id, artifact_name="plan.json") == {"value": "legacy"}
    assert service.get_artifact(owner_user_id="1", session_id=session.id, artifact_name="plan.json")["content"] == {
        "value": "legacy"
    }
    assert write_plan(store, session, "new").artifact_version == 3
    assert path.read_bytes() == content


def test_named_reads_and_version_allocation_use_one_indexed_row(research, monkeypatch):
    db, session, store, service = research
    older = write_plan(store, session, "old")
    latest = write_plan(store, session, "latest")
    # Existing databases allow duplicate versions. Later creation time wins, then original insertion order.
    with db._transaction() as conn:
        conn.execute("UPDATE research_artifacts SET created_at = '2026-01-03' WHERE id = ?", (latest.id,))
        # Use the older version's path so a wrong tie-breaker returns observably different bytes.
        conn.executemany(
            """INSERT INTO research_artifacts
               (id, session_id, artifact_name, artifact_version, storage_path, content_type,
                byte_size, checksum, phase, job_id, created_at)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            [
                (
                    f"extra-{i}",
                    session.id,
                    f"other-{i}",
                    3,
                    older.storage_path,
                    older.content_type,
                    older.byte_size,
                    older.checksum,
                    session.phase,
                    None,
                    older.created_at,
                )
                for i in range(512)
            ]
            + [
                (
                    key,
                    session.id,
                    "plan.json",
                    2,
                    older.storage_path,
                    older.content_type,
                    older.byte_size,
                    older.checksum,
                    session.phase,
                    None,
                    date,
                )
                for key, date in [("tied", "2026-01-03"), ("different-date", "2026-01-02")]
            ],
        )
        conn.execute("ANALYZE")

    statements = []
    converted_ids = []
    real_connect = db._connect
    convert = db._artifact_from_row

    def observed_connect():
        conn = real_connect()
        conn.set_trace_callback(statements.append)
        return conn

    def observed_row(row):
        if row is not None:
            converted_ids.append(row["id"])
        return convert(row)

    monkeypatch.setattr(db, "_connect", observed_connect)
    monkeypatch.setattr(ResearchSessionsDB, "_artifact_from_row", staticmethod(observed_row))
    monkeypatch.setattr(service, "_db_for_user", lambda _owner: db)
    read = {"session_id": session.id, "artifact_name": "plan.json"}
    assert store.read_json(**read) == {"value": "latest"}
    assert service.get_artifact(owner_user_id="1", **read) == {
        "artifact_name": "plan.json",
        "content_type": "application/json",
        "content": {"value": "latest"},
    }
    assert converted_ids == [latest.id, latest.id]
    queries = [s for s in statements if s.lstrip().upper().startswith("SELECT") and "FROM research_artifacts" in s]
    assert len(queries) == 2
    with db._transaction() as conn:
        for sql in queries:
            details = [row["detail"] for row in conn.execute("EXPLAIN QUERY PLAN " + sql)]
            assert any("idx_research_artifacts_session (session_id=? AND artifact_name=?)" in d for d in details)

    converted_ids.clear()
    assert store.read_json(session_id=session.id, artifact_name="bundle.json") is None
    with pytest.raises(KeyError, match="bundle.json"):
        service.get_artifact(owner_user_id="1", session_id=session.id, artifact_name="bundle.json")
    with pytest.raises(KeyError):
        service.get_artifact(owner_user_id="2", **read)
    assert converted_ids == []
    published = write_plan(store, session, "next")
    assert published.artifact_version == 3
    assert converted_ids == [latest.id, published.id]
    snapshot = service.get_stream_snapshot(owner_user_id="1", session_id=session.id)
    plans = [a for a in snapshot.artifacts if a.artifact_name == "plan.json"]
    assert len(snapshot.artifacts) == 513
    assert [a.model_dump() for a in plans] == [
        {
            "artifact_name": "plan.json",
            "artifact_version": 3,
            "content_type": "application/json",
            "phase": session.phase,
            "job_id": None,
        }
    ]
