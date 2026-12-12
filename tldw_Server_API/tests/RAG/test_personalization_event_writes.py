"""Concurrency, atomic publication and legacy behavior for implicit RAG feedback."""

from __future__ import annotations

import json
import multiprocessing
import os
import threading
from pathlib import Path

import pytest

from tldw_Server_API.app.core.RAG.rag_service import user_personalization_store as storage
from tldw_Server_API.app.core.RAG.rag_service.user_personalization_store import UserPersonalizationStore


@pytest.fixture
def store(tmp_path, monkeypatch):
    monkeypatch.setenv("USER_DB_BASE_DIR", str(tmp_path))
    return UserPersonalizationStore("reader")


def _click(store, source):
    return store.record_event(
        event_type="click",
        doc_id="clicked",
        impression=["first", "clicked", "below"],
        message_id=source,
    )


def _write_from_worker(root, barrier, source):
    """Both workers hold the same initial snapshot before starting their writes."""
    os.environ["USER_DB_BASE_DIR"] = str(root)
    store = UserPersonalizationStore("reader")
    barrier.wait(timeout=30)
    _click(store, source)


@pytest.mark.integration
def test_distinct_processes_keep_both_events(store, tmp_path):
    ctx = multiprocessing.get_context("spawn")
    gate = ctx.Barrier(2)
    workers = [ctx.Process(target=_write_from_worker, args=(tmp_path, gate, label)) for label in ("one", "two")]
    try:
        for worker in workers:
            worker.start()
        for worker in workers:
            worker.join(timeout=45)
        assert [worker.exitcode for worker in workers] == [0, 0]
    finally:
        for worker in workers:
            if worker.is_alive():
                worker.terminate()
                worker.join(timeout=5)
    _check_both(store.path)


def _check_both(path: Path):
    data = json.loads(path.read_text(encoding="utf-8"))
    assert data["events"] == {"click": 2}
    assert data["priors"]["clicked"]["score"] == pytest.approx(0.4)
    assert data["pairs"] == {"clicked|first": 2}
    assert {item["message_id"] for item in data["event_log"]} == {"one", "two"}


def test_independent_instances_merge_latest_state(store):
    second = UserPersonalizationStore("reader")
    _click(store, "one")
    _click(second, "two")
    _check_both(store.path)


@pytest.mark.parametrize("stage", ["serialize", "replace", "flush"])
def test_interrupted_save_never_exposes_partial_history(store, monkeypatch, stage):
    _click(store, "one")
    before = store.path.read_bytes()
    old_files = set(store.path.parent.iterdir())

    def interrupted(*_):
        raise OSError("private storage path")

    with monkeypatch.context() as patch:
        if stage == "serialize":
            saved = store.record_event(event_type="click", doc_id="clicked", chunk_ids=[object()])
        else:
            patch.setattr(storage.os, "replace" if stage == "replace" else "fsync", interrupted)
            saved = _click(store, "lost")
    assert store.path.read_bytes() == before
    assert store._data == json.loads(before)
    assert set(store.path.parent.iterdir()) == old_files
    assert saved is False
    assert _click(store, "two") is True
    _check_both(store.path)


@pytest.mark.parametrize("broken", ['{"events":', "[]", '{"event_log":{}}', '{"pairs":null}'])
def test_bad_existing_file_is_left_for_recovery(store, broken):
    store.path.write_text(broken, encoding="utf-8")
    reader = UserPersonalizationStore("reader")
    assert reader.get_prior("clicked") == 0.0
    saved = _click(reader, "new")
    assert store.path.read_text(encoding="utf-8") == broken
    assert saved is False


def test_legacy_state_keeps_limits_recency_and_other_user_separate(store, monkeypatch):
    legacy = {
        "priors": {"clicked": {"score": 1.0, "last_updated": 100, "corpus": "old"}},
        "events": {"click": 7},
        "event_log": [{"rank": i} for i in range(200)],
        "extension": "preserved",
    }
    store.path.write_text(json.dumps(legacy), encoding="utf-8")
    monkeypatch.setenv("RAG_PERSONALIZATION_HALF_LIFE_DAYS", "1")
    monkeypatch.setattr(storage.time, "time", lambda: 86500)
    reader = UserPersonalizationStore("reader")
    assert reader.get_prior("clicked") == pytest.approx(0.5)
    ids = [str(i) for i in range(65)]
    assert reader.record_event(event_type="expand", doc_id="clicked", impression=ids, chunk_ids=ids)
    data = json.loads(store.path.read_bytes())
    assert data["events"] == {"click": 7, "expand": 1}
    assert data["extension"] == "preserved"
    assert data["pairs"] == {}
    assert len(data["event_log"]) == 200
    assert data["event_log"][0]["rank"] == 1
    assert data["event_log"][-1]["chunk_ids"] == data["event_log"][-1]["impression_list"] == ids[:50]
    assert reader.get_prior("clicked") == pytest.approx(1.1)
    other = UserPersonalizationStore("other")
    assert other.get_prior("clicked") == 0.0
    assert not other.path.exists()


@pytest.mark.asyncio
async def test_persistence_runs_off_loop(store, monkeypatch):
    from tldw_Server_API.app.core.RAG.rag_service.analytics_system import UnifiedFeedbackSystem

    system = UnifiedFeedbackSystem(enable_analytics=False)
    threads = []
    replace = os.replace

    def observe(*args, **kwargs):
        threads.append(threading.get_ident())
        return replace(*args, **kwargs)

    monkeypatch.setattr(storage.os, "replace", observe)
    await system.record_implicit_interaction(user_id="reader", query=None, doc_id="clicked", event_type="click")
    assert threads and threading.get_ident() not in threads
    assert json.loads(store.path.read_bytes())["events"] == {"click": 1}


def test_busy_owner_does_not_block_another_owner_or_discard_history(store, monkeypatch):
    assert _click(store, "one")
    before = store.path.read_bytes()
    monkeypatch.setattr(storage, "_LOCK_TIMEOUT", 0.0)
    with storage._event_lock(store.path):
        assert not _click(store, "rejected")
        assert _click(UserPersonalizationStore("other"), "independent")
    assert store.path.read_bytes() == before
    assert _click(store, "two")
    _check_both(store.path)


def test_unlock_error_after_publication_does_not_request_a_duplicate_retry(store, monkeypatch):
    def fail_unlock(_fd):
        raise OSError("unlock failed")

    monkeypatch.setattr(storage, "_release_platform_file_lock", fail_unlock)
    assert _click(store, "one") is True
    assert json.loads(store.path.read_bytes())["events"] == {"click": 1}
