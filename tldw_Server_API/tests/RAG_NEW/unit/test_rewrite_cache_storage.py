"""Persistence and ownership contracts for rewrite candidates."""

import json
import multiprocessing
from pathlib import Path
from types import SimpleNamespace

import pytest

from tldw_Server_API.app.core.AuthNZ import settings
from tldw_Server_API.app.core.RAG.rag_service import rewrite_cache as rc

pytestmark = pytest.mark.unit


def auth(monkeypatch, mode):
    monkeypatch.setattr(settings, "get_settings", lambda: SimpleNamespace(AUTH_MODE=mode, SINGLE_USER_FIXED_ID=41))


def legacy(query, values):
    return json.dumps({"cluster_id": rc._cluster_id(query), "rewrites": values}) + "\n"


def test_shared_override_partitions_identical_requests(tmp_path, monkeypatch):
    auth(monkeypatch, "multi_user")
    path = tmp_path / "shared.jsonl"
    path.write_text(legacy("topic", ["unattributed"]), encoding="utf-8")
    monkeypatch.setenv("RAG_REWRITE_CACHE_PATH", str(path))
    for uid in ("41", "42"):
        cache = rc.RewriteCache(user_id=uid)
        assert cache.get("topic") is None
        cache.put("topic", [uid])
        cache.put("topic", [uid], intent="question", corpus="notes", strategies=["synonym"])
    for uid in ("41", "42"):
        cache = rc.RewriteCache(user_id=uid)
        assert cache.get("topic") == [uid]
        assert cache.get("topic", intent="question", corpus="notes", strategies=["synonym"]) == [uid]
    with pytest.raises(ValueError):
        rc.RewriteCache(path=str(path))


def test_single_user_override_imports_once_for_configured_owner(tmp_path, monkeypatch):
    auth(monkeypatch, "single_user")
    path = tmp_path / "shared.jsonl"
    data = legacy("topic", ["old"]) + "bad record\n" + legacy("topic", ["last", "next"])
    path.write_text(data, encoding="utf-8")
    assert rc.RewriteCache(path=str(path), user_id="42").get("topic") is None
    cache = rc.RewriteCache(path=str(path), user_id="41")
    assert cache.get("topic") == ["last", "next"]
    cache.put("topic", ["next", "new"])
    assert path.read_text(encoding="utf-8") == data
    assert rc.RewriteCache(path=str(path)).get("topic") == ["last", "next", "new"]
    auth(monkeypatch, "multi_user")
    assert rc.RewriteCache(path=str(path), user_id="41").get("topic") is None


def test_default_owner_path_keeps_latest_legacy_entry_without_rescans(tmp_path, monkeypatch):
    auth(monkeypatch, "multi_user")
    monkeypatch.setenv("USER_DB_BASE_DIR", str(tmp_path))
    monkeypatch.delenv("RAG_REWRITE_CACHE_PATH", raising=False)
    path = Path(rc.RewriteCache(user_id="45").path)
    path.write_text(legacy("topic", ["old"]) * 500 + legacy("topic", ["new"]), encoding="utf-8")
    opened = []
    original = Path.open

    def record_open(source, *args, **kwargs):
        if source == path:
            opened.append(source)
        return original(source, *args, **kwargs)

    monkeypatch.setattr(Path, "open", record_open)
    cache = rc.RewriteCache(user_id="45")
    assert cache.get("topic") == ["new"]
    assert rc.RewriteCache(user_id="46").get("topic") is None
    for i in range(100):
        writer = rc.RewriteCache(user_id="45")
        writer.put("topic", [str(i), str(i)])
        assert writer.get("topic")
    assert opened == [path]
    assert cache.get("topic") == ["80", "81", "82", "83", "84"]
    before = cache.db_path.stat().st_size
    for _ in range(100):
        cache.put("topic", ["99"])
    assert cache.db_path.stat().st_size == before


def test_expiry_reclaims_other_keys_and_never_revives_old_candidates(tmp_path, monkeypatch):
    clock = [100.0]
    monkeypatch.setattr(rc, "time", SimpleNamespace(time=lambda: clock[0]))
    path = str(tmp_path / "cache")
    cache = rc.RewriteCache(path=path, user_id="1", ttl_hours=1)
    cache.put("abandoned", ["stale"])
    cache.put("updated", ["old"])
    clock[0] += 3000
    cache.put("live", ["recent"])
    clock[0] += 601
    cache.put("updated", ["replacement"])
    assert cache.get("updated") == ["replacement"]
    reopened = rc.RewriteCache(path=path, user_id="1")
    assert reopened.get("abandoned") is None
    assert reopened.get("live") == ["recent"]


def _process_write(path, value, barrier):
    cache = rc.RewriteCache(path=path, user_id="4")
    cache.get("topic")
    barrier.wait(timeout=30)
    cache.put("topic", [value])


def test_process_writers_merge_under_lock_and_existing_reader_sees_updates(tmp_path):
    path = str(tmp_path / "shared")
    ctx = multiprocessing.get_context("spawn")
    barrier = ctx.Barrier(2)
    observer = rc.RewriteCache(path=path, user_id="4")
    assert observer.get("topic") is None
    workers = [ctx.Process(target=_process_write, args=(path, name, barrier)) for name in ("a", "b")]
    for worker in workers:
        worker.start()
    try:
        for worker in workers:
            worker.join(timeout=45)
            assert worker.exitcode == 0
    finally:
        for worker in workers:
            if worker.is_alive():
                worker.terminate()
                worker.join(timeout=10)
    assert sorted(observer.get("topic") or []) == ["a", "b"]


def test_corrupt_history_does_not_block_remaining_entries_or_first_write(tmp_path, monkeypatch):
    auth(monkeypatch, "single_user")
    path = tmp_path / "legacy"
    invalid = json.dumps({"cluster_id": "bad", "rewrites": ["bad"], "last_used": "nan"})
    path.write_text(invalid + "\n" + legacy("q", ["retained"]), encoding="utf-8")
    cache = rc.RewriteCache(path=str(path))
    cache.put("new", ["stored"])
    reopened = rc.RewriteCache(path=str(path))
    assert reopened.get("q") == ["retained"]
    assert reopened.get("new") == ["stored"]


def test_expired_key_beyond_prune_page_cannot_revive(tmp_path, monkeypatch):
    auth(monkeypatch, "single_user")
    now = [100.0]
    monkeypatch.setattr(rc, "time", SimpleNamespace(time=lambda: now[0]))
    path = tmp_path / "legacy"
    path.write_text("".join(legacy(f"topic-{i}", ["old"]) for i in range(300)), encoding="utf-8")
    cache = rc.RewriteCache(path=str(path), ttl_hours=1)
    assert cache.get("topic-299") == ["old"]
    now[0] += 3601
    cache.put("topic-299", ["fresh"])
    assert cache.get("topic-299") == ["fresh"]
    assert cache.get("topic-0") is None
    reopened = rc.RewriteCache(path=str(path))
    assert reopened.get("topic-297") is None
