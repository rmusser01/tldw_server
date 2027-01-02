"""Wordcloud submissions contend through real ChaCha handles and the Writing API."""

import asyncio
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Barrier
from types import SimpleNamespace

import pytest
from fastapi import BackgroundTasks
from fastapi.responses import JSONResponse

from tldw_Server_API.app.api.v1.endpoints import writing
from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB

pytestmark = pytest.mark.integration
TEXT = "apple apple pear"
OPTIONS = {"algo_version": 1, "keep_numbers": False, "max_words": 100, "min_word_length": 3, "stopwords": None}
PUBLIC_ID = hashlib.sha256((TEXT + "\n" + json.dumps(OPTIONS, sort_keys=True)).encode()).hexdigest()


class AllowRequests:
    async def check_user_rate_limit(self, user_id: int, scope: str) -> tuple[bool, dict]:
        return True, {}


def submit(db: CharactersRAGDB) -> tuple[int, dict]:
    """Exercise the route's inline computation and normal response serialization."""
    response = asyncio.run(
        writing.create_wordcloud(
            writing.WritingWordcloudRequest(text=TEXT),
            BackgroundTasks(),
            db,
            AllowRequests(),
            SimpleNamespace(id=int(db.client_id)),
        )
    )
    if isinstance(response, JSONResponse):
        return response.status_code, json.loads(response.body)
    return 200, response.model_dump()


@pytest.mark.parametrize("state", ["ready", "failed", "running"])
def test_late_insert_preserves_existing_payload(tmp_path: Path, state: str) -> None:
    db = CharactersRAGDB(str(tmp_path / "writing.db"), client_id="101")
    try:
        db.add_writing_wordcloud_job(PUBLIC_ID, OPTIONS, input_chars=len(TEXT))
        db.set_writing_wordcloud_result(
            PUBLIC_ID,
            status=state,
            words=[{"text": "apple", "weight": 2}],
            meta={"input_chars": 16, "total_tokens": 3, "top_n": 1},
            error="failed" if state == "failed" else None,
        )
        before = db.get_writing_wordcloud(PUBLIC_ID)
        db.add_writing_wordcloud_job(PUBLIC_ID, {}, input_chars=0)
        assert db.get_writing_wordcloud(PUBLIC_ID) == before
    finally:
        db.close_connection()


@pytest.mark.parametrize("state", [None, "queued", "running", "failed"])
def test_concurrent_submissions_compute_once_after_restart(tmp_path: Path, monkeypatch, state) -> None:
    path = str(tmp_path / "writing.db")
    seed = CharactersRAGDB(path, client_id="101")
    if state:
        monkeypatch.setattr(seed.ctx, "utc_now_iso", lambda: "2000-01-01T00:00:00.000Z")
        seed.add_writing_wordcloud_job(PUBLIC_ID, OPTIONS, input_chars=len(TEXT), status=state)
    seed.close_connection()
    readers = Barrier(2)

    class RacingDB(CharactersRAGDB):
        first_read = True

        def get_writing_wordcloud(self, wordcloud_id):
            row = super().get_writing_wordcloud(wordcloud_id)
            if self.first_read:
                self.first_read = False
                readers.wait(timeout=10)
            return row

    def request(db):
        try:
            tasks = BackgroundTasks()
            response = writing._submit_wordcloud(db, TEXT, writing.WritingWordcloudOptions(), tasks)
            return response, tasks
        finally:
            db.close_connection()

    handles = [RacingDB(path, client_id="101") for _ in range(2)]
    try:
        with ThreadPoolExecutor(max_workers=2) as pool:
            responses = list(pool.map(request, handles))
        for response, _ in responses:
            assert response.status_code == 202
            body = json.loads(response.body)
            assert body["status"] == "queued" and body["id"] == PUBLIC_ID
        assert sum(len(tasks.tasks) for _, tasks in responses) == 1
        for _, tasks in responses:
            asyncio.run(tasks())
        code, cached = submit(seed)
        assert code == 200 and cached["cached"]
        assert cached["result"]["words"][0] == {"text": "apple", "weight": 2}
    finally:
        for db in [seed, *handles]:
            db.close_connection()


@pytest.mark.parametrize("state", ["queued", "running"])
def test_active_job_keeps_202_without_new_work(tmp_path: Path, state: str) -> None:
    db = CharactersRAGDB(str(tmp_path / "writing.db"), client_id="101")
    try:
        db.add_writing_wordcloud_job(PUBLIC_ID, OPTIONS, input_chars=len(TEXT), status=state)
        before = db.get_writing_wordcloud(PUBLIC_ID)
        code, response = submit(db)
        assert code == 202 and response["status"] == state
        assert db.get_writing_wordcloud(PUBLIC_ID) == before
    finally:
        db.close_connection()


def test_shared_postgres_keeps_identical_inputs_private(pg_restricted_backend) -> None:
    first = CharactersRAGDB(":memory:", client_id="101", backend=pg_restricted_backend)
    second = CharactersRAGDB(":memory:", client_id="202", backend=pg_restricted_backend)
    try:
        # Simulate a pre-upgrade record at its original unqualified hash.
        first.execute_query(
            "INSERT INTO writing_wordclouds (id, status, options_json, input_chars, client_id) "
            "VALUES (?, 'failed', ?, ?, ?)",
            (PUBLIC_ID, json.dumps(OPTIONS), len(TEXT), "101"),
            commit=True,
        )
        assert second.get_writing_wordcloud(PUBLIC_ID) is None
        for db in (first, second):
            code, result = submit(db)
            assert code == 200 and result["status"] == "ready" and result["id"] == PUBLIC_ID
            assert not result["cached"]
        assert first.add_writing_wordcloud_job(PUBLIC_ID, OPTIONS, input_chars=len(TEXT)) is None
        assert first.get_writing_wordcloud(PUBLIC_ID)["client_id"] == "101"
        assert second.get_writing_wordcloud(PUBLIC_ID)["client_id"] == "202"
    finally:
        first.close_connection()
        second.close_connection()


@pytest.mark.parametrize("stage", ["queued", "running"])
def test_abandoned_worker_cannot_overwrite_recovered_result(tmp_path, monkeypatch, stage):
    db = CharactersRAGDB(str(tmp_path / "writing.db"), client_id="101")
    try:
        with monkeypatch.context() as clock:
            clock.setattr(db.ctx, "utc_now_iso", lambda: "2000-01-01T00:00:00.000Z")
            stale = db.add_writing_wordcloud_job(PUBLIC_ID, OPTIONS, input_chars=len(TEXT), status=stage)
        tasks = BackgroundTasks()
        response = writing._submit_wordcloud(db, TEXT, writing.WritingWordcloudOptions(), tasks)
        assert response.status_code == 202 and len(tasks.tasks) == 1
        current = db.get_writing_wordcloud(PUBLIC_ID)["last_modified"]
        if stage == "queued":
            writing._run_wordcloud_job(db, PUBLIC_ID, "unwanted", writing.WritingWordcloudOptions(), stale)
            assert db.get_writing_wordcloud(PUBLIC_ID)["status"] == "queued"
            asyncio.run(tasks())
        else:
            running = db.set_writing_wordcloud_status(PUBLIC_ID, "running", expected_modified=current)
            for outcome in ("ready", "failed"):
                db.set_writing_wordcloud_result(PUBLIC_ID, status=outcome, words=[], expected_modified=stale)
                assert db.get_writing_wordcloud(PUBLIC_ID)["status"] == "running"
            db.set_writing_wordcloud_result(
                PUBLIC_ID, status="ready", words=[{"text": "apple", "weight": 2}], expected_modified=running
            )
        db.set_writing_wordcloud_result(PUBLIC_ID, status="failed", expected_modified=stale)
        latest = db.get_writing_wordcloud(PUBLIC_ID)
        assert latest["status"] == "ready" and latest["words"][0]["weight"] == 2
    finally:
        db.close_connection()


def test_sqlite_per_user_db_reads_and_reclaims_legacy_device_client_id(tmp_path) -> None:
    db_path = str(tmp_path / "writing.db")
    legacy = CharactersRAGDB(db_path, client_id="device-a")
    current = CharactersRAGDB(db_path, client_id="101")
    try:
        legacy.execute_query(
            "INSERT INTO writing_wordclouds (id, status, options_json, input_chars, client_id) "
            "VALUES (?, 'failed', ?, ?, ?)",
            (PUBLIC_ID, json.dumps(OPTIONS), len(TEXT), "device-a"),
            commit=True,
        )
        existing = current.get_writing_wordcloud(PUBLIC_ID)
        assert existing is not None and existing["status"] == "failed"
        code, result = submit(current)
        assert code == 200 and result["status"] == "ready" and result["id"] == PUBLIC_ID
        assert current.get_writing_wordcloud(PUBLIC_ID)["status"] == "ready"
    finally:
        legacy.close_connection()
        current.close_connection()
