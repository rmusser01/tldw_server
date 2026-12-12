"""Native Jobs rotation under repeated bounded ticks and explicit admin continuation."""

import base64
import json
import os

import pytest
from fastapi.testclient import TestClient

from tldw_Server_API.app.core.Jobs.manager import JobManager
from tldw_Server_API.app.core.Security.crypto import decrypt_json_blob_with_key, encrypt_json_blob_with_key
from tldw_Server_API.app.services.jobs_crypto_rotate_service import run_jobs_crypto_rotate
from tldw_Server_API.tests.Jobs.test_jobs_resource_admission_sqlite import sql

pytestmark = pytest.mark.jobs


@pytest.fixture(params=["sqlite", pytest.param("postgres", marks=pytest.mark.pg_jobs)])
def case(request, monkeypatch, tmp_path):
    if request.param == "postgres":
        manager = JobManager(backend="postgres", db_url=request.getfixturevalue("jobs_pg_dsn"))
    else:
        monkeypatch.delenv("JOBS_DB_URL", raising=False)
        monkeypatch.setenv("JOBS_DB_PATH", str(tmp_path / "rotation.db"))
        manager = JobManager()
    keys = {name: base64.b64encode(os.urandom(32)).decode() for name in ("old", "new", "other")}
    for name in ("old", "new"):
        monkeypatch.setenv(f"JOBS_CRYPTO_ROTATE_{name.upper()}_KEY", keys[name])
    for name, value in {
        "domain": "rotate",
        "queue": "default",
        "job_type": "work",
        "fields": "payload",
        "batch": "2",
    }.items():
        monkeypatch.setenv(f"JOBS_CRYPTO_ROTATE_{name.upper()}", value)

    def envelope(kind, label):
        if kind == "plain":
            return {"label": label}
        if kind == "invalid":
            return {"_encrypted": {"_enc": "aesgcm:v1", "ct": "broken"}}
        env = encrypt_json_blob_with_key({"label": label}, keys["old" if kind == "bare" else kind])
        assert env is not None
        return env if kind == "bare" else {"_encrypted": env}

    def seed(name, payload, result, domain="rotate", queue="default", job_type="work"):
        row = manager.create_job(domain=domain, queue=queue, job_type=job_type, owner_user_id="1", payload={})
        marker = "?::jsonb" if manager.backend == "postgres" else "?"
        sql(
            manager,
            f"UPDATE jobs SET payload={marker}, result={marker} WHERE id=?",  # nosec B608
            (json.dumps(envelope(payload, name)), json.dumps(envelope(result, name)), row["id"]),
        )
        return row["id"]

    ids = {
        "plain": seed("plain", "plain", "old"),
        "current": seed("current", "new", "new"),
        "first": seed("first", "old", "bare"),
        "unreadable": seed("unreadable", "other", "invalid"),
        "legacy": seed("legacy", "bare", "old"),
        "invalid": seed("invalid", "invalid", "plain"),
        "tail": seed("tail", "old", "plain"),
        "domain": seed("domain", "old", "old", domain="elsewhere"),
        "queue": seed("queue", "old", "old", queue="high"),
        "type": seed("type", "old", "old", job_type="another"),
    }
    return manager, keys, ids


def snapshot(manager):
    return {
        row["id"]: {k: json.loads(v) if isinstance(v, str) else v for k, v in row.items() if k in ("payload", "result")}
        for row in sql(manager, "SELECT id, payload, result FROM jobs ORDER BY id", rows=True)
    }


async def run_ticks(count):
    class Ticks:
        def is_set(self):
            return self.remaining == 0

        async def wait(self):
            self.remaining -= 1

    ticks = Ticks()
    ticks.remaining = count
    await run_jobs_crypto_rotate(ticks)


@pytest.mark.asyncio
async def test_service_restarts_and_finishes_scoped_selected_fields(case, monkeypatch):
    manager, keys, ids = case
    before = snapshot(manager)
    await run_ticks(2)
    middle = snapshot(manager)
    assert middle[ids["first"]]["payload"] != before[ids["first"]]["payload"]
    assert middle[ids["legacy"]] == before[ids["legacy"]]
    await run_ticks(6)  # A new running service begins at the first page.
    after = snapshot(manager)
    monkeypatch.setenv("WORKFLOWS_ARTIFACT_ENC_KEY", keys["new"])
    monkeypatch.delenv("JOBS_CRYPTO_SECONDARY_KEY", raising=False)
    for name in ("first", "legacy", "tail"):
        assert manager.get_job(ids[name])["payload"] == {"label": name}
        assert decrypt_json_blob_with_key(after[ids[name]]["payload"]["_encrypted"], keys["old"]) is None
    assert middle[ids["first"]] == after[ids["first"]]
    for name, job_id in ids.items():
        assert after[job_id]["result"] == before[job_id]["result"]
        if name not in ("first", "legacy", "tail"):
            assert after[job_id] == before[job_id]
    await run_ticks(6)
    assert snapshot(manager) == after


def test_admin_continuation_counts_selected_eligible_rows_and_preserves_dry_runs(case, monkeypatch):
    from tldw_Server_API.tests.Jobs.test_jobs_admin_endpoints_sqlite import _client

    manager, keys, ids = case
    before = snapshot(manager)
    app, headers = _client(monkeypatch)
    body = {
        "old_key_b64": keys["old"],
        "new_key_b64": keys["new"],
        "domain": "rotate",
        "queue": "default",
        "job_type": "work",
        "fields": ["payload", "result"],
        "limit": 2,
    }
    with TestClient(app, headers=headers) as client:
        for dry_run, expected in ((True, [1, 1, 1, 1]), (False, [1, 1, 1, 1]), (True, [0, 0, 0, 0])):
            after_id = None
            for pos, affected in enumerate(expected):
                response = client.post(
                    "/api/v1/jobs/crypto/rotate",
                    headers={"X-Confirm": "true"},
                    json={**body, "dry_run": dry_run, "after_id": after_id},
                )
                assert response.status_code == 200, response.text
                data = response.json()
                assert data["affected"] == affected
                after_id = data["next_after_id"]
                assert after_id == [ids["current"], ids["unreadable"], ids["invalid"], None][pos]
            if dry_run and any(expected):
                assert snapshot(manager) == before
    after = snapshot(manager)
    for name in ("domain", "queue", "type", "current", "invalid", "unreadable"):
        assert after[ids[name]] == before[ids[name]]
    assert decrypt_json_blob_with_key(after[ids["plain"]]["result"]["_encrypted"], keys["new"]) == {"label": "plain"}


def test_equivalent_keys_do_not_rewrite_either_envelope_shape(case):
    manager, keys, _ = case
    before = snapshot(manager)
    args = {"old_key_b64": keys["old"], "new_key_b64": keys["old"], "fields": ["payload", "result"]}
    assert manager.rotate_encryption_keys(**args, dry_run=True) == 0
    assert manager.rotate_encryption_keys(**args) == 0
    assert snapshot(manager) == before


@pytest.mark.parametrize("dry_run", [True, False])
def test_invalid_keys_fail_without_claiming_a_page(case, dry_run):
    manager, keys, _ = case
    before = snapshot(manager)
    for old, new in (("invalid", keys["new"]), (keys["old"], "invalid")):
        with pytest.raises(ValueError, match="key"):
            manager.rotate_encryption_keys(
                old_key_b64=old, new_key_b64=new, fields=["payload"], dry_run=dry_run, limit=1
            )
    assert snapshot(manager) == before


def test_failed_replacement_rolls_back_prior_rows_and_retries_same_page(case, monkeypatch):
    from tldw_Server_API.app.core.Jobs import manager as manager_module

    manager, keys, _ = case
    before = snapshot(manager)
    args = {
        "domain": "rotate",
        "queue": "default",
        "job_type": "work",
        "fields": ["payload", "result"],
        "old_key_b64": keys["old"],
        "new_key_b64": keys["new"],
        "limit": 7,
    }
    with monkeypatch.context() as patch:

        def occasionally_fails(plain, key):
            return None if plain == {"label": "first"} else encrypt_json_blob_with_key(plain, key)

        patch.setattr(manager_module, "encrypt_json_blob_with_key", occasionally_fails)
        with pytest.raises(ValueError, match="encrypt"):
            manager.rotate_encryption_keys(**args)
    assert snapshot(manager) == before
    assert manager.rotate_encryption_keys(**args) == 4


@pytest.mark.pg_jobs
@pytest.mark.asyncio
async def test_configured_service_processes_owner_scoped_postgres_jobs(_workflow_pg_case_factory, monkeypatch):
    case = _workflow_pg_case_factory()
    old, new = (base64.b64encode(os.urandom(32)).decode() for _ in range(2))
    monkeypatch.setenv("JOBS_CRYPTO_ROTATE_OLD_KEY", old)
    monkeypatch.setenv("JOBS_CRYPTO_ROTATE_NEW_KEY", new)
    monkeypatch.setenv("JOBS_CRYPTO_ROTATE_DOMAIN", "rotate")
    monkeypatch.setenv("JOBS_DB_URL", case.manager.db_url)
    monkeypatch.setenv("WORKFLOWS_ARTIFACT_ENC_KEY", old)
    monkeypatch.setenv("JOBS_ENCRYPT_ROTATE", "true")
    with case.installer.scoped_rls_context(is_admin=True, domain_allowlist=None, owner_user_id=None):
        ids = [
            case.installer.create_job(
                domain="rotate", queue="default", job_type="work", owner_user_id=owner, payload={"owner": owner}
            )["id"]
            for owner in ("a", "b")
        ]
    with case.manager.scoped_rls_context(is_admin=False, domain_allowlist="rotate", owner_user_id="a"):
        assert (
            case.manager.rotate_encryption_keys(old_key_b64=old, new_key_b64=new, fields=["payload"], dry_run=True) == 1
        )
        await run_ticks(1)
        assert case.manager.get_job(ids[1]) is None
    monkeypatch.setenv("WORKFLOWS_ARTIFACT_ENC_KEY", new)
    monkeypatch.delenv("JOBS_CRYPTO_SECONDARY_KEY", raising=False)
    for job_id, owner in zip(ids, ("a", "b"), strict=True):
        with case.manager.scoped_rls_context(is_admin=False, domain_allowlist="rotate", owner_user_id=owner):
            assert case.manager.get_job(job_id)["payload"] == {"owner": owner}


@pytest.mark.asyncio
async def test_unknown_service_field_does_not_broaden_rotation(case, monkeypatch):
    manager, _, _ = case
    before = snapshot(manager)
    monkeypatch.setenv("JOBS_CRYPTO_ROTATE_FIELDS", "unknown")
    await run_ticks(5)
    assert snapshot(manager) == before


def test_admin_rotation_leaves_request_loop_available(case, monkeypatch):
    import asyncio
    import threading
    from concurrent.futures import ThreadPoolExecutor

    from tldw_Server_API.tests.Jobs.test_jobs_admin_endpoints_sqlite import _client

    _, keys, _ = case
    app, headers = _client(monkeypatch)
    entered, release = threading.Event(), threading.Event()

    def gated_page(*args, **kwargs):
        entered.set()
        assert release.wait(5), "request loop remained blocked during the rotation page"
        return 0, None

    monkeypatch.setattr(JobManager, "rotate_encryption_keys_page", gated_page)
    with TestClient(app, headers=headers) as client, ThreadPoolExecutor(max_workers=1) as worker:
        pending = worker.submit(
            client.post,
            "/api/v1/jobs/crypto/rotate",
            json={
                "old_key_b64": keys["old"],
                "new_key_b64": keys["new"],
                "dry_run": True,
            },
        )
        assert entered.wait(5)
        try:
            # The portal shares the mounted app's event loop with the pending request.
            client.portal.call(asyncio.sleep, 0)
        finally:
            release.set()
        assert pending.result().status_code == 200


@pytest.mark.pg_jobs
def test_postgres_page_continues_after_discovered_jobs_are_pruned(jobs_pg_dsn, monkeypatch):
    from contextlib import closing

    from tldw_Server_API.tests.Jobs.test_jobs_resource_lifecycle import record_sql

    manager = JobManager(backend="postgres", db_url=jobs_pg_dsn)
    old, new = (base64.b64encode(os.urandom(32)).decode() for _ in range(2))
    monkeypatch.setenv("WORKFLOWS_ARTIFACT_ENC_KEY", old)
    monkeypatch.setenv("JOBS_ENCRYPT_ROTATE", "true")
    ids = [
        manager.create_job(domain="rotate", queue="default", job_type="work", owner_user_id="a", payload={"n": n})["id"]
        for n in range(3)
    ]
    removed = False

    def prune_before_lock(query):
        nonlocal removed
        if not removed and "FROM jobs WHERE" in query and "FOR UPDATE" in query:
            with closing(manager._connect()) as other, other:
                other.execute("DELETE FROM jobs WHERE id=ANY(%s)", (ids[:2],))
            removed = True

    record_sql(manager, monkeypatch, before_execute=prune_before_lock)
    args = {"old_key_b64": old, "new_key_b64": new, "fields": ["payload"], "limit": 2}
    assert manager.rotate_encryption_keys_page(**args) == (0, ids[1])
    assert removed
    assert manager.rotate_encryption_keys_page(**args, after_id=ids[1]) == (1, None)
