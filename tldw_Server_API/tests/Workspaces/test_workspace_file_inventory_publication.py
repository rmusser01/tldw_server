"""Regression tests for workspace ignore policy and inventory publication."""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB
from tldw_Server_API.app.core.DB_Management.scope_context import scoped_context
from tldw_Server_API.app.core.Workspaces import root_binding_service
from tldw_Server_API.app.core.Workspaces.file_inventory_ignore import MAX_GITIGNORE_BYTES, build_inventory_ignore_policy
from tldw_Server_API.app.services import workspace_file_inventory_jobs_worker as worker
from tldw_Server_API.tests.Workspaces.test_workspace_file_inventory_api import (
    _inventory_client,
    _RecordingJobs,
    _workspace_with_root,
)
from tldw_Server_API.tests.Workspaces.test_workspace_file_inventory_api import db as db
from tldw_Server_API.tests.Workspaces.test_workspace_file_inventory_api import workspace_app as workspace_app

pytestmark = [pytest.mark.integration, pytest.mark.asyncio]
URL = "/api/v1/workspaces/ws-inventory/file-inventory"


def paths(store):
    return [row["relative_path"] for row in store.list_workspace_file_inventory_items("ws-inventory")["items"]]


async def test_policy_changes_invalidate_status_and_normal_enqueue(workspace_app, db, tmp_path, monkeypatch):
    root = tmp_path / "root"
    _workspace_with_root(db, root)
    db.workspace_store.upsert_workspace_primary_root(
        "ws-inventory",
        {"root_id": "root-1", "backend": "host_local", "metadata_json": {"ignore_patterns": ["*.private"]}},
    )
    monkeypatch.setattr(root_binding_service.config, "get_workspace_project_root_allowed_roots", lambda: (tmp_path,))
    for name in ("alpha.py", "bravo.py", "part.private", ".env"):
        (root / name).touch()
    ignore = root / ".gitignore"
    ignore.write_bytes(b"alpha.py\n#".ljust(MAX_GITIGNORE_BYTES, b"x"))
    jobs = _RecordingJobs()
    with _inventory_client(workspace_app, db, jobs=jobs) as client:
        assert client.post(f"{URL}/scan", json={}).status_code == 202  # nosec B101
        result = await worker.handle_workspace_file_inventory_job(jobs.created_jobs[-1], db=db)
        assert result["state"] == "current"  # nosec B101
        assert paths(db.workspace_store) == [".gitignore", "bravo.py"]  # nosec B101
        assert client.post(f"{URL}/scan", json={}).status_code == 200  # nosec B101
        ignore.write_text("bravo.py\n")
        status = client.get(f"{URL}/status").json()
        assert status["state"] == "stale" and status["stale"]  # nosec B101
        assert client.post(f"{URL}/scan", json={}).status_code == 202  # nosec B101
        result = await worker.handle_workspace_file_inventory_job(jobs.created_jobs[-1], db=db)
        assert result["state"] == "current"  # nosec B101
        assert paths(db.workspace_store) == [".gitignore", "alpha.py"]  # nosec B101
        assert client.get(f"{URL}/status").json()["state"] == "current"  # nosec B101
        assert len(jobs.created_jobs) == 2  # nosec B101
        assert str(root) not in str(jobs.created_jobs)  # nosec B101


@pytest.mark.parametrize(
    "case,code",
    [
        ("unsupported", "unsupported_gitignore_pattern"),
        ("oversized", "ignore_file_too_large"),
        ("unreadable", "ignore_file_unreadable"),
        ("symlink", "ignore_file_unreadable"),
        ("malformed", "malformed_gitignore_pattern"),
    ],
)
async def test_policy_problems_are_partial_bounded_and_redacted(workspace_app, db, tmp_path, monkeypatch, case, code):
    root = tmp_path / "root"
    _workspace_with_root(db, root)
    monkeypatch.setattr(root_binding_service.config, "get_workspace_project_root_allowed_roots", lambda: (tmp_path,))
    ordinary = root / "ordinary.py"
    ordinary.write_text("private content")
    (root / ".env").touch()
    policy = root / ".gitignore"
    if case == "symlink":
        policy.symlink_to(ordinary)
    elif case == "oversized":
        policy.write_bytes(b"x" * (MAX_GITIGNORE_BYTES + 1))
    elif case == "malformed":
        policy.write_bytes(b"\xff")
    else:
        policy.write_text("!sensitive-pattern\n!.env\n")
    opened = []
    original = os.open

    def record_open(path, flags, *args, **kwargs):
        if Path(path).name in {"ordinary.py", ".gitignore"}:
            opened.append(Path(path).name)
            if case == "unreadable":
                raise PermissionError
        return original(path, flags, *args, **kwargs)

    monkeypatch.setattr(os, "open", record_open)
    jobs = _RecordingJobs()
    with _inventory_client(workspace_app, db, jobs=jobs) as client:
        assert client.post(f"{URL}/scan", json={}).status_code == 202  # nosec B101
        result = await worker.handle_workspace_file_inventory_job(jobs.created_jobs[0], db=db)
        status = client.get(f"{URL}/status").json()
    assert result["state"] == status["state"] == "partial"  # nosec B101
    assert code in [diagnostic["code"] for diagnostic in status["diagnostics"]]  # nosec B101
    assert status["counts"]["diagnostics"] == len(status["diagnostics"])  # nosec B101
    assert "sensitive-pattern" not in str(status) and str(root) not in str(status)  # nosec B101
    assert ".env" not in paths(db.workspace_store)  # nosec B101
    assert "ordinary.py" not in opened  # nosec B101
    if case in {"symlink", "oversized"}:
        assert not opened  # nosec B101


@pytest.mark.parametrize("during_walk", [False, True])
async def test_ignore_changed_after_enqueue_cannot_publish(workspace_app, db, tmp_path, monkeypatch, during_walk):
    root = tmp_path / "root"
    _workspace_with_root(db, root)
    monkeypatch.setattr(root_binding_service.config, "get_workspace_project_root_allowed_roots", lambda: (tmp_path,))
    jobs = _RecordingJobs()
    (root / "work.py").touch()
    with _inventory_client(workspace_app, db, jobs=jobs) as client:
        client.post(f"{URL}/scan", json={})
        if during_walk:
            walk = worker.scan_workspace_file_inventory

            def mutate(*args, **kwargs):
                result = walk(*args, **kwargs)
                (root / ".gitignore").write_text("work.py")
                return result

            monkeypatch.setattr(worker, "scan_workspace_file_inventory", mutate)
        else:
            (root / ".gitignore").write_text("work.py")
        result = await worker.handle_workspace_file_inventory_job(jobs.created_jobs[0], db=db)
    assert result["state"] == "failed"  # nosec B101
    assert result["diagnostics"][0]["code"] == "ignore_policy_fingerprint_mismatch"  # nosec B101
    assert not paths(db.workspace_store)  # nosec B101


@pytest.fixture(params=["sqlite", pytest.param("postgres", marks=pytest.mark.postgres)])
def publication(request, tmp_path):
    """Use the same worker with each real ChaCha backend."""
    backend = request.getfixturevalue("pg_restricted_backend") if request.param == "postgres" else None
    with scoped_context(user_id=3023, is_admin=False):
        database = CharactersRAGDB(
            ":memory:" if backend else str(tmp_path / "owner.db"), client_id="3023", backend=backend
        )
        project = tmp_path / "project"
        root = _workspace_with_root(database, project)
        store = database.workspace_store
        policy = build_inventory_ignore_policy().fingerprint

        def job(number):
            scan = store.begin_workspace_file_inventory_scan("ws-inventory", "root-1", root["version"], policy)
            store.attach_workspace_file_inventory_job(scan["scan_id"], {"id": number})
            return {
                "id": number,
                "job_type": worker.WORKSPACE_FILE_INVENTORY_JOB_TYPE,
                "payload": {
                    key: scan[key]
                    for key in ("workspace_id", "root_id", "root_version", "scan_id", "ignore_policy_fingerprint")
                },
            }

        async def run(row):
            return await worker.handle_workspace_file_inventory_job(row, db=database, allowed_roots=[tmp_path])

        try:
            yield store, project, job, run
        finally:
            database.close_connection()


async def test_completion_failure_rolls_back_rows_and_replay_is_inert(publication, monkeypatch):
    store, project, job, run = publication
    (project / "old").touch()
    first = job(1)
    assert (await run(first))["state"] == "current"  # nosec B101
    (project / "old").unlink()
    (project / "new").touch()
    second = job(2)
    update = store._workspace_file_inventory_update_root_state

    def fail_before_commit(conn, **kwargs):
        if kwargs["state"] == "current":
            raise RuntimeError("injected publication failure")
        return update(conn, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(store, "_workspace_file_inventory_update_root_state", fail_before_commit)
        assert (await run(second))["state"] == "failed"  # nosec B101
    assert paths(store) == ["old"]  # nosec B101
    assert store.get_workspace_primary_root("ws-inventory")["file_inventory_state"] == "failed"  # nosec B101
    assert (await run(second))["state"] == "failed"  # nosec B101
    assert paths(store) == ["old"]  # nosec B101


@pytest.mark.parametrize("race", ["superseded", "bump", "rebind", "reacquired"])
async def test_stale_worker_cannot_publish_after_traversal(publication, monkeypatch, race):
    store, project, job, run = publication
    (project / "old").touch()
    pending = job(1)
    scan_id = pending["payload"]["scan_id"]
    scan = worker.scan_workspace_file_inventory

    def after_walk(*args, **kwargs):
        result = scan(*args, **kwargs)
        if race == "superseded":
            current = store.begin_workspace_file_inventory_scan("ws-inventory", "root-1", 1, "replacement")
            store.replace_workspace_file_inventory_items(
                "ws-inventory", "root-1", current["scan_id"], [{"relative_path": "winner"}], scan_coverage_complete=True
            )
            store.complete_workspace_file_inventory_scan(current["scan_id"], "current", {"files": 1}, [])
        elif race == "bump":
            store.update_workspace_project_root_state(
                "ws-inventory", "root-1", {"git_state": "clean"}, expected_version=1
            )
        elif race == "rebind":
            store.upsert_workspace_primary_root("ws-inventory", {"root_id": "replacement", "backend": "host_local"})
        else:
            store.mark_workspace_file_inventory_scanning(scan_id)
        return result

    monkeypatch.setattr(worker, "scan_workspace_file_inventory", after_walk)
    result = await run(pending)
    assert result["state"] == "failed"  # nosec B101
    assert paths(store) == (["winner"] if race == "superseded" else [])  # nosec B101
    status = store.get_workspace_file_inventory_status("ws-inventory")
    if race == "superseded":
        assert status["state"] == "current" and status["counts"]["files"] == 1  # nosec B101
        assert status["scan_id"] != scan_id  # nosec B101
        assert store.get_workspace_primary_root("ws-inventory")["file_inventory_state"] == "current"  # nosec B101
    elif race == "reacquired":
        assert status["state"] == "scanning"  # nosec B101
    elif race == "rebind":
        assert status["state"] == "not_started"  # nosec B101
    else:
        assert status["diagnostics"][0]["code"] == "root_version_mismatch"  # nosec B101


async def test_terminal_scan_cannot_be_reopened(publication):
    store, project, job, run = publication
    (project / "first").touch()
    row = job(1)
    first = await run(row)
    before = store.get_workspace_file_inventory_status("ws-inventory")
    (project / "second").touch()
    replayed = await run(row)
    assert replayed["counts"] == first["counts"]  # nosec B101
    assert replayed["items_written"] == 0  # nosec B101
    assert paths(store) == ["first"]  # nosec B101
    assert store.get_workspace_file_inventory_status("ws-inventory") == before  # nosec B101


async def test_unavailable_mount_does_not_read_policy_or_report_current(workspace_app, db, tmp_path, monkeypatch):
    from tldw_Server_API.app.core.Workspaces import file_inventory_ignore

    db.workspace_store.upsert_workspace("ws-inventory", "Sandbox", workspace_profile="project")
    store = db.workspace_store
    root = store.upsert_workspace_primary_root(
        "ws-inventory",
        {"root_id": "root-1", "backend": "sandbox_volume", "sandbox_volume_id": "volume-1", "root_state": "attached"},
    )
    scan = store.begin_workspace_file_inventory_scan(
        "ws-inventory", "root-1", root["version"], build_inventory_ignore_policy().fingerprint
    )
    store.complete_workspace_file_inventory_scan(scan["scan_id"], "current", {}, [])
    monkeypatch.setattr(file_inventory_ignore, "_read_root_gitignore", lambda *_: pytest.fail("unapproved policy read"))
    jobs = _RecordingJobs()
    with _inventory_client(workspace_app, db, jobs=jobs) as client:
        assert client.get(f"{URL}/status").json()["state"] == "stale"  # nosec B101
        assert client.post(f"{URL}/scan", json={}).status_code == 202  # nosec B101
        result = await worker.handle_workspace_file_inventory_job(jobs.created_jobs[0], db=db)
    assert result["state"] == "failed"  # nosec B101
    assert result["diagnostics"][0]["code"] == "sandbox_mount_not_ready"  # nosec B101


async def test_same_tick_scan_reuse_only_considers_most_recent_request(publication, monkeypatch):
    store, _, job, _ = publication
    monkeypatch.setattr(store._ctx, "utc_now_iso", lambda: "2026-06-03T00:00:00.000Z")
    first = job(1)
    store.begin_workspace_file_inventory_scan("ws-inventory", "root-1", 1, "other-policy")
    latest = job(2)
    assert latest["payload"]["scan_id"] != first["payload"]["scan_id"]  # nosec B101
    assert store.get_workspace_file_inventory_status("ws-inventory")["scan_id"] == latest["payload"]["scan_id"]  # nosec B101


async def test_retry_enqueue_failure_cannot_fail_a_claimed_job(publication):
    store, _, job, _ = publication
    row = job(1)
    scan_id = row["payload"]["scan_id"]
    claimed = store.mark_workspace_file_inventory_scanning(scan_id, payload=row["payload"], job=row)
    store.mark_workspace_file_inventory_enqueue_failed(scan_id, [{"code": "job_enqueue_failed"}])
    replay = store.attach_workspace_file_inventory_job(scan_id, row)
    assert (replay["state"], replay["version"]) == ("scanning", claimed["version"])  # nosec B101
    assert store.get_workspace_primary_root("ws-inventory")["file_inventory_state"] == "scanning"  # nosec B101


async def test_root_policy_metadata_is_bounded(db, tmp_path):
    from tldw_Server_API.app.core.Workspaces.file_inventory_ignore import resolve_inventory_ignore_policy

    root = _workspace_with_root(db, tmp_path / "root")
    root["metadata_json"] = '{"ignore_patterns":["' + "x" * MAX_GITIGNORE_BYTES + '"]}'
    _, policy = resolve_inventory_ignore_policy(root, allowed_roots=[tmp_path])
    assert policy.diagnostics[0]["code"] == "invalid_workspace_patterns"  # nosec B101
