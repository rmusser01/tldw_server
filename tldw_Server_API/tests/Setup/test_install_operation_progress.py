"""Installer progress remains visible while persistence is unavailable."""

import json
from concurrent.futures import ThreadPoolExecutor
from threading import Event
from types import SimpleNamespace

import pytest

from tldw_Server_API.app.core.Setup import install_manager as manager
from tldw_Server_API.app.core.Setup.install_schema import InstallPlan


@pytest.mark.parametrize("failed_save", ["no_path", 1, 2])
@pytest.mark.parametrize("terminal", ["completed", "failed"])
def test_latest_progress_survives_failed_publication(tmp_path, monkeypatch, failed_save, terminal):
    path = tmp_path / manager.STATUS_FILENAME
    monkeypatch.setattr(manager, "_candidate_status_dirs", lambda: [tmp_path])
    monkeypatch.setattr(manager, "_resolve_status_file", lambda: None if failed_save == "no_path" else path)
    monkeypatch.setattr(manager, "_LATEST_STATUS_DATA", None)
    write = manager._write_json_file_atomically
    attempts = 0

    def sometimes_write(target, data):
        nonlocal attempts
        attempts += 1
        if isinstance(failed_save, int) and attempts >= failed_save:
            raise OSError("read-only disk")
        write(target, data)

    monkeypatch.setattr(manager, "_write_json_file_atomically", sometimes_write)
    status = manager.InstallationStatus(InstallPlan())
    assert manager.get_install_status_snapshot()["status"] == "in_progress"
    status.step("assets", "completed")
    assert manager.get_install_status_snapshot()["steps"][0]["name"] == "assets"
    if terminal == "failed":
        status.fail("model unavailable")
    else:
        status.complete()
    snapshot = manager.get_install_status_snapshot()
    assert snapshot["status"] == terminal
    assert snapshot["errors"] == (["model unavailable"] if terminal == "failed" else [])
    snapshot["steps"].clear()
    assert manager.get_install_status_snapshot()["steps"]


def test_concurrent_disk_reader_observes_whole_snapshots_after_restart(tmp_path, monkeypatch):
    path = tmp_path / manager.STATUS_FILENAME
    monkeypatch.setattr(manager, "_candidate_status_dirs", lambda: [tmp_path])
    monkeypatch.setattr(manager, "_resolve_status_file", lambda: path)
    monkeypatch.setattr(manager, "_LATEST_STATUS_DATA", None)
    status = manager.InstallationStatus(InstallPlan())
    entered, release = Event(), Event()
    replace = manager.os.replace

    def paused_replace(source, target):
        entered.set()
        assert release.wait(5)
        replace(source, target)

    monkeypatch.setattr(manager.os, "replace", paused_replace)
    with ThreadPoolExecutor() as workers:
        task = workers.submit(status.complete)
        try:
            assert entered.wait(5)
            assert json.loads(path.read_text())["status"] == "in_progress"
        finally:
            release.set()
        task.result(5)
    monkeypatch.setattr(manager, "_LATEST_STATUS_DATA", None)
    assert manager.get_install_status_snapshot()["status"] == "completed"


def test_older_writer_cannot_replace_newer_legacy_install_on_disk_or_in_memory(tmp_path, monkeypatch):
    monkeypatch.setattr(manager, "_candidate_status_dirs", lambda: [tmp_path])
    monkeypatch.setattr(manager, "_LATEST_STATUS_DATA", None)
    old = manager.InstallationStatus(InstallPlan())
    newer = manager.InstallationStatus(InstallPlan())
    newer.step("newer", "completed")
    old.fail("late failure from the previous run")
    for restart in (False, True):
        if restart:
            monkeypatch.setattr(manager, "_LATEST_STATUS_DATA", None)
        status = manager.get_install_status_snapshot()
        assert status["started_at"] == newer.data["started_at"]
        assert status["status"] == "in_progress"


def test_receipt_survives_unreadable_directory_after_acceptance(tmp_path, monkeypatch):
    from tldw_Server_API.app.core.Setup.readiness_store import SetupReadinessStore

    root = SetupReadinessStore(tmp_path / "readiness.json")
    root.start_operation({"operation_id": "accepted", "operation_status": "queued", "status": "provisioning",
                          "last_provision": {"operation_id": "accepted"}})
    receipts = tmp_path / "readiness.json.operations"
    moved = tmp_path / "temporarily-unmounted"
    receipts.rename(moved)
    receipts.write_text("mount unavailable")
    root.apply_install_progress({"operation_id": "accepted", "status": "failed", "errors": ["failed step"]})
    assert root.operation_status("accepted")["operation_status"] == "failed"
    assert root.operation_status()["errors"] == ["failed step"]
    receipts.unlink()
    moved.rename(receipts)
    root.operation_status("accepted")
    assert SetupReadinessStore(root.path).operation_status("accepted")["operation_status"] == "failed"


def test_out_of_order_steps_and_terminal_updates_preserve_completed_receipt(tmp_path):
    from tldw_Server_API.app.core.Setup.readiness_store import SetupReadinessStore

    store = SetupReadinessStore(tmp_path / "readiness.json")
    store.start_operation({"operation_id": "a", "operation_status": "queued", "status": "provisioning"})
    def publish(status, steps):
        store.apply_install_progress({"operation_id": "a", "status": status, "steps": steps})
    publish("in_progress", ["one", "two"])
    publish("in_progress", ["one"])
    assert store.operation_status("a")["last_provision"]["install_status"]["steps"] == ["one", "two"]
    publish("completed", ["one", "two"])
    publish("in_progress", [])
    publish("failed", [])
    assert store.operation_status("a")["operation_status"] == "completed"


def test_interrupted_and_pre_upgrade_operations_are_recoverable(tmp_path):
    from tldw_Server_API.app.core.Setup.readiness_store import SetupReadinessStore

    store = SetupReadinessStore(tmp_path / "readiness.json")
    for owner in (None, [1, 0]):
        store.save({"operation_id": "interrupted", "operation_status": "running", "status": "provisioning",
                    "operation_owner": owner, "last_provision": {"operation_id": "interrupted"}})
        status = store.operation_status("interrupted")
        assert status["operation_status"] == "failed"
        assert "submit provisioning again" in status["errors"][0]


def test_later_explicit_verification_remains_the_global_readiness_result(tmp_path):
    from tldw_Server_API.app.core.Setup.readiness_store import SetupReadinessStore

    store = SetupReadinessStore(tmp_path / "readiness.json")
    store.start_operation({"operation_id": "one", "operation_status": "queued", "status": "provisioning"})
    store.apply_install_progress({"operation_id": "one", "status": "completed"})
    store.update(status="failed", last_verification={"status": "failed"})
    assert store.operation_status()["status"] == "failed"
    assert store.operation_status("one")["status"] == "ready"

def test_queued_operation_that_has_stopped_advancing_exposes_retry(tmp_path, monkeypatch):
    from tldw_Server_API.app.core.Setup import readiness_store

    store = readiness_store.SetupReadinessStore(tmp_path / "readiness.json")
    monkeypatch.setattr(readiness_store, "_utc_now", lambda: "2000-01-01T00:00:00+00:00")
    store.start_operation({"operation_id": "waiting", "operation_status": "queued", "status": "provisioning"})
    status = store.operation_status("waiting")
    assert status["operation_status"] == "queued"
    assert "submit provisioning again" in status["last_provision"]["recovery"]


@pytest.mark.parametrize("fails", [False, True])
def test_real_background_worker_publishes_only_its_operation(tmp_path, monkeypatch, fails):
    from tldw_Server_API.app.core.Setup import readiness_store

    store = readiness_store.SetupReadinessStore(tmp_path / "readiness.json")
    monkeypatch.setattr(readiness_store, "get_setup_readiness_store", lambda: store)
    monkeypatch.setattr(manager, "_resolve_status_file", lambda: None)
    monkeypatch.setattr(manager.audio_readiness_store, "get_audio_readiness_store", lambda: SimpleNamespace(update=lambda **fields: None))
    for name in ["_install_dependencies", "_install_stt", "_install_tts"]:
        monkeypatch.setattr(manager, name, lambda plan, status, errors: None)
    def install(plan, status, errors):
        status.step("local model", "in_progress")
        assert store.operation_status("test-run")["operation_status"] == "running"
        if fails:
            raise OSError("unavailable model")
        status.step("local model", "completed")
    monkeypatch.setattr(manager, "_install_embeddings", install)
    for op in ["test-run", "same-plan"]:
        store.start_operation({"operation_id": op, "operation_status": "queued", "status": "provisioning"})
    result = manager.execute_install_plan({"embeddings": {"huggingface": ["a/model"]}}, operation_id="test-run")
    expected = "failed" if fails else "completed"
    assert result["status"] == expected
    assert store.operation_status("test-run")["operation_status"] == expected
    assert store.operation_status("same-plan")["operation_status"] == "queued"
