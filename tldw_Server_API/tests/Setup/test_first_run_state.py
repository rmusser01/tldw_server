import json
import multiprocessing
import os
import time
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from tldw_Server_API.app.core.exceptions import InvalidFirstRunTransition
from tldw_Server_API.app.core.Setup.first_run_state import (
    REQUIRED_FIRST_RUN_STEPS,
    FirstRunStateStore,
    FirstRunStatus,
)


def _persist_required_first_run_step_data(
    store: FirstRunStateStore,
    *,
    acknowledged: bool = True,
) -> None:
    step_payloads = {
        "setup_path": {"acknowledged": acknowledged, "setup_path_key": "local"},
        "privacy_security": {"acknowledged": acknowledged, "local_only": True},
        "providers": {"acknowledged": acknowledged, "default_provider": "openai"},
        "ingest_defaults": {
            "acknowledged": acknowledged,
            "allow_local_file_ingest": False,
            "chunking_profile": "balanced",
            "metadata_mode": "automatic",
        },
        "audio_defaults": {"acknowledged": acknowledged, "mode": "skip"},
        "optional_advanced": {
            "acknowledged": acknowledged,
            "rag": "defer",
            "storage_paths": "defer",
        },
    }
    for step, payload in step_payloads.items():
        store.update_step(step, payload)


def test_new_store_defaults_to_not_started(tmp_path: Path):
    store = FirstRunStateStore(tmp_path / "first_run_state.json")

    state = store.load()

    assert state.status == FirstRunStatus.NOT_STARTED
    assert state.completed_at is None
    assert state.first_chat.completed is False


def test_records_step_and_persists_across_store_instances(tmp_path: Path):
    path = tmp_path / "first_run_state.json"
    store = FirstRunStateStore(path)

    store.update_step("providers", {"default_provider": "openai"})

    reloaded = FirstRunStateStore(path).load()
    assert reloaded.status == FirstRunStatus.IN_PROGRESS
    assert reloaded.current_step == "providers"
    assert reloaded.step_data["providers"]["default_provider"] == "openai"


def test_step_data_secrets_are_redacted_before_persistence(tmp_path: Path):
    path = tmp_path / "first_run_state.json"
    store = FirstRunStateStore(path)

    store.update_step(
        "providers",
        {
            "api_key": "sk-secret-raw",
            "private_key": "private-key-raw",
            "access_key": "access-key-raw",
            "nested": {"refresh_token": "tok-raw", "auth_key": "auth-key-raw"},
            "default_provider": "openai",
            "acknowledged": True,
        },
    )

    state = FirstRunStateStore(path).load()
    serialized_step_data = json.dumps(state.step_data)
    assert "sk-secret-raw" not in serialized_step_data
    assert "tok-raw" not in serialized_step_data
    assert "private-key-raw" not in serialized_step_data
    assert "access-key-raw" not in serialized_step_data
    assert "auth-key-raw" not in serialized_step_data
    assert state.step_data["providers"]["api_key"] == "********"
    assert state.step_data["providers"]["private_key"] == "********"
    assert state.step_data["providers"]["access_key"] == "********"
    assert state.step_data["providers"]["nested"]["refresh_token"] == "********"
    assert state.step_data["providers"]["nested"]["auth_key"] == "********"
    assert state.step_data["providers"]["default_provider"] == "openai"
    assert state.step_data["providers"]["acknowledged"] is True


def test_provider_credential_configured_marker_survives_redaction(tmp_path: Path):
    path = tmp_path / "first_run_state.json"
    store = FirstRunStateStore(path)

    store.update_step(
        "providers",
        {
            "acknowledged": True,
            "default_provider": "openai",
            "default_model": "gpt-4.1-mini",
            "default_provider_credential_configured": True,
            "provider_credential": "raw-secret",
            "api_token": "raw-token",
        },
    )

    state = FirstRunStateStore(path).load()
    provider_data = state.step_data["providers"]
    serialized_step_data = json.dumps(state.step_data)

    assert provider_data["default_provider_credential_configured"] is True
    assert provider_data["provider_credential"] == "********"
    assert provider_data["api_token"] == "********"
    assert "raw-secret" not in serialized_step_data
    assert "raw-token" not in serialized_step_data


def test_complete_requires_first_chat_success(tmp_path: Path):
    store = FirstRunStateStore(tmp_path / "first_run_state.json")

    with pytest.raises(InvalidFirstRunTransition):
        store.mark_completed()


def test_complete_requires_required_step_acknowledgements(tmp_path: Path):
    store = FirstRunStateStore(tmp_path / "first_run_state.json")

    _persist_required_first_run_step_data(store, acknowledged=False)
    store.record_first_chat_success(
        provider="openai",
        model="gpt-4.1-mini",
        response_id="chatcmpl-test",
    )

    with pytest.raises(InvalidFirstRunTransition) as excinfo:
        store.mark_completed()

    assert "required_steps_missing" in str(excinfo.value)


def test_later_unacknowledged_step_blocks_completion(tmp_path: Path):
    store = FirstRunStateStore(tmp_path / "first_run_state.json")

    _persist_required_first_run_step_data(store)
    store.update_step("providers", {"acknowledged": False, "default_provider": "openai"})
    store.record_first_chat_success(
        provider="openai",
        model="gpt-4.1-mini",
        response_id="chatcmpl-test",
    )

    with pytest.raises(InvalidFirstRunTransition) as excinfo:
        store.mark_completed()

    assert "required_steps_missing:providers" in str(excinfo.value)


def test_required_step_completion_is_revoked_when_acknowledgement_is_removed(tmp_path: Path):
    store = FirstRunStateStore(tmp_path / "first_run_state.json")

    store.update_step("providers", {"acknowledged": True})
    state = store.update_step("providers", {"acknowledged": False})

    assert "providers" not in state.acknowledged_steps
    assert "providers" not in state.completed_steps


def test_required_step_without_data_revokes_acknowledgement_for_completion(tmp_path: Path):
    store = FirstRunStateStore(tmp_path / "first_run_state.json")

    _persist_required_first_run_step_data(store)
    state = store.update_step("providers")
    store.record_first_chat_success(
        provider="openai",
        model="gpt-4.1-mini",
        response_id="chatcmpl-test",
    )

    assert "providers" not in state.acknowledged_steps
    assert "providers" not in state.completed_steps
    with pytest.raises(InvalidFirstRunTransition) as excinfo:
        store.mark_completed()

    assert "required_steps_missing:providers" in str(excinfo.value)


def test_acknowledgement_without_required_step_data_blocks_completion(tmp_path: Path):
    store = FirstRunStateStore(tmp_path / "first_run_state.json")

    for step in REQUIRED_FIRST_RUN_STEPS:
        store.update_step(step, {"acknowledged": True})
    store.record_first_chat_success(
        provider="openai",
        model="gpt-4.1-mini",
        response_id="chatcmpl-test",
    )

    with pytest.raises(InvalidFirstRunTransition) as excinfo:
        store.mark_completed()

    assert "required_steps_missing" in str(excinfo.value)


def test_blocked_state_rejects_normal_mutations(tmp_path: Path):
    path = tmp_path / "first_run_state.json"
    path.write_text("{invalid-json", encoding="utf-8")
    store = FirstRunStateStore(path)
    assert store.load().status == FirstRunStatus.BLOCKED

    with pytest.raises(InvalidFirstRunTransition, match="state_blocked"):
        store.update_step("providers", {"acknowledged": True})
    with pytest.raises(InvalidFirstRunTransition, match="state_blocked"):
        store.record_first_chat_success(
            provider="openai",
            model="gpt-4.1-mini",
            response_id="chatcmpl-test",
        )
    with pytest.raises(InvalidFirstRunTransition, match="state_blocked"):
        store.mark_completed()
    with pytest.raises(InvalidFirstRunTransition, match="state_blocked"):
        store.mark_skipped(reason="user_skip")


def test_skipped_state_rejects_normal_mutations_but_skip_is_idempotent(tmp_path: Path):
    store = FirstRunStateStore(tmp_path / "first_run_state.json")
    store.mark_skipped(reason="user_skip")

    with pytest.raises(InvalidFirstRunTransition, match="state_skipped"):
        store.update_step("providers", {"acknowledged": True})
    with pytest.raises(InvalidFirstRunTransition, match="state_skipped"):
        store.record_first_chat_success(
            provider="openai",
            model="gpt-4.1-mini",
            response_id="chatcmpl-test",
        )
    with pytest.raises(InvalidFirstRunTransition, match="state_skipped"):
        store.mark_completed()

    state = store.mark_skipped(reason="ignored_later_reason")
    assert state.status == FirstRunStatus.SKIPPED
    assert state.skip_reason == "user_skip"


def test_completed_state_rejects_normal_mutations(tmp_path: Path):
    store = FirstRunStateStore(tmp_path / "first_run_state.json")

    _persist_required_first_run_step_data(store)
    store.record_first_chat_success(
        provider="openai",
        model="gpt-4.1-mini",
        response_id="chatcmpl-test",
    )
    store.mark_completed()

    with pytest.raises(InvalidFirstRunTransition, match="setup_already_completed"):
        store.update_step("providers", {"acknowledged": False})
    with pytest.raises(InvalidFirstRunTransition, match="setup_already_completed"):
        store.record_first_chat_success(
            provider="openai",
            model="gpt-4.1-mini",
            response_id="chatcmpl-test-2",
        )
    with pytest.raises(InvalidFirstRunTransition, match="setup_already_completed"):
        store.mark_completed()
    with pytest.raises(InvalidFirstRunTransition, match="setup_already_completed"):
        store.mark_skipped(reason="user_skip")


def test_mutating_methods_use_state_lock(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    calls: list[str] = []

    @contextmanager
    def capture_lock(self):
        calls.append(str(self.path))
        yield

    monkeypatch.setattr(FirstRunStateStore, "_state_lock", capture_lock, raising=False)
    store = FirstRunStateStore(tmp_path / "first_run_state.json")

    store.update_step("providers", {"default_provider": "openai"})

    assert calls == [str(tmp_path / "first_run_state.json")]


def test_stale_lock_file_is_recovered_before_mutation(tmp_path: Path):
    path = tmp_path / "first_run_state.json"
    lock_path = path.with_name(f"{path.name}.lock")
    old_timestamp = datetime.now(timezone.utc) - timedelta(hours=1)
    lock_path.write_text(
        json.dumps({"pid": 999999, "created_at": old_timestamp.isoformat()}),
        encoding="utf-8",
    )
    store = FirstRunStateStore(path, lock_timeout_seconds=0.1, stale_lock_seconds=0.01)

    state = store.update_step("providers", {"default_provider": "openai"})

    assert state.step_data["providers"]["default_provider"] == "openai"
    assert not lock_path.exists()


def test_stale_empty_lock_file_is_recovered_before_mutation(tmp_path: Path):
    path = tmp_path / "first_run_state.json"
    lock_path = path.with_name(f"{path.name}.lock")
    lock_path.touch()
    old_timestamp = (datetime.now(timezone.utc) - timedelta(hours=1)).timestamp()
    os.utime(lock_path, (old_timestamp, old_timestamp))
    store = FirstRunStateStore(path, lock_timeout_seconds=0.01, stale_lock_seconds=0.001)

    state = store.update_step("providers", {"default_provider": "openai"})

    assert state.step_data["providers"]["default_provider"] == "openai"
    assert not lock_path.exists()


def test_stale_malformed_lock_file_is_recovered_before_mutation(tmp_path: Path):
    path = tmp_path / "first_run_state.json"
    lock_path = path.with_name(f"{path.name}.lock")
    lock_path.write_text("not-json-not-pid", encoding="utf-8")
    old_timestamp = (datetime.now(timezone.utc) - timedelta(hours=1)).timestamp()
    os.utime(lock_path, (old_timestamp, old_timestamp))
    store = FirstRunStateStore(path, lock_timeout_seconds=0.01, stale_lock_seconds=0.001)

    state = store.update_step("providers", {"default_provider": "openai"})

    assert state.step_data["providers"]["default_provider"] == "openai"
    assert not lock_path.exists()


def test_corrupt_state_file_is_quarantined_and_loads_blocked_recovery_state(tmp_path: Path):
    path = tmp_path / "first_run_state.json"
    path.write_text("{invalid-json", encoding="utf-8")
    store = FirstRunStateStore(path)

    state = store.load()

    assert state.status == FirstRunStatus.BLOCKED
    assert state.current_step == "state_recovery"
    assert state.skip_reason == "state_file_recovery"
    assert state.step_data["state_recovery"]["reason"] == "invalid_json"
    assert state.step_data["state_recovery"]["quarantined"] is True
    assert path.exists()
    assert list(tmp_path.glob("first_run_state.json.corrupt-*"))


def test_invalid_state_schema_is_quarantined_and_loads_blocked_recovery_state(tmp_path: Path):
    path = tmp_path / "first_run_state.json"
    path.write_text(
        '{"status":"unknown","created_at":"2026-05-31T00:00:00Z","updated_at":"2026-05-31T00:00:00Z"}',
        encoding="utf-8",
    )
    store = FirstRunStateStore(path)

    state = store.load()

    assert state.status == FirstRunStatus.BLOCKED
    assert state.current_step == "state_recovery"
    assert state.step_data["state_recovery"]["reason"] == "invalid_schema"
    assert state.step_data["state_recovery"]["quarantined"] is True
    assert path.exists()
    assert list(tmp_path.glob("first_run_state.json.corrupt-*"))


def test_skip_records_skipped_not_completed(tmp_path: Path):
    store = FirstRunStateStore(tmp_path / "first_run_state.json")

    state = store.mark_skipped(reason="user_skip")

    assert state.status == FirstRunStatus.SKIPPED
    assert state.completed_at is None
    assert state.skip_reason == "user_skip"


def test_first_chat_success_allows_completion(tmp_path: Path):
    store = FirstRunStateStore(tmp_path / "first_run_state.json")

    _persist_required_first_run_step_data(store)
    store.record_first_chat_success(
        provider="openai",
        model="gpt-4.1-mini",
        response_id="chatcmpl-test",
    )
    state = store.mark_completed()

    assert state.status == FirstRunStatus.COMPLETED
    assert state.completed_at is not None
    assert state.first_chat.completed is True


@pytest.mark.parametrize("validation_state", ["not_run", "failed", "skipped", None])
def test_complete_allows_optional_mcp_tools_validation_states(
    tmp_path: Path,
    validation_state: str | None,
):
    store = FirstRunStateStore(tmp_path / "first_run_state.json")

    _persist_required_first_run_step_data(store)
    if validation_state is not None:
        store.update_step(
            "mcp_tools",
            {
                "acknowledged": True,
                "selected_pack_ids": ["research"],
                "validation_state": validation_state,
            },
        )
    store.record_first_chat_success(
        provider="openai",
        model="gpt-4.1-mini",
        response_id="chatcmpl-test",
    )

    state = store.mark_completed()

    assert state.status == FirstRunStatus.COMPLETED


def test_validate_completion_ready_does_not_mark_completed(tmp_path: Path):
    store = FirstRunStateStore(tmp_path / "first_run_state.json")

    _persist_required_first_run_step_data(store)
    store.record_first_chat_success(
        provider="openai",
        model="gpt-4.1-mini",
        response_id="chatcmpl-test",
    )
    state = store.validate_completion_ready()

    assert state.status == FirstRunStatus.FIRST_CHAT_COMPLETE
    assert state.completed_at is None
    assert state.first_chat.completed is True


def _hold_mutation(path: Path, channel) -> None:
    store = FirstRunStateStore(path, lock_timeout_seconds=2, stale_lock_seconds=0.01)
    def held(state):
        state.step_data["holder"] = {"committed": True}
        channel.send("entered")
        if not channel.poll(10):
            raise TimeoutError("test did not release writer")
        channel.recv()

    store._mutate_state(held)


@contextmanager
def _held_writer(path: Path):
    context = multiprocessing.get_context("spawn")
    parent, child = context.Pipe()
    process = context.Process(target=_hold_mutation, args=(path, child))
    process.start()
    child.close()
    try:
        assert parent.poll(10) and parent.recv() == "entered"
        yield process
    finally:
        if process.is_alive():
            parent.send("release")
        process.join(timeout=10)
        if process.is_alive():
            process.kill()
            process.join(timeout=5)
        parent.close()


def test_live_process_past_stale_interval_keeps_exclusive_updates(tmp_path: Path):
    path = tmp_path / "first_run_state.json"
    contender = FirstRunStateStore(path, lock_timeout_seconds=0.15, stale_lock_seconds=0.01)
    with _held_writer(path):
        time.sleep(0.03)
        with pytest.raises(TimeoutError, match="first_run_state_lock_timeout"):
            contender.update_step("contender", {"value": "second"})
    state = contender.update_step("contender", {"value": "second"})
    assert state.step_data == {"holder": {"committed": True}, "contender": {"value": "second"}}


def test_process_exit_releases_state_lock_without_waiting_for_lease(tmp_path: Path):
    path = tmp_path / "first_run_state.json"
    with _held_writer(path) as writer:
        writer.terminate()
        writer.join(timeout=10)
        assert not writer.is_alive()
    state = FirstRunStateStore(path, lock_timeout_seconds=0.3, stale_lock_seconds=300).update_step("next", {"ok": True})
    assert state.step_data == {"next": {"ok": True}}


@pytest.mark.parametrize("marker_format", ["json", "pid"])
def test_live_legacy_pid_survives_age_without_a_native_guard(tmp_path: Path, marker_format):
    path = tmp_path / "first_run_state.json"
    marker = path.with_suffix(".json.lock")
    stamp = datetime.now(timezone.utc) - timedelta(hours=1)
    content = str(os.getpid()) if marker_format == "pid" else json.dumps({"pid": os.getpid(), "created_at": stamp.isoformat()})
    marker.write_text(content, encoding="utf-8")
    os.utime(marker, (stamp.timestamp(), stamp.timestamp()))
    with pytest.raises(TimeoutError, match="first_run_state_lock_timeout"):
        FirstRunStateStore(path, lock_timeout_seconds=0.02, stale_lock_seconds=0).update_step("providers")
    assert marker.read_text(encoding="utf-8") == content and not path.exists()


def test_legacy_marker_without_pid_uses_its_original_creation_time(tmp_path: Path):
    path = tmp_path / "first_run_state.json"
    marker = path.with_suffix(".json.lock")
    stamp = datetime.now(timezone.utc) - timedelta(hours=1)
    marker.write_text(json.dumps({"created_at": stamp.isoformat()}), encoding="utf-8")
    store = FirstRunStateStore(path, lock_timeout_seconds=0.02, stale_lock_seconds=300)
    assert store.update_step("providers").current_step == "providers"
    assert not marker.exists()


def test_departing_writer_leaves_replaced_lock_untouched(tmp_path: Path):
    store = FirstRunStateStore(tmp_path / "first_run_state.json", stale_lock_seconds=0)
    marker = store.path.with_suffix(".json.lock")
    replacement = tmp_path / "other-owner"
    replacement.write_text(json.dumps({"pid": os.getpid(), "owner": "replacement"}), encoding="utf-8")
    with store._state_lock():
        os.replace(replacement, marker)
    assert json.loads(marker.read_text())["owner"] == "replacement"
    with pytest.raises(TimeoutError):
        with FirstRunStateStore(store.path, lock_timeout_seconds=0.05, stale_lock_seconds=0)._state_lock():
            pytest.fail("replacement still owns the legacy lock")


def test_transient_read_failure_keeps_valid_state_and_retries(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    store = FirstRunStateStore(tmp_path / "first_run_state.json")
    saved = store.update_step("providers", {"default_provider": "openai"})
    old_bytes = store.path.read_bytes()
    original = Path.open

    def fail(path, *args, **kwargs):
        if path == store.path:
            raise OSError("storage temporarily unavailable")
        return original(path, *args, **kwargs)

    with monkeypatch.context() as fault:
        fault.setattr(Path, "open", fail)
        with pytest.raises(OSError):
            store.load()
        with pytest.raises(OSError):
            store.update_step("setup_path", {"value": "new"})
    assert store.path.read_bytes() == old_bytes
    assert store.load() == saved
    assert not list(tmp_path.glob("*.corrupt-*"))


@pytest.mark.parametrize(
    ("invalid", "reason"), [(b"{invalid", "invalid_json"), (b"\xff", "invalid_encoding"), (b"[]", "invalid_schema")]
)
@pytest.mark.parametrize("failure", ["quarantine", "state"])
def test_blocked_publication_failure_keeps_corrupt_original_until_retried(
    tmp_path: Path, monkeypatch, invalid, reason, failure
):
    path = tmp_path / "first_run_state.json"
    path.write_bytes(invalid)
    store = FirstRunStateStore(path, lock_timeout_seconds=0.15)
    original = os.replace

    def fail(src, dst):
        if (Path(dst) == path) == (failure == "state"):
            raise OSError("state publish failed")
        return original(src, dst)

    with monkeypatch.context() as fault:
        fault.setattr(os, "replace", fail)
        with pytest.raises(OSError):
            store.load()
    assert path.read_bytes() == invalid
    with pytest.raises(InvalidFirstRunTransition, match="state_blocked"):
        store.update_step("providers", {"default_provider": "openai"})
    recovered = store.load()
    assert recovered.step_data["state_recovery"]["reason"] == reason
    quarantines = list(tmp_path.glob("*.corrupt-*"))
    assert len(quarantines) == 1 and quarantines[0].read_bytes() == invalid
    assert store.load() == recovered


def test_stale_invalid_read_rechecks_a_writers_replacement(tmp_path: Path, monkeypatch):
    path = tmp_path / "first_run_state.json"
    writer = FirstRunStateStore(path)
    valid = writer.update_step("providers", {"default_provider": "local"})
    path.write_bytes(b"{broken")
    replaced = False

    def after_read(original):
        def read(target, *args, **kwargs):
            nonlocal replaced
            content = original(target, *args, **kwargs)
            if target == path and not replaced:
                replaced = True
                with writer._state_lock():
                    writer._save_unlocked(valid)
            return content

        return read

    monkeypatch.setattr(Path, "read_text", after_read(Path.read_text))
    monkeypatch.setattr(Path, "read_bytes", after_read(Path.read_bytes))
    assert FirstRunStateStore(path, lock_timeout_seconds=0.15).load() == valid
    assert replaced and not list(tmp_path.glob("*.corrupt-*"))


def _load_after_signal(path, channel):
    channel.send("ready")
    if not channel.poll(10):
        raise TimeoutError("test did not start the reader")
    channel.recv()
    channel.send(FirstRunStateStore(path).load().model_dump_json())


def test_concurrent_processes_publish_one_recovery_state(tmp_path: Path):
    path = tmp_path / "first_run_state.json"
    path.write_bytes(b"not valid")
    context = multiprocessing.get_context("spawn")
    parents = []
    processes = []
    try:
        for _ in range(2):
            parent, child = context.Pipe()
            process = context.Process(target=_load_after_signal, args=(path, child))
            process.start()
            child.close()
            processes.append(process)
            parents.append(parent)
        for parent in parents:
            assert parent.poll(10) and parent.recv() == "ready"
        for parent in parents:
            parent.send("go")
        states = []
        for parent in parents:
            assert parent.poll(10)
            states.append(parent.recv())
        assert states[0] == states[1] == FirstRunStateStore(path).load().model_dump_json()
        artifacts = list(tmp_path.glob("*.corrupt-*"))
        assert len(artifacts) == 1 and artifacts[0].read_bytes() == b"not valid"
    finally:
        for parent in parents:
            parent.close()
        for process in processes:
            process.join(timeout=5)
            if process.is_alive():
                process.kill()
                process.join(timeout=5)
