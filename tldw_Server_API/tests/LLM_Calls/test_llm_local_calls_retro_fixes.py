"""Regression tests for Local LLM, MLX, LlamaCpp, and LLM Calls retro Important findings (TASK-17906)."""

from __future__ import annotations

import asyncio
import configparser
import json
import stat
import subprocess
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import AsyncMock

import anyio
import pytest

from tldw_Server_API.app.core.Chat.anthropic_messages import (
    _merge_stream_usage,
    openai_stream_to_anthropic,
)
from tldw_Server_API.app.core.LLM_Calls import bounded_daemon
from tldw_Server_API.app.core.LLM_Calls.cache_intents import (
    apply_billing_prompt_cache_intent,
)
from tldw_Server_API.app.core.LLM_Calls.provider_config_resolution import (
    resolve_provider_model_value,
)
from tldw_Server_API.app.core.Local_LLM import llamacpp_config_service as cfg_svc
from tldw_Server_API.app.core.Local_LLM.Huggingface_Handler import HuggingFaceHandler
from tldw_Server_API.app.core.Local_LLM.llamacpp_profile_store import (
    JsonLlamaCppProfileStore,
)
from tldw_Server_API.app.core.Local_LLM.llamacpp_runtime_models import (
    LlamaCppPortPolicy,
    LlamaCppProfile,
    LlamaCppProfileConflictError,
    LlamaCppProfileNotFoundError,
    LlamaCppProfileStoreError,
    LlamaCppRuntime,
    LlamaCppRuntimeState,
)
from tldw_Server_API.app.core.Local_LLM.llamacpp_supervisor_service import (
    LlamaCppSupervisor,
)
from tldw_Server_API.app.core.Workspaces import service_capabilities

pytestmark = pytest.mark.unit


# --- #5252: HuggingFaceHandler.unload_model evicts disappeared CWD-relative paths ---


@pytest.mark.asyncio
async def test_hf_unload_model_evicts_disappeared_cwd_relative_path(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    models_dir = tmp_path / "models"
    models_dir.mkdir()
    extra_dir = tmp_path / "cwd_root" / "sub_model"
    extra_dir.mkdir(parents=True)
    resolved_extra = extra_dir.resolve()

    cfg = SimpleNamespace(
        models_dir=models_dir,
        allowed_paths=[models_dir, extra_dir.parent],
        max_loaded_models=2,
        default_device_map="cpu",
        default_torch_dtype=None,
    )
    handler = HuggingFaceHandler(cast(Any, cfg), SimpleNamespace())
    monkeypatch.setattr(handler, "_ensure_hf_dependencies", lambda: (None, None, None, None, None))
    monkeypatch.chdir(extra_dir.parent)

    handler.loaded_models[(resolved_extra, ())] = ("model", "tok")
    # Simulate directory removed after load.
    extra_dir.rmdir()

    await handler.unload_model("sub_model")
    assert handler.loaded_models == {}


# --- #5246: llamacpp_profile_store._writer error classification & supervisor orphan/TOCTOU fixes ---


def test_llamacpp_profile_store_writer_does_not_misclassify_read_write_oserror_as_lock_error(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    store = JsonLlamaCppProfileStore(tmp_path / "profiles.json")
    monkeypatch.setattr(store, "_read_profiles", lambda: (_ for _ in ()).throw(OSError("disk read boom")))

    with pytest.raises(OSError, match="disk read boom"):
        with store._writer():
            pass

    # Genuine write errors from _write_profiles surface as "Unable to write", not "Unable to lock".
    store2 = JsonLlamaCppProfileStore(tmp_path / "profiles2.json")
    orig_replace = Path.replace

    def _fail_profiles_replace(self: Path, target: Any) -> Path:
        if Path(target).name == "profiles2.json":
            raise OSError("ENOSPC")
        return orig_replace(self, target)

    monkeypatch.setattr(Path, "replace", _fail_profiles_replace)
    prof = LlamaCppProfile(
        profile_id="p1",
        name="P1",
        enabled=True,
        model_path="/tmp/m.gguf",
        host="127.0.0.1",
        port=8080,
        port_policy=LlamaCppPortPolicy.EXPLICIT,
    )
    with pytest.raises(LlamaCppProfileStoreError, match="Unable to write"):
        store2.upsert(prof)


@pytest.mark.asyncio
async def test_supervisor_post_start_not_found_stops_runner_and_conflict_keeps_runtime(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    store = JsonLlamaCppProfileStore(tmp_path / "profiles.json")
    prof = LlamaCppProfile(
        profile_id="p1",
        name="P1",
        enabled=True,
        model_path="/tmp/m.gguf",
        host="127.0.0.1",
        port=8080,
        port_policy=LlamaCppPortPolicy.EXPLICIT,
        last_runtime_failure={"reason": "old"},
    )
    store.upsert(prof)
    svc = LlamaCppSupervisor.__new__(LlamaCppSupervisor)
    svc.store = store
    svc._runners = {}
    svc._paused = set()
    svc._start_lock = asyncio.Lock()
    svc._store_lock = asyncio.Lock()
    svc._locks = {}
    svc._snapshot_launches = []

    stopped_calls = 0

    class _FakeRunner:
        snapshot_process = None
        snapshot_working = None

        def status(self) -> LlamaCppRuntime:
            return LlamaCppRuntime(profile_id="p1", state=LlamaCppRuntimeState.STOPPED)

        async def start(self, *_a: Any, **_kw: Any) -> LlamaCppRuntime:
            return LlamaCppRuntime(profile_id="p1", state=LlamaCppRuntimeState.RUNNING, pid=1234)

        async def stop(self) -> LlamaCppRuntime:
            nonlocal stopped_calls
            stopped_calls += 1
            return LlamaCppRuntime(profile_id="p1", state=LlamaCppRuntimeState.STOPPED)

    runner = _FakeRunner()
    monkeypatch.setattr(svc, "_guard_snapshots", lambda *_a, **_kw: None)
    monkeypatch.setattr(svc, "_runner_for", lambda _pid: runner)
    monkeypatch.setattr(svc, "_validate_runtime_port_available", lambda _p: None)
    monkeypatch.setattr(
        svc,
        "_validate_profile_launch_definition",
        lambda _p: SimpleNamespace(model_path=Path("/tmp/m.gguf"), server_args={}),
    )
    cleanup_mock = AsyncMock(return_value=None)
    monkeypatch.setattr(svc, "_cleanup_dead_snapshot_launches", cleanup_mock)

    # Case 1: Post-start _store_update raises NotFound -> runner is stopped, evicted, and snapshots cleaned up.
    svc._runners["p1"] = cast(Any, runner)
    calls = 0

    async def _update_not_found(pid: str, changes: Any, **_kw: Any) -> LlamaCppProfile:
        nonlocal calls
        calls += 1
        if calls == 1:
            return prof
        raise LlamaCppProfileNotFoundError("deleted mid-start")

    monkeypatch.setattr(svc, "_store_update", _update_not_found)
    with pytest.raises(LlamaCppProfileNotFoundError):
        await svc._start_profile_unlocked("p1")
    assert stopped_calls == 1
    assert "p1" not in svc._runners
    assert cleanup_mock.await_count >= 2

    # Case 2: Post-start _store_update raises Conflict -> runner stays running and runtime is returned.
    calls = 0

    async def _update_conflict(pid: str, changes: Any, **_kw: Any) -> LlamaCppProfile:
        nonlocal calls
        calls += 1
        if calls == 1:
            return prof
        raise LlamaCppProfileConflictError("concurrent edit")

    monkeypatch.setattr(svc, "_store_update", _update_conflict)
    rt = await svc._start_profile_unlocked("p1")
    assert rt.state == LlamaCppRuntimeState.RUNNING
    assert stopped_calls == 1

    # Case 3: stop_profile(disable=True) & pause_profile always persist enabled=False atomically (no stale TOCTOU check).
    store_updates: list[dict[str, Any]] = []

    async def _record_update(pid: str, changes: Any, **_kw: Any) -> LlamaCppProfile:
        store_updates.append(dict(changes))
        return prof

    monkeypatch.setattr(svc, "_store_update", _record_update)
    await svc.stop_profile("p1", disable=True)
    await svc.pause_profile("p1")
    assert store_updates == [{"enabled": False}, {"enabled": False}]


# --- #5244: MLX_MODEL_PATH precedence over config.txt & placeholder validation ---


def test_mlx_model_path_env_overrides_config_and_rejects_placeholders(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    parser = configparser.ConfigParser()
    parser["MLX"] = {"mlx_model_path": "config/model"}

    # Env takes precedence over config.txt when valid; mixed lists strip placeholder entries.
    monkeypatch.setenv("MLX_MODEL_PATH", "env/model")
    assert resolve_provider_model_value("mlx", parser, "MLX", "mlx_model_path") == "env/model"
    monkeypatch.setenv("MLX_MODEL_PATH", "mlx-community/Qwen2.5-7B, PLACEHOLDER, , env/model")
    assert (
        resolve_provider_model_value("mlx", parser, "MLX", "mlx_model_path")
        == "mlx-community/Qwen2.5-7B, env/model"
    )

    # Placeholder and empty comma-only env values fall back to config.txt (and never register as configured if empty).
    for invalid_env in ("<YOUR_MODEL>", "PLACEHOLDER", "YOUR_MODEL", " , , "):
        monkeypatch.setenv("MLX_MODEL_PATH", invalid_env)
        assert resolve_provider_model_value("mlx", parser, "MLX", "mlx_model_path") == "config/model"

    empty_parser = configparser.ConfigParser()
    monkeypatch.setattr(
        "tldw_Server_API.app.core.config.load_comprehensive_config",
        lambda: empty_parser,
    )
    for invalid_env in ("CHANGE_ME", "PLACEHOLDER", "YOUR_MODEL", "REPLACE_ME", " , , "):
        monkeypatch.setenv("MLX_MODEL_PATH", invalid_env)
        assert resolve_provider_model_value("mlx", empty_parser, "MLX", "mlx_model_path") is None
        assert "mlx" not in service_capabilities._detect_configured_llm_providers()

    # service_capabilities honors MLX_MODEL_PATH even when config.txt has a placeholder.
    placeholder_parser = configparser.ConfigParser()
    placeholder_parser["MLX"] = {"mlx_model_path": "PLACEHOLDER"}
    monkeypatch.setenv("MLX_MODEL_PATH", "mlx-community/Qwen2.5-7B")
    monkeypatch.setattr(
        "tldw_Server_API.app.core.config.load_comprehensive_config",
        lambda: placeholder_parser,
    )
    assert "mlx" in service_capabilities._detect_configured_llm_providers()


# --- #5243: llamacpp_config_service.validate_binary resolved exec, lossy UTF-8, shared budget, OSError ---


def test_validate_binary_handles_non_utf8_output_and_invalid_long_path(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    script = tmp_path / "fake-llama-server"
    script.write_text("#!/bin/sh\nprintf '\\377\\376bad-utf8\\n'\nexit 0\n", encoding="utf-8")
    script.chmod(script.stat().st_mode | stat.S_IXUSR)

    monkeypatch.setattr(cfg_svc, "_read_saved_config", lambda _w: {"executable_path": str(script)})
    res = cfg_svc.validate_binary(str(script), timeout_seconds=2.0, run_probe=True)
    assert res["valid"] is True
    assert res["resolved_path"] == str(script.resolve())
    assert "bad-utf8" in (res["version_output"] or "")

    # Over-long path (ENAMETOOLONG) and embedded NUL byte return structured invalid response instead of raising 500.
    too_long = "/" + ("a" * 5000)
    res_long = cfg_svc.validate_binary(too_long, run_probe=False)
    assert res_long["valid"] is False
    assert res_long["warnings"]

    res_nul = cfg_svc.validate_binary("llama\x00server", run_probe=False)
    assert res_nul["valid"] is False
    assert res_nul["warnings"]


def test_validate_binary_uses_resolved_absolute_path_and_kills_timed_out_probe(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    script = tmp_path / "slow-llama-server"
    script.write_text("#!/bin/sh\nsleep 5\n", encoding="utf-8")
    script.chmod(script.stat().st_mode | stat.S_IXUSR)

    seen_cmds: list[list[str]] = []
    orig_popen = subprocess.Popen

    def _recording_popen(cmd: list[str], *args: Any, **kwargs: Any) -> Any:
        seen_cmds.append(list(cmd))
        return orig_popen(cmd, *args, **kwargs)

    monkeypatch.setattr(cfg_svc.subprocess, "Popen", _recording_popen)
    monkeypatch.setattr(cfg_svc, "_read_saved_config", lambda _w: {"executable_path": str(script)})
    monkeypatch.chdir(tmp_path)
    # Pass relative path without ./ — must execute resolved absolute path and bound total timeout across both flags.
    t0 = time.monotonic()
    res = cfg_svc.validate_binary("slow-llama-server", timeout_seconds=0.25, run_probe=True)
    elapsed = time.monotonic() - t0
    assert res["valid"] is False
    assert res["resolved_path"] == str(script.resolve())
    assert seen_cmds and seen_cmds[0][0] == str(script.resolve())
    assert elapsed < 2.0
    assert any("timed out" in w for w in res["warnings"])


# --- #5187: Anthropic cache_intents respects 4-breakpoint cap & 1h-before-5m TTL ordering ---


def test_anthropic_cache_intent_respects_existing_breakpoints_and_ttl_ordering() -> None:
    # 1. Existing 4 breakpoints (2 in system + 2 in messages) must not be exceeded.
    payload_cap: dict[str, Any] = {
        "system": [
            {"type": "text", "text": "s1", "cache_control": {"type": "ephemeral"}},
            {"type": "text", "text": "s2", "cache_control": {"type": "ephemeral"}},
            {"type": "text", "text": "s3"},
        ],
        "messages": [
            {"role": "user", "content": [{"type": "text", "text": "u1", "cache_control": {"type": "ephemeral"}}]},
            {"role": "assistant", "content": [{"type": "text", "text": "a1", "cache_control": {"type": "ephemeral"}}]},
        ],
    }
    intent_req = {"billing_prompt_cache_intent": {"enabled": True, "scope": ["system"], "ttl_seconds": 300}}
    out_cap, diag_cap = apply_billing_prompt_cache_intent("anthropic", payload_cap, intent_req)
    assert diag_cap.cache_intent_applied is False
    assert "cache_control" not in out_cap["system"][2]

    # 2. Existing 5m breakpoint earlier in system -> 1h intent must downgrade to 5m (never 1h after 5m).
    payload_ttl: dict[str, Any] = {
        "system": [
            {"type": "text", "text": "earlier-5m", "cache_control": {"type": "ephemeral"}},
            {"type": "text", "text": "later-block"},
        ],
        "messages": [{"role": "user", "content": "hi"}],
    }
    intent_1h = {"billing_prompt_cache_intent": {"enabled": True, "scope": ["system"], "ttl_seconds": 3600}}
    out_ttl, diag_ttl = apply_billing_prompt_cache_intent("anthropic", payload_ttl, intent_1h)
    assert diag_ttl.cache_intent_applied is True
    assert out_ttl["system"][1]["cache_control"] == {"type": "ephemeral"}

    # 3. Existing 1h breakpoint in messages -> 5m intent on system must not place 5m before 1h.
    payload_later_1h: dict[str, Any] = {
        "system": [{"type": "text", "text": "sys-block"}],
        "messages": [
            {
                "role": "user",
                "content": [{"type": "text", "text": "u1", "cache_control": {"type": "ephemeral", "ttl": "1h"}}],
            }
        ],
    }
    out_later, diag_later = apply_billing_prompt_cache_intent("anthropic", payload_later_1h, intent_req)
    assert diag_later.cache_intent_applied is False
    assert "cache_control" not in out_later["system"][0]


# --- #5185: anthropic_messages nullable usage & post-finish non-empty choices usage validation ---


@pytest.mark.asyncio
async def test_anthropic_stream_accepts_nullable_usage_and_validates_post_finish_usage() -> None:
    usage_out = {"input_tokens": 0, "output_tokens": 0}
    assert _merge_stream_usage(usage_out, {"prompt_tokens": 12, "completion_tokens": None}) is True
    assert usage_out == {"input_tokens": 12, "output_tokens": 0}

    # Post-finish non-empty choices chunk with invalid usage must emit an error event instead of ignoring it.
    lines = [
        'data: {"choices": [{"delta": {"content": "Hi"}, "finish_reason": "stop"}]}',
        'data: {"choices": [{"delta": {}, "finish_reason": null}], "usage": {"prompt_tokens": -5}}',
        "data: [DONE]",
    ]
    events = [ev async for ev in openai_stream_to_anthropic(lines, model="claude-test")]
    assert any("event: error" in ev for ev in events)

    # Inline finish chunk with completion_tokens=null must NOT break early before trailing integer usage arrives.
    nullable_lines = [
        'data: {"choices": [{"delta": {"content": "Hi"}, "finish_reason": "stop"}], "usage": {"prompt_tokens": 12, "completion_tokens": null}}',
        'data: {"choices": [{"delta": {}, "finish_reason": null}], "usage": {"prompt_tokens": 12, "completion_tokens": 25}}',
        "data: [DONE]",
    ]
    ok_events = [ev async for ev in openai_stream_to_anthropic(nullable_lines, model="claude-test")]
    assert not any("event: error" in ev for ev in ok_events)
    delta_events = [ev for ev in ok_events if ev.startswith("event: message_delta")]
    assert len(delta_events) == 1
    data_line = [ln for ln in delta_events[0].splitlines() if ln.startswith("data: ")][0]
    delta_payload = json.loads(data_line[len("data: ") :])
    assert delta_payload["usage"] == {"input_tokens": 12, "output_tokens": 25}


# --- #4838: bounded_daemon._drain_owned_task shields AnyIO CancelScope without busy-spin ---


@pytest.mark.asyncio
async def test_bounded_daemon_drain_under_anyio_cancel_scope_does_not_busy_spin(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    shield_calls = 0
    orig_shield = asyncio.shield

    def _counting_shield(arg: Any) -> Any:
        nonlocal shield_calls
        shield_calls += 1
        return orig_shield(arg)

    completed = False

    async def _slow_worker() -> str:
        nonlocal completed
        await asyncio.sleep(0.05)
        completed = True
        return "done"

    monkeypatch.setattr(bounded_daemon.asyncio, "shield", _counting_shield)
    with anyio.CancelScope() as scope:
        scope.cancel()
        with pytest.raises(asyncio.CancelledError):
            await bounded_daemon.await_owned_worker(_slow_worker())

    # With CancelScope(shield=True), draining waits for worker completion without busy-spinning.
    assert completed is True
    assert 1 <= shield_calls <= 4
