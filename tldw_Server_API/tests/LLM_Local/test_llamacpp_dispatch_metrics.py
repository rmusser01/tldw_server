"""Exercise request serialization and metrics at the public llama.cpp endpoints."""

from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from fastapi.testclient import TestClient

from tldw_Server_API.app.core.Local_LLM import http_utils, llamacpp_inventory_service, llamacpp_process_runner
from tldw_Server_API.app.core.Local_LLM.llamacpp_profile_store import JsonLlamaCppProfileStore
from tldw_Server_API.app.core.Local_LLM.llamacpp_runtime_models import LlamaCppRuntime
from tldw_Server_API.app.core.Local_LLM.llamacpp_supervisor_service import LlamaCppSupervisor
from tldw_Server_API.tests.LLM_Local.test_llamacpp_inference_api import _Logger, _make_app_with_manager
from tldw_Server_API.tests.LLM_Local.test_llamacpp_process_runner import FakeProcess, make_config, make_model
from tldw_Server_API.tests.LLM_Local.test_llamacpp_supervisor_service import _llamacpp_parser

BASE = "/api/v1/llamacpp"
pytestmark = pytest.mark.unit


@pytest.mark.parametrize("target", ["handler", "manager"])
@pytest.mark.parametrize("supervised", [False, True])
@pytest.mark.parametrize("input_fields", [
    {"prompt": "Hello"},
    {"messages": [{"role": "user", "content": "Hello"}]},
])
def test_fallback_dispatches_serialized_input_once(target, supervised, input_fields):
    status = AsyncMock(return_value={"model": "loaded.gguf"})
    dispatch = AsyncMock(return_value={"choices": []})
    stopped = LlamaCppRuntime(profile_id="default", state="stopped")
    manager = SimpleNamespace(
        logger=_Logger(), llamacpp=None,
        llamacpp_supervisor=SimpleNamespace(get_runtime=lambda _: stopped) if supervised else None,
    )
    if target == "handler":
        manager.llamacpp = SimpleNamespace(get_server_status=status, inference=dispatch)
    else:
        manager.get_server_status = status
        manager.run_inference = dispatch
    payload = {**input_fields, "model": "requested", "grammar": "root ::= 'hi'", "temperature": 0.5}
    body = dict(payload)
    if target == "manager":
        body.update(backend="another-backend", model_name_or_path="other.gguf")
    with TestClient(_make_app_with_manager(manager)) as client:
        response = client.post(f"{BASE}/inference", json=body)
    assert response.status_code == 200, response.text
    dispatch.assert_awaited_once()
    kwargs = dict(dispatch.await_args.kwargs)
    if target == "manager":
        assert kwargs.pop("backend") == "llamacpp"
        assert kwargs.pop("model_name_or_path") == "loaded.gguf"
    assert {key: value for key, value in kwargs.items() if value is not None} == payload


@pytest.mark.parametrize("legacy", [False, True])
def test_managed_metrics_track_the_serving_runtime_and_preserve_legacy_totals(tmp_path, monkeypatch, legacy):
    config = make_config(tmp_path)
    model = make_model(config)
    supervisor = LlamaCppSupervisor(config=config, store=JsonLlamaCppProfileStore(tmp_path / "profiles.json"))
    monkeypatch.setattr(llamacpp_inventory_service, "load_comprehensive_config", lambda: _llamacpp_parser(config.models_dir))
    runner_class = llamacpp_process_runner.LlamaCppProcessRunner
    monkeypatch.setattr(runner_class, "_is_port_free", lambda *args: True)
    monkeypatch.setattr(runner_class, "_signal_managed_process_group", lambda self, proc, sig: proc.terminate())
    monkeypatch.setattr(llamacpp_process_runner.asyncio, "create_subprocess_exec", AsyncMock(side_effect=[
        FakeProcess(123), FakeProcess(456),
    ]))
    monkeypatch.setattr(llamacpp_process_runner, "wait_for_http_ready", AsyncMock(side_effect=[True, False]))
    outbound = AsyncMock(side_effect=[{"choices": []}, ValueError("bad response")])
    monkeypatch.setattr(http_utils, "request_json", outbound)
    old = {"starts": 3, "stops": 2, "inference_count": 7, "readiness_count": 3, "extension": "retained"}
    async def legacy_inference(**kwargs):
        old["inference_count"] += 1
        return {"choices": []}

    handler = SimpleNamespace(
        get_metrics=lambda: old, get_server_status=AsyncMock(return_value={"model": "legacy.gguf"}),
        inference=legacy_inference,
    ) if legacy else None
    manager = SimpleNamespace(logger=_Logger(), llamacpp=handler, llamacpp_supervisor=supervisor)
    with TestClient(_make_app_with_manager(manager)) as client:
        def start():
            return client.post(f"{BASE}/start_server", json={"model_filename": model.name})

        started = start()
        assert started.status_code == 200, started.text
        assert client.post(f"{BASE}/inference", json={"prompt": "ok"}).status_code == 200
        assert client.post(f"{BASE}/inference", json={"prompt": "fail"}).status_code == 500
        assert client.post(f"{BASE}/stop_server").status_code == 200
        assert client.post(f"{BASE}/stop_server").status_code == 200
        assert start().status_code == 400
        if legacy:
            fallback = client.post(f"{BASE}/inference", json={"prompt": "legacy"})
            assert fallback.status_code == 200 and fallback.json()["model"] == "legacy.gguf"
        response = client.get(f"{BASE}/metrics")
        assert response.status_code == 200, response.text
        metrics = response.json()
        assert client.get(f"{BASE}/metrics").json() == metrics
    isolated = LlamaCppSupervisor(config=config, store=JsonLlamaCppProfileStore(tmp_path / "other.json"))
    other = SimpleNamespace(logger=_Logger(), llamacpp=None, llamacpp_supervisor=isolated)
    with TestClient(_make_app_with_manager(other)) as client:
        fresh = client.get(f"{BASE}/metrics").json()
        assert fresh["starts"] == fresh["stops"] == fresh["inference_count"] == 0
    assert outbound.await_count == 2
    for key in ("starts", "stops", "readiness_count", "inference_count", "start_errors", "inference_error_count"):
        assert metrics[key] == 1 + (old.get(key, 0) if legacy else 0)
    assert metrics["readiness_time_sum"] > 0 and metrics["inference_time_sum"] > 0
    if legacy:
        assert old["inference_count"] == 8 and metrics["extension"] == "retained"


@pytest.mark.parametrize("target", ["handler", "manager", "supervisor"])
def test_empty_input_keeps_inference_error_without_an_upstream_request(tmp_path, monkeypatch, target):
    from tldw_Server_API.app.core.Local_LLM.LlamaCpp_Handler import LlamaCppHandler
    from tldw_Server_API.app.core.Local_LLM.LLM_Inference_Manager import LLMInferenceManager

    config = make_config(tmp_path)
    monkeypatch.setattr(LlamaCppHandler, "_setup_signal_handlers", lambda self: None)
    handler = LlamaCppHandler(config, {})
    handler._active_server_process = FakeProcess(123)
    outbound = AsyncMock()
    monkeypatch.setattr(http_utils, "request_json", outbound)
    manager = SimpleNamespace(logger=_Logger(), llamacpp=handler)
    if target == "manager":
        manager.llamacpp = None
        manager.get_server_status = AsyncMock(return_value={"model": "loaded.gguf"})
        manager.get_handler = lambda backend: handler
        manager.run_inference = LLMInferenceManager.run_inference.__get__(manager)
        manager.logger.info = lambda *args: None
    elif target == "supervisor":
        runtime = LlamaCppRuntime(profile_id="default", state="running", host="127.0.0.1", port=8123)
        manager.llamacpp_supervisor = SimpleNamespace(get_runtime=lambda profile_id: runtime)
    with TestClient(_make_app_with_manager(manager)) as client:
        response = client.post(f"{BASE}/inference", json={"messages": []})
    assert response.status_code == 503
    assert response.json()["detail"] == (
        "Managed llama.cpp backend is not configured. (backend unavailable) "
        "Enable [LlamaCpp] enabled=true in Config_Files/config.txt and restart the server."
    )
    outbound.assert_not_awaited()
