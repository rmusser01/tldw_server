"""Exercise admission, timer unload and eviction through the local batch API."""

import threading
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import numpy as np
import pytest

from tldw_Server_API.app.core.Embeddings.Embeddings_Server import Embeddings_Create as EC

pytestmark = pytest.mark.unit


@pytest.fixture(params=["huggingface", "onnx"])
def local_models(request, monkeypatch, tmp_path):
    """Use the real wrappers and unload paths, with inexpensive stand-ins for weights."""
    provider = request.param
    monkeypatch.delenv("E2E_INPROCESS", raising=False)
    monkeypatch.setattr(EC, "_EMBEDDINGS_STORAGE_ALLOWLIST_ROOT", tmp_path.resolve())
    for attr in ("embedding_models", "model_memory_usage", "model_last_used", "model_in_use_counts"):
        monkeypatch.setattr(EC, attr, {})
    monkeypatch.setattr(EC, "MAX_MODEL_MEMORY_GB", 1.0)
    monkeypatch.setattr(EC, "MAX_MODELS_IN_MEMORY", 3)
    monkeypatch.setattr(EC, "MODEL_LRU_TTL_SECONDS", 3600)
    torch = SimpleNamespace(device=str, cuda=SimpleNamespace(is_available=lambda: False))
    tokenizer = SimpleNamespace(from_pretrained=lambda *args, **kwargs: object())
    monkeypatch.setattr(EC, "_import_torch", lambda: torch)
    monkeypatch.setattr(EC, "_import_transformers", lambda: (None, tokenizer))
    kind = EC.HuggingFaceEmbedder if provider == "huggingface" else EC.ONNXEmbedder
    resident = "model" if provider == "huggingface" else "session"
    loads = []
    failures = set()
    started = threading.Event()
    release = threading.Event()

    def encode(wrapper, texts):
        key = wrapper.model_identifier
        if getattr(wrapper, resident) is None:
            loads.append((key, EC.model_memory_usage[key]))
            if key in failures:
                raise RuntimeError("model load failed")
            setattr(wrapper, resident, object())
            wrapper.tokenizer = object()
        if texts == ["fail-inference"]:
            raise RuntimeError("inference failed")
        if texts == ["hold"]:
            started.set()
            assert release.wait(10)
        return np.zeros((len(texts), 2), dtype=float)

    monkeypatch.setattr(kind, "create_embeddings", encode)

    def run(key, text="hello"):
        config = {
            "default_model_id": key,
            "model_storage_base_dir": str(tmp_path),
            "models": {key: {"provider": provider, "model_name_or_path": key, "unload_timeout_seconds": 0}},
        }
        return EC.create_embeddings_batch([text], {"embedding_config": config})

    return SimpleNamespace(run=run, resident=resident, loads=loads, failures=failures, started=started, release=release)


def test_unloaded_wrapper_reacquires_memory_before_reloading(local_models):
    local_models.run("base-a")
    EC.embedding_models["base-a"].unload_model()
    assert EC.model_memory_usage["base-a"] == 0.0
    local_models.run("base-b")
    local_models.run("base-a")
    local_models.run("base-a")
    assert local_models.loads == [("base-a", 1.0), ("base-b", 1.0), ("base-a", 1.0)]
    assert EC.model_memory_usage == {"base-a": 1.0}
    assert not EC.model_in_use_counts


def test_pressure_evicts_only_oldest_idle_models_until_bytes_fit(local_models, monkeypatch):
    monkeypatch.setattr(EC, "MAX_MODELS_IN_MEMORY", 5)
    for key in ("tiny-a", "tiny-b", "tiny-c", "tiny-d"):
        local_models.run(key)
    now = EC.time.time()
    EC.model_last_used.update({"tiny-d": now - 10, "tiny-c": now - 20})
    local_models.run("small")
    assert EC.model_memory_usage == {"tiny-a": 0.25, "tiny-b": 0.25, "small": 0.5}


def test_impossible_reservation_preserves_idle_models(local_models, monkeypatch):
    monkeypatch.setattr(EC, "MAX_MODELS_IN_MEMORY", 1)
    local_models.run("small")
    with pytest.raises(RuntimeError, match="exceeds memory limit"):
        local_models.run("large")
    assert EC.model_memory_usage == {"small": 0.5}


@pytest.mark.parametrize("reloading", [False, True])
def test_load_failure_returns_reservation_and_permits_retry(local_models, reloading):
    if reloading:
        local_models.run("base-a")
        EC.embedding_models["base-a"].unload_model()
    local_models.failures.add("base-a")
    with pytest.raises(RuntimeError, match="model load failed"):
        local_models.run("base-a")
    assert sum(EC.model_memory_usage.values()) == 0.0
    assert not EC.model_in_use_counts
    local_models.failures.clear()
    local_models.run("base-a")
    assert EC.model_memory_usage == {"base-a": 1.0}


def test_active_model_cannot_lose_its_reservation_to_timer_or_reload(local_models):
    local_models.run("base-a")
    EC.embedding_models["base-a"].unload_model()
    with ThreadPoolExecutor(max_workers=1) as pool:
        active = pool.submit(local_models.run, "base-b", "hold")
        try:
            assert local_models.started.wait(10)
            wrapper = EC.embedding_models["base-b"]
            wrapper.unload_model()
            assert getattr(wrapper, local_models.resident) is not None
            with pytest.raises(RuntimeError, match="exceeds memory limit"):
                local_models.run("base-a")
            assert EC.model_memory_usage["base-b"] == 1.0
        finally:
            local_models.release.set()
        assert active.result(timeout=10) == [[0.0, 0.0]]
    local_models.run("base-a")
    assert EC.model_memory_usage == {"base-a": 1.0}


def test_stale_unload_does_not_release_replacement_budget(local_models):
    local_models.run("base-a")
    old = EC.embedding_models["base-a"]
    local_models.run("base-b")
    local_models.run("base-a")
    old.unload_model()
    assert EC.model_memory_usage == {"base-a": 1.0}


def test_inference_failure_keeps_loaded_weights_charged(local_models):
    with pytest.raises(RuntimeError, match="inference failed"):
        local_models.run("small", "fail-inference")
    assert EC.model_memory_usage == {"small": 0.5}
    assert not EC.model_in_use_counts
    local_models.run("small")
    assert local_models.loads == [("small", 0.5)]


def test_unavailable_bytes_do_not_trigger_partial_eviction(local_models, monkeypatch):
    monkeypatch.setattr(EC, "MAX_MODELS_IN_MEMORY", 2)
    local_models.run("tiny-idle")
    with ThreadPoolExecutor(max_workers=1) as pool:
        active = pool.submit(local_models.run, "small-active", "hold")
        try:
            assert local_models.started.wait(10)
            with pytest.raises(RuntimeError, match="exceeds memory limit"):
                local_models.run("base-too-big")
            assert EC.model_memory_usage == {"tiny-idle": 0.25, "small-active": 0.5}
        finally:
            local_models.release.set()
        active.result(timeout=10)


def test_reloading_at_count_limit_keeps_other_resident_when_both_fit(local_models, monkeypatch):
    monkeypatch.setattr(EC, "MAX_MODELS_IN_MEMORY", 2)
    local_models.run("small-a")
    EC.embedding_models["small-a"].unload_model()
    local_models.run("small-b")
    local_models.run("small-a")
    assert EC.model_memory_usage == {"small-a": 0.5, "small-b": 0.5}
