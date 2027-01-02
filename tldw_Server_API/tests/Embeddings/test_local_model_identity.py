"""Check local cache identity through the batch API without downloading weights."""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from tldw_Server_API.app.core.Embeddings.Embeddings_Server import Embeddings_Create as engine

pytestmark = pytest.mark.unit


@pytest.fixture
def local(monkeypatch, tmp_path):
    """Use actual wrappers, loaders and ONNX files with small stand-ins for framework objects."""
    monkeypatch.delenv("E2E_INPROCESS", raising=False)
    monkeypatch.setattr(engine, "_EMBEDDINGS_STORAGE_ALLOWLIST_ROOT", tmp_path)
    monkeypatch.setattr(engine, "MAX_MODELS_IN_MEMORY", 12)
    monkeypatch.setattr(engine, "MAX_MODEL_MEMORY_GB", 20)
    monkeypatch.setattr(engine, "_ensure_hf_revision", lambda *args: None)
    monkeypatch.setattr(engine, "COMMIT_HASHES", {"org/a": "v1"})
    for attr in ("embedding_models", "model_memory_usage", "model_last_used", "model_in_use_counts"):
        monkeypatch.setattr(engine, attr, {})
    exports = []
    tokenizers = []

    def tokenizer(source, *, revision, trust_remote_code, cache_dir):
        tokenizers.append(Path(cache_dir))
        return SimpleNamespace(revision=revision, trusted=trust_remote_code)

    def weights(source, *, revision, **kwargs):
        if Path(source).is_dir():
            source = f"org/{Path(source).resolve().name}"
        value = {"org/a": 10, "org/b": 20}[source] + int(revision[1:])

        def save(path):
            exports.append(Path(path))
            (Path(path) / "model.onnx").write_text(str(value))

        model = SimpleNamespace(value=value, eval=lambda: None, save_pretrained=save)
        model.to = lambda device: model
        return model

    def session(path, *, providers):
        return SimpleNamespace(value=int(Path(path).read_text()), providers=providers)

    torch = SimpleNamespace(device=str, cuda=SimpleNamespace(is_available=lambda: False))
    factory = SimpleNamespace(from_pretrained=weights)
    monkeypatch.setattr(engine, "_import_torch", lambda: torch)
    monkeypatch.setattr(engine, "_import_transformers", lambda: (factory, SimpleNamespace(from_pretrained=tokenizer)))
    monkeypatch.setattr(engine, "_import_optimum_ort_model", lambda: factory)
    monkeypatch.setattr(engine, "_import_onnxruntime", lambda: SimpleNamespace(InferenceSession=session))

    def encode(wrapper, texts):
        wrapper.load_model()
        model = wrapper.session if isinstance(wrapper, engine.ONNXEmbedder) else wrapper.model
        provider = getattr(model, "providers", [""])[0]
        assert engine.model_in_use_counts[wrapper.model_identifier] == 1
        return np.array(
            [
                [
                    model.value,
                    int(wrapper.tokenizer.revision[1:]),
                    wrapper.config.max_length,
                    wrapper.tokenizer.trusted,
                    provider == "CUDAExecutionProvider",
                ]
                for _ in texts
            ]
        )

    for wrapper in (engine.ONNXEmbedder, engine.HuggingFaceEmbedder):
        monkeypatch.setattr(wrapper, "create_embeddings", encode)

    def run(provider, alias="current", base=tmp_path, **changes):
        spec = {"provider": provider, "model_name_or_path": "org/a", "unload_timeout_seconds": 0, **changes}
        cfg = {"default_model_id": alias, "model_storage_base_dir": str(base), "models": {alias: spec}}
        return engine.create_embeddings_batch(["text"], {"embedding_config": cfg})[0]

    def restart():
        for key in list(engine.embedding_models):
            assert engine._remove_model(key)

    yield SimpleNamespace(run=run, restart=restart, exports=exports, tokenizers=tokenizers)
    restart()


@pytest.mark.parametrize("provider", ["huggingface", "onnx"])
def test_alias_rebinding_loads_matching_weights_and_tokenizer(local, provider):
    assert local.run(provider) == [11, 1, 512, 0, 0]
    assert local.run(provider, revision="v2") == [12, 2, 512, 0, 0]
    assert local.run(provider, revision="v2", model_name_or_path="org/b") == [22, 2, 512, 0, 0]
    assert local.run(provider, max_length=64) == [11, 1, 64, 0, 0]
    assert local.run(provider, trust_remote_code=True) == [11, 1, 512, 1, 0]
    assert len(set(local.tokenizers[:3])) == 3
    assert len(engine.embedding_models) == 5
    assert engine.embedding_models.keys() == engine.model_last_used.keys() == engine.model_memory_usage.keys()
    assert not engine.model_in_use_counts


@pytest.mark.parametrize("provider", ["huggingface", "onnx"])
def test_equivalent_effective_settings_share_one_runtime(local, provider):
    first = local.run(provider)
    assert local.run(provider, alias="second", revision="v1", max_length=512) == first
    assert len(local.tokenizers) == 1


@pytest.mark.parametrize("provider", ["huggingface", "onnx"])
def test_local_source_stays_bound_when_symlink_changes_during_load(local, provider, tmp_path, monkeypatch):
    first, second, current = tmp_path / "a", tmp_path / "b", tmp_path / "current"
    first.mkdir()
    second.mkdir()
    current.symlink_to(first, target_is_directory=True)
    model, tokenizer = engine._import_transformers()
    load_tokenizer = tokenizer.from_pretrained

    def retarget_after_tokenizer_load(source, **kwargs):
        result = load_tokenizer(source, **kwargs)
        if current.resolve() == first.resolve():
            current.unlink()
            current.symlink_to(second, target_is_directory=True)
        return result

    monkeypatch.setattr(tokenizer, "from_pretrained", retarget_after_tokenizer_load)
    monkeypatch.setattr(engine, "_import_transformers", lambda: (model, tokenizer))
    assert local.run(provider, model_name_or_path=str(current), revision="v1")[0] == 11
    assert local.run(provider, model_name_or_path=str(current), revision="v1")[0] == 21
    local.restart()
    assert local.run(provider, model_name_or_path=str(first), revision="v1")[0] == 11


def test_qwen_formatting_alias_shares_weights_but_keeps_its_own_runtime(local, tmp_path):
    source = tmp_path / "a"
    source.mkdir()
    qwen = tmp_path / "Qwen3-Embedding"
    qwen.symlink_to(source, target_is_directory=True)
    for path in (source, qwen):
        local.run("huggingface", model_name_or_path=str(path), revision="v1")
    assert len(engine.embedding_models) == 2
    assert len(set(local.tokenizers)) == 1


def test_onnx_restart_reuses_only_the_requested_revision(local):
    local.run("onnx")
    local.restart()
    assert local.run("onnx", revision="v2")[0] == 12
    local.restart()
    assert local.run("onnx")[0] == 11
    assert len(set(local.exports)) == len(local.exports) == 2


def test_backend_and_provider_order_are_runtime_options(local):
    local.run("huggingface")
    assert local.run("onnx", onnx_providers=["CUDAExecutionProvider", "CPUExecutionProvider"])[4] == 1
    assert local.run("onnx", onnx_providers=["CPUExecutionProvider", "CUDAExecutionProvider"])[4] == 0
    assert len(engine.embedding_models) == 3
    assert len(local.exports) == 1


@pytest.mark.parametrize("provider", ["huggingface", "onnx"])
def test_storage_root_isolation_and_eviction_release_the_correct_identity(local, provider, tmp_path, monkeypatch):
    monkeypatch.setattr(engine, "MAX_MODELS_IN_MEMORY", 1)
    local.run(provider)
    old = next(iter(engine.embedding_models))
    local.run(provider, base=tmp_path / "other")
    assert local.tokenizers[-1].is_relative_to(tmp_path / "other")
    assert old not in engine.embedding_models
    assert old not in engine.model_memory_usage
    assert old not in engine.model_last_used
    assert len(engine.embedding_models) == 1


@pytest.mark.parametrize("provider", ["huggingface", "onnx"])
def test_cache_does_not_retain_mutable_caller_config(local, provider, tmp_path):
    kind = engine.HFModelCfg if provider == "huggingface" else engine.ONNXModelCfg
    spec = kind(model_name_or_path="org/a", unload_timeout_seconds=0)
    cfg = {"default_model_id": "alias", "model_storage_base_dir": str(tmp_path), "models": {"alias": spec}}
    first = engine.create_embeddings_batch(["text"], {"embedding_config": cfg})[0]
    spec.max_length = 64
    assert engine.create_embeddings_batch(["text"], {"embedding_config": cfg})[0][2] == 64
    assert local.run(provider) == first


@pytest.mark.parametrize("provider", ["huggingface", "onnx"])
def test_evicted_wrapper_cannot_release_replacement_accounting(local, provider, monkeypatch):
    monkeypatch.setattr(engine, "MAX_MODELS_IN_MEMORY", 1)
    local.run(provider)
    old = next(iter(engine.embedding_models.values()))
    local.run(provider, revision="v2")
    local.run(provider)
    key = old.model_identifier
    assert engine.embedding_models[key] is not old
    old.unload_model()
    assert engine.model_memory_usage[key] > 0


def test_direct_onnx_exports_ignore_unversioned_artifacts(local, tmp_path):
    old = tmp_path / "model.onnx"
    old.write_text("41")
    for revision in ("v1", "v2"):
        spec = engine.ONNXModelCfg(model_name_or_path="org/a", revision=revision, unload_timeout_seconds=0)
        model = engine.ONNXEmbedder("alias", spec, str(tmp_path), model_storage_dir=str(tmp_path))
        model.load_model()
        assert model.session.value == 10 + int(revision[1:])
        model.unload_model()
    assert old.read_text() == "41"


def test_onnx_interrupted_export_marker_triggers_clean_reexport(local, tmp_path):
    spec = engine.ONNXModelCfg(model_name_or_path="org/a", revision="v1", unload_timeout_seconds=0)
    model = engine.ONNXEmbedder("alias", spec, str(tmp_path), model_storage_dir=str(tmp_path))
    artifact_dir = Path(model.model_specific_onnx_dir)
    (artifact_dir / "model.onnx").write_text("999")
    (artifact_dir / ".export.in_progress").write_text("interrupted\n", encoding="utf-8")
    model.load_model()
    assert model.session.value == 11
    assert not (artifact_dir / ".export.in_progress").exists()
    model.unload_model()
