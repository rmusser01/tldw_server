import asyncio
from pathlib import Path
from threading import Event
from types import SimpleNamespace

import pytest

from tldw_Server_API.app.core.Local_LLM.Huggingface_Handler import HuggingFaceHandler
from tldw_Server_API.app.core.Local_LLM.LLM_Inference_Exceptions import InferenceError, ModelDownloadError
from tldw_Server_API.app.core.Local_LLM.LLM_Inference_Schemas import HuggingFaceConfig


class _FakeTorch:
    bfloat16 = object()
    float16 = object()
    float32 = object()

    cuda = SimpleNamespace(is_available=lambda: False)


def _stub_hf_dependencies(monkeypatch, *, tokenizer_factory, model_factory):
    class FakeAutoModelForCausalLM:
        @staticmethod
        def from_pretrained(*args, **kwargs):
            return model_factory(*args, **kwargs)

    class FakeAutoTokenizer:
        @staticmethod
        def from_pretrained(*args, **kwargs):
            return tokenizer_factory(*args, **kwargs)

    def fake_bits_and_bytes_config(**kwargs):
        return {"bnb": kwargs}

    monkeypatch.setattr(
        HuggingFaceHandler,
        "_ensure_hf_dependencies",
        staticmethod(
            lambda: (
                _FakeTorch,
                FakeAutoModelForCausalLM,
                FakeAutoTokenizer,
                fake_bits_and_bytes_config,
                object(),
            )
        ),
    )


@pytest.mark.asyncio
async def test_hf_download_rejects_traversal(monkeypatch, tmp_path: Path):
    models_dir = tmp_path / "models"
    cfg = HuggingFaceConfig(models_dir=models_dir)
    handler = HuggingFaceHandler(cfg, global_app_config={})

    def _should_not_load_dependencies():
        raise AssertionError("HF dependencies should not be loaded for unsafe paths")

    monkeypatch.setattr(
        HuggingFaceHandler,
        "_ensure_hf_dependencies",
        staticmethod(_should_not_load_dependencies),
    )

    with pytest.raises(ModelDownloadError, match="allowed directories"):
        await handler.download_model("gpt2", save_directory="../evil")


@pytest.mark.asyncio
async def test_hf_cache_key_includes_quantization(monkeypatch, tmp_path: Path):
    cfg = HuggingFaceConfig(models_dir=tmp_path)
    handler = HuggingFaceHandler(cfg, global_app_config={})
    model_dir = tmp_path / "toy"
    model_dir.mkdir(parents=True, exist_ok=True)
    (model_dir / "config.json").write_text("{}")
    (model_dir / "tokenizer.json").write_text("{}")
    (model_dir / "model.safetensors").write_bytes(b"fixture weights")

    tok_calls = []
    model_calls = []

    def fake_tokenizer(*args, **kwargs):
        obj = object()
        tok_calls.append(obj)
        return obj

    def fake_model(*args, **kwargs):
        obj = object()
        model_calls.append(obj)
        return obj

    _stub_hf_dependencies(
        monkeypatch,
        tokenizer_factory=fake_tokenizer,
        model_factory=fake_model,
    )

    model_a, tok_a = await handler._load_model_and_tokenizer("toy", {"load_in_8bit": True})
    model_b, tok_b = await handler._load_model_and_tokenizer("toy", {"load_in_8bit": True})
    model_c, tok_c = await handler._load_model_and_tokenizer("toy", {"load_in_4bit": True})

    assert model_a is model_b
    assert tok_a is tok_b
    assert model_a is not model_c
    assert tok_a is not tok_c
    assert len(model_calls) == 2
    assert len(tok_calls) == 2


@pytest.fixture
def local_model(tmp_path: Path, monkeypatch):
    """Block the first weight load so another request can overlap it."""
    directory = tmp_path / "toy"
    directory.mkdir()
    (directory / "config.json").write_text("{}")
    (directory / "tokenizer.json").write_text("{}")
    (directory / "model.safetensors").write_bytes(b"fixture weights")
    handler = HuggingFaceHandler(HuggingFaceConfig(models_dir=tmp_path, max_loaded_models=3), {})
    started, release = Event(), Event()
    tokenizers, models = [], []

    def tokenizer_factory(path):
        tokenizers.append(path)
        return object()

    def model_factory(path, **kwargs):
        models.append(path)
        if len(models) == 1:
            started.set()
            if not release.wait(10):
                raise TimeoutError("First model load was never released")
        return object()

    _stub_hf_dependencies(monkeypatch, tokenizer_factory=tokenizer_factory, model_factory=model_factory)
    try:
        yield handler, str(directory), started, release, tokenizers, models
    finally:
        release.set()


@pytest.mark.asyncio
async def test_aliases_share_one_load_while_other_quantization_can_progress(local_model):
    handler, path, started, release, tokenizers, models = local_model
    load = handler._load_model_and_tokenizer
    first = asyncio.create_task(load("toy", {"load_in_4bit": True}))
    assert await asyncio.to_thread(started.wait, 5)
    alias = asyncio.create_task(load(path, {"bnb_4bit_quant_type": "nf4", "load_in_4bit": True}))
    other = await asyncio.wait_for(load("toy", {"load_in_8bit": True}), 5)
    release.set()
    pair = await first
    assert await alias is pair
    assert await load(path, {"load_in_4bit": True}) is pair
    assert pair[0] is not other[0]
    assert len(tokenizers) == len(models) == 2
    await handler.unload_model(path)
    assert not handler.loaded_models


@pytest.mark.asyncio
async def test_cancelled_first_caller_leaves_one_reusable_load(local_model):
    handler, path, started, release, tokenizers, models = local_model
    load = handler._load_model_and_tokenizer
    first = asyncio.create_task(load("toy"))
    assert await asyncio.to_thread(started.wait, 5)
    first.cancel()
    with pytest.raises(asyncio.CancelledError):
        await first
    release.set()
    pair = await load(path, {})
    assert await load("toy") is pair
    assert len(tokenizers) == len(models) == 1


@pytest.mark.asyncio
async def test_failed_weight_load_allows_retry_by_alias(local_model, monkeypatch):
    handler, path, _, release, _, _ = local_model
    release.set()
    with monkeypatch.context() as patch:

        def fail(*args, **kwargs):
            raise RuntimeError("weight load failed")

        _stub_hf_dependencies(patch, tokenizer_factory=lambda path: object(), model_factory=fail)
        with pytest.raises(InferenceError, match="weight load failed"):
            await handler._load_model_and_tokenizer("toy")
    pair = await handler._load_model_and_tokenizer(path)
    assert await handler._load_model_and_tokenizer("toy") is pair


@pytest.mark.asyncio
async def test_unload_by_name_prevents_pending_path_load_from_repopulating_cache(local_model):
    handler, path, started, release, _, _ = local_model
    pending = asyncio.create_task(handler._load_model_and_tokenizer(path))
    assert await asyncio.to_thread(started.wait, 5)
    await handler.unload_model("toy")
    release.set()
    pair = await pending
    assert not handler.loaded_models
    assert await handler._load_model_and_tokenizer("toy") is not pair


@pytest.mark.asyncio
async def test_unload_still_releases_weights_when_installation_disappears(local_model):
    handler, path, _, release, _, _ = local_model
    release.set()
    await handler._load_model_and_tokenizer("toy")
    Path(path).rename(Path(path).with_name("retired"))
    await handler.unload_model("toy")
    assert not handler.loaded_models
