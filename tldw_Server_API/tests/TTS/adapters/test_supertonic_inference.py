"""Offline Supertonic generation contracts for both ONNX model families."""

import asyncio
import gc
import importlib
import json
import weakref
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st

from tldw_Server_API.app.core.TTS import vendors
from tldw_Server_API.app.core.TTS.adapters.base import AudioFormat, TTSRequest
from tldw_Server_API.app.core.TTS.adapters.supertonic2_adapter import Supertonic2OnnxAdapter
from tldw_Server_API.app.core.TTS.adapters.supertonic_adapter import SupertonicOnnxAdapter
from tldw_Server_API.app.core.TTS.tts_exceptions import TTSModelLoadError, TTSValidationError

ADAPTERS = (SupertonicOnnxAdapter, Supertonic2OnnxAdapter)


@pytest.fixture(autouse=True)
def isolate_vendor_imports(monkeypatch):
    """Restore package attributes so lazy-import tests can inject standalone providers."""
    for cls in ADAPTERS:
        name = cls.PROVIDER_KEY
        monkeypatch.setattr(vendors, name, getattr(vendors, name, None), raising=False)


@pytest.fixture(params=ADAPTERS)
def adapter_cls(request):
    return request.param


def helper(cls):
    return importlib.import_module(f"{vendors.__name__}.{cls.PROVIDER_KEY}.helper")


@pytest.mark.asyncio
@pytest.mark.parametrize("bad", [0, -1, 21, True, 2.5, "5", None])
async def test_invalid_steps_precede_model_initialization(adapter_cls, bad):
    adapter = adapter_cls()
    with pytest.raises(TTSValidationError, match="step"):
        await adapter.generate(TTSRequest(text="Hello", extra_params={"total_step": bad}))


@pytest.mark.parametrize(
    "extras",
    [
        {"default_total_step": 0},
        {"default_total_step": 2.5},
        {"default_total_step": True},
        {"max_total_step": 21},
        {"max_total_step": 0},
        {"max_total_step": 4, "default_total_step": 5},
    ],
)
def test_invalid_deployment_steps(adapter_cls, extras):
    with pytest.raises(TTSValidationError, match="step"):
        adapter_cls({"extra_params": extras})


@pytest.mark.asyncio
async def test_operator_can_lower_step_ceiling(adapter_cls):
    adapter = adapter_cls({"extra_params": {"max_total_step": 7}})
    with pytest.raises(TTSValidationError, match="step"):
        await adapter.generate(TTSRequest(text="Hello", extra_params={"total_step": 8}))


@pytest.mark.parametrize("cls", ADAPTERS)
@given(st.text(alphabet="ab 한글!.\t", min_size=1, max_size=600), st.integers(1, 80))
def test_chunks_preserve_text(cls, text, bound):
    chunks = helper(cls).chunk_text(text, max_len=bound)
    assert all(0 < len(chunk) <= bound for chunk in chunks)
    assert "".join("".join(chunks).split()) == "".join(text.split())


def test_chunks_keep_paragraphs_and_abbreviations(adapter_cls):
    chunk = helper(adapter_cls).chunk_text
    assert chunk("Dr. Singh left. Hi!\n\nBye.", 19) == ["Dr. Singh left. Hi!", "Bye."]
    assert chunk("A little longer", 10) == ["A little", "longer"]


def invoke(cls, engine, text, steps, style, *, silence=0.3):
    args = (text,) if cls is SupertonicOnnxAdapter else (text, "ko")
    return engine(*args, style, steps, speed=1, silence_duration=silence)


@pytest.mark.parametrize("steps", [1, 5, 20])
def test_vector_runs_per_bounded_chunk(adapter_cls, steps):
    mod = helper(adapter_cls)
    calls, texts = [], []

    def process(batch, *languages):
        texts.extend(batch)
        if adapter_cls is Supertonic2OnnxAdapter:
            assert languages == (["ko"],)
        return np.ones((1, 1)), np.ones((1, 1))

    def estimate(_, feed):
        calls.append(int(feed["current_step"][0]))
        return [feed["noisy_latent"]]

    stub = SimpleNamespace(run=lambda *_: [np.array([1.0])])
    engine = mod.TextToSpeech(
        {"ae": {"sample_rate": 10, "base_chunk_size": 1}, "ttl": {"chunk_compress_factor": 1, "latent_dim": 1}},
        process,
        stub,
        stub,
        SimpleNamespace(run=estimate),
        SimpleNamespace(run=lambda *_: [np.zeros((1, 10))]),
    )
    style = mod.Style(np.ones((1, 1, 1)), np.ones((1, 1, 1)))
    text = "한" * 601
    invoke(adapter_cls, engine, text, steps, style)
    limit = 300 if adapter_cls is SupertonicOnnxAdapter else 120
    assert max(map(len, texts)) <= limit
    assert "".join(texts) == text
    assert calls == list(range(steps)) * len(texts)


@pytest.mark.parametrize("count", [1, 32, 64])
def test_waveform_assembly(adapter_cls, count, monkeypatch):
    mod = helper(adapter_cls)
    engine = object.__new__(mod.TextToSpeech)
    engine.sample_rate = 10
    engine._infer = lambda texts, *_: (np.full((1, 2), float(texts[0])), np.array([0.2]))
    style = mod.Style(np.ones((1, 1, 1)), np.ones((1, 1, 1)))
    concat = np.concatenate
    copied = []

    def join(parts, axis):
        copied.append(sum(p.size for p in parts))
        return concat(parts, axis=axis)

    with monkeypatch.context() as scoped:
        scoped.setattr(np, "concatenate", join)
        wave, duration = invoke(adapter_cls, engine, "\n\n".join(map(str, range(count))), 5, style)
    expected = [n for i in range(count) for n in (i, i, 0, 0, 0)][:-3]
    assert wave.tolist() == [expected]
    assert duration[0] == pytest.approx(0.5 * count - 0.3)
    assert copied == ([] if count == 1 else [len(expected)])


def write_style(path: Path, value: int):
    tensor = {"dims": [1, 1, 1], "data": [value]}
    path.write_text(json.dumps({"style_ttl": tensor, "style_dp": tensor}))


@pytest.mark.asyncio
async def test_styles_reuse_refresh_and_release(adapter_cls, tmp_path, monkeypatch):
    mod = helper(adapter_cls)
    first, other = tmp_path / "one.json", tmp_path / "two.json"
    write_style(first, 1)
    write_style(other, 2)
    loads, values, references = [], [], []
    original = json.load

    def load(fp, *args, **kwargs):
        if Path(fp.name).parent == tmp_path:
            loads.append(Path(fp.name))
        return original(fp, *args, **kwargs)

    class Engine:
        sample_rate = 24000

        def __call__(self, *args):
            style = args[-3]
            values.append((style.ttl.item(), style.dp.item()))
            references.append(weakref.ref(style.ttl))
            assert not style.ttl.flags.writeable and not style.dp.flags.writeable
            return np.ones((1, 240)), np.array([0.01])

    monkeypatch.setattr(json, "load", load)
    monkeypatch.setattr(
        vendors,
        adapter_cls.PROVIDER_KEY,
        SimpleNamespace(load_text_to_speech=lambda *_: Engine(), load_voice_style=mod.load_voice_style),
    )
    adapter = adapter_cls(
        {
            "model_path": str(tmp_path),
            "extra_params": {
                "voice_styles_dir": str(tmp_path),
                "voice_files": {"one": first.name, "two": other.name},
                "default_voice": "one",
            },
        }
    )

    def generate(voice="one"):
        return adapter.generate(TTSRequest(text="hello", voice=voice, format=AudioFormat.WAV))

    try:
        await asyncio.gather(*(generate() for _ in range(5)))
        await generate("two")
        await generate()
        assert loads == [first, other]
        assert values == [(1, 1)] * 5 + [(2, 2), (1, 1)]
        replacement = tmp_path / "new.json"
        write_style(replacement, 3)
        replacement.replace(first)
        await generate()
        assert values[-1] == (3, 3)
        first.write_text('{"style_ttl": {}}')
        with pytest.raises(TTSModelLoadError):
            await generate()
        write_style(first, 4)
        await generate()
        assert values[-1] == (4, 4)
        assert loads == [first, other, first, first, first]
    finally:
        await adapter.close()
    # Pool threads and the failed reload's traceback can briefly outlive the calls; let both go.
    await asyncio.get_running_loop().shutdown_default_executor()
    gc.collect()
    assert all(ref() is None for ref in references)


@pytest.mark.asyncio
async def test_eviction_releases_cached_styles_and_failed_reload_drops_stale_entry(
    adapter_cls, tmp_path, monkeypatch
):
    mod = helper(adapter_cls)
    style_path = tmp_path / "one.json"
    write_style(style_path, 1)
    references: list[weakref.ReferenceType] = []

    class Engine:
        sample_rate = 24000

        def __call__(self, *args):
            style = args[-3]
            references.append(weakref.ref(style.ttl))
            return np.ones((1, 240)), np.array([0.01])

    monkeypatch.setattr(
        vendors,
        adapter_cls.PROVIDER_KEY,
        SimpleNamespace(load_text_to_speech=lambda *_: Engine(), load_voice_style=mod.load_voice_style),
    )
    adapter = adapter_cls(
        {
            "model_path": str(tmp_path),
            "extra_params": {
                "voice_styles_dir": str(tmp_path),
                "voice_files": {"one": style_path.name},
                "default_voice": "one",
            },
        }
    )

    try:
        await adapter.generate(TTSRequest(text="hello", voice="one", format=AudioFormat.WAV))
        assert adapter._load_voice_style is not None
        assert style_path in adapter._load_voice_style._styles

        # Failed reload must evict the stale cache entry immediately (no ABA stale reuse).
        style_path.write_text('{"style_ttl": {}}')
        with pytest.raises(TTSModelLoadError):
            await adapter.generate(TTSRequest(text="hello", voice="one", format=AudioFormat.WAV))
        assert style_path not in adapter._load_voice_style._styles

        # Reload valid style, then simulate TTSResourceManager eviction callback.
        write_style(style_path, 2)
        await adapter.generate(TTSRequest(text="hello", voice="one", format=AudioFormat.WAV))
        assert style_path in adapter._load_voice_style._styles

        await adapter._release_evicted_model()
        assert adapter._engine is None
        assert adapter._load_voice_style is None
    finally:
        await adapter.close()
    # Pool threads and the failed reload's traceback can briefly outlive the calls; let both go.
    await asyncio.get_running_loop().shutdown_default_executor()
    gc.collect()
    assert all(ref() is None for ref in references)
