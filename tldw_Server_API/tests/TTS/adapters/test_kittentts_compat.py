import builtins
import importlib.util
import json
import sys
from types import SimpleNamespace

import numpy as np
import pytest

pytestmark = pytest.mark.unit


def test_missing_dependency_helpers_preserve_context_and_log(monkeypatch):
    from tldw_Server_API.app.core.TTS.vendors import kittentts_compat as mod

    warnings: list[str] = []

    def fake_warning(message, *args, **_kwargs):
        warnings.append(str(message).format(*args))

    monkeypatch.setattr(mod.logger, "warning", fake_warning)

    exc = ImportError("broken optional dependency")
    mod._log_optional_dependency_fallback("onnxruntime", exc)
    missing = mod._missing_dependency_callable("onnxruntime", "runtime sessions", exc)

    with pytest.raises(ImportError, match="onnxruntime is required for KittenTTS runtime sessions"):
        missing()

    assert warnings
    assert "onnxruntime" in warnings[0]


@pytest.fixture(params=["phonemizer", "phonemizer.backend.espeak.wrapper"])
def missing_phonemizer(request, monkeypatch, failure):
    """Load a private runtime so failing imports leave other adapters untouched."""
    from tldw_Server_API.app.core.TTS.vendors import kittentts_compat

    cause = failure("unavailable phonemizer dependency")

    def import_dependency(name, *args, **kwargs):
        if name == request.param:
            raise cause
        if name == "phonemizer":
            return SimpleNamespace()
        return builtins.__import__(name, *args, **kwargs)

    spec = importlib.util.spec_from_file_location("_kitten_missing_phonemizer", kittentts_compat.__file__)
    assert spec is not None and spec.loader is not None
    runtime = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, spec.name, runtime)
    runtime.__builtins__ = dict(vars(builtins), __import__=import_dependency)
    spec.loader.exec_module(runtime)
    runtime.espeakng_loader = SimpleNamespace(
        get_library_path=lambda: "/fake/libespeak.so",
        get_data_path=lambda: "/fake/espeak-data",
    )
    return runtime, cause


@pytest.mark.parametrize("failure", [ImportError, OSError])
@pytest.mark.parametrize("setter", ["set_library", "set_data_path"])
def test_espeak_setter_preserves_import_cause(missing_phonemizer, setter):
    """Exercise each lazy setter after Python clears the exception variable."""
    runtime, cause = missing_phonemizer
    with pytest.raises(ImportError, match="phonemizer is required") as caught:
        getattr(runtime.EspeakWrapper, setter)("/unused")
    assert caught.value.__cause__ is cause


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", [ImportError, OSError])
async def test_missing_phonemizer_reaches_kitten_provider_error(missing_phonemizer, monkeypatch):
    """Real runtime setup with available loader paths reports the missing dependency."""
    from tldw_Server_API.app.core.TTS.adapters import kitten_tts_adapter as adapter
    from tldw_Server_API.app.core.TTS.tts_exceptions import TTSProviderInitializationError

    runtime, cause = missing_phonemizer
    monkeypatch.setattr(adapter, "KittenRuntime", runtime.KittenRuntime)
    monkeypatch.setattr(adapter, "download_model_assets", lambda *args, **kwargs: object())
    provider = adapter.KittenTTSAdapter({"auto_download": False})

    with pytest.raises(TTSProviderInitializationError) as caught:
        await provider._load_runtime_for_model(provider.model_name)

    assert "phonemizer is required" in caught.value.details["error"]
    assert isinstance(caught.value.__cause__, ImportError)
    assert caught.value.__cause__.__cause__ is cause


def test_initialize_espeak_paths_uses_espeakng_loader(monkeypatch):
    from tldw_Server_API.app.core.TTS.vendors import kittentts_compat as mod

    calls: list[tuple[str, str]] = []

    class FakeWrapper:
        @staticmethod
        def set_library(path):
            calls.append(("library", path))

        @staticmethod
        def set_data_path(path):
            calls.append(("data", path))

    monkeypatch.setattr(mod, "EspeakWrapper", FakeWrapper)
    monkeypatch.setattr(mod.espeakng_loader, "get_library_path", lambda: "/fake/libespeak.so")
    monkeypatch.setattr(mod.espeakng_loader, "get_data_path", lambda: "/fake/espeak-data")

    mod.initialize_espeak_paths()

    assert calls == [
        ("library", "/fake/libespeak.so"),
        ("data", "/fake/espeak-data"),
    ]


def test_download_model_assets_uses_config_json_file_selection(monkeypatch, tmp_path):
    from tldw_Server_API.app.core.TTS.vendors import kittentts_compat as mod

    config_path = tmp_path / "config.json"
    model_path = tmp_path / "kitten.onnx"
    voices_path = tmp_path / "voices.npz"

    config_path.write_text(
        json.dumps(
            {
                "type": "ONNX1",
                "model_file": model_path.name,
                "voices": voices_path.name,
                "speed_priors": {"expr-voice-5-m": 1.1},
                "voice_aliases": {"Bella": "expr-voice-2-f"},
            }
        ),
        encoding="utf-8",
    )
    model_path.write_bytes(b"onnx")
    voices_path.write_bytes(b"npz")

    downloads = []

    def fake_hf_hub_download(*, repo_id, filename, cache_dir=None, revision=None, local_files_only=False):
        downloads.append((repo_id, filename, cache_dir, revision, local_files_only))
        mapping = {
            "config.json": config_path,
            model_path.name: model_path,
            voices_path.name: voices_path,
        }
        return str(mapping[filename])

    monkeypatch.setattr(mod, "hf_hub_download", fake_hf_hub_download)

    assets = mod.download_model_assets(
        "kitten-tts-nano-0.8",
        cache_dir=str(tmp_path / "cache"),
        auto_download=False,
    )

    assert assets.repo_id == "KittenML/kitten-tts-nano-0.8-fp32"
    assert assets.revision == mod.PINNED_MODEL_REVISIONS["KittenML/kitten-tts-nano-0.8-fp32"]
    assert assets.model_path == model_path
    assert assets.voices_path == voices_path
    assert assets.voice_aliases["Bella"] == "expr-voice-2-f"
    assert downloads[0] == (
        "KittenML/kitten-tts-nano-0.8-fp32",
        "config.json",
        str(tmp_path / "cache"),
        mod.PINNED_MODEL_REVISIONS["KittenML/kitten-tts-nano-0.8-fp32"],
        True,
    )


def test_download_model_assets_accepts_explicit_commit_revision(monkeypatch, tmp_path):
    from tldw_Server_API.app.core.TTS.vendors import kittentts_compat as mod

    config_path = tmp_path / "config.json"
    model_path = tmp_path / "kitten.onnx"
    voices_path = tmp_path / "voices.npz"

    config_path.write_text(
        json.dumps(
            {
                "type": "ONNX1",
                "model_file": model_path.name,
                "voices": voices_path.name,
            }
        ),
        encoding="utf-8",
    )
    model_path.write_bytes(b"onnx")
    voices_path.write_bytes(b"npz")

    downloads = []

    def fake_hf_hub_download(*, repo_id, filename, cache_dir=None, revision=None, local_files_only=False):
        downloads.append((repo_id, filename, revision, local_files_only))
        mapping = {
            "config.json": config_path,
            model_path.name: model_path,
            voices_path.name: voices_path,
        }
        return str(mapping[filename])

    monkeypatch.setattr(mod, "hf_hub_download", fake_hf_hub_download)

    assets = mod.download_model_assets(
        "KittenML/kitten-tts-mini-0.8",
        auto_download=True,
        revision="deadbeef1",
    )

    assert assets.repo_id == "KittenML/kitten-tts-mini-0.8"
    assert assets.revision == "deadbeef1"
    assert downloads[0] == (
        "KittenML/kitten-tts-mini-0.8",
        "config.json",
        "deadbeef1",
        False,
    )


def test_download_model_assets_rejects_branch_revision(monkeypatch):
    from tldw_Server_API.app.core.TTS.vendors import kittentts_compat as mod

    monkeypatch.setattr(
        mod,
        "hf_hub_download",
        lambda **_kwargs: pytest.fail("revision validation should happen before downloads"),
    )

    with pytest.raises(ValueError, match="immutable Hugging Face commit hash"):
        mod.download_model_assets(
            "KittenML/kitten-tts-mini-0.8",
            auto_download=False,
            revision="main",
        )


def test_kitten_runtime_resolves_display_names_case_insensitively(monkeypatch, tmp_path):
    from tldw_Server_API.app.core.TTS.vendors import kittentts_compat as mod

    assets = mod.KittenModelAssets(
        repo_id="KittenML/kitten-tts-nano-0.8-fp32",
        revision="8d6d5a1851ffd13c894c40227c888302c2a86ef7",
        config_path=tmp_path / "config.json",
        model_path=tmp_path / "kitten.onnx",
        voices_path=tmp_path / "voices.npz",
        speed_priors={},
        voice_aliases={"Bella": "expr-voice-2-f", "Leo": "expr-voice-5-f"},
    )

    monkeypatch.setattr(mod, "initialize_espeak_paths", lambda: None)
    monkeypatch.setattr(mod.ort, "InferenceSession", lambda *_args, **_kwargs: object())
    monkeypatch.setattr(
        mod.np,
        "load",
        lambda *_args, **_kwargs: {
            "expr-voice-2-f": np.ones((2, 3), dtype=np.float32),
            "expr-voice-5-f": np.ones((2, 3), dtype=np.float32),
        },
    )

    class FakeBackend:
        def phonemize(self, texts):
            return texts

    monkeypatch.setattr(
        mod.phonemizer.backend,
        "EspeakBackend",
        lambda **_kwargs: FakeBackend(),
    )
    monkeypatch.setattr(mod, "TextPreprocessor", lambda **_kwargs: lambda text: text)

    runtime = mod.KittenRuntime(assets)

    assert runtime.available_voices == ["Bella", "Leo"]
    assert runtime.resolve_voice("bella") == "expr-voice-2-f"
    assert runtime.resolve_voice("Leo") == "expr-voice-5-f"
