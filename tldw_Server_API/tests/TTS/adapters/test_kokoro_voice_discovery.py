import numpy as np
import pytest

from tldw_Server_API.app.core.TTS.adapters.kokoro_adapter import KokoroAdapter
from tldw_Server_API.app.core.TTS.kokoro_voice_mix import KOKORO_ENGLISH_VOICES

pytestmark = pytest.mark.unit

def _write_bundle(path, ids):
    with open(path, "wb") as f:  # file handle: np.savez would append ".npz" to a bare path
        np.savez(f, **{i: np.zeros((510, 1, 256), np.float32) for i in ids})

def test_onnx_bundle_lists_english_voices_only(tmp_path):
    bundle = tmp_path / "voices-v1.0.bin"
    _write_bundle(bundle, ["af_nicole", "bf_lily", "jf_alpha", "zm_yunxi"])
    adapter = KokoroAdapter({"kokoro_use_onnx": True, "kokoro_voices_json": str(bundle)})
    adapter._load_dynamic_voices()
    assert {v.id for v in adapter._dynamic_voices} == {"af_nicole", "bf_lily"}
    lily = next(v for v in adapter._dynamic_voices if v.id == "bf_lily")
    assert (lily.name, lily.gender, lily.language) == ("Lily", "female", "en-gb")

def test_pytorch_voice_dir_lists_english_pt_files(tmp_path):
    (tmp_path / "af_nicole.pt").write_bytes(b"x")
    (tmp_path / "jf_alpha.pt").write_bytes(b"x")
    adapter = KokoroAdapter({"kokoro_use_onnx": False, "kokoro_voices_json": str(tmp_path),
                             "kokoro_voice_dir": str(tmp_path)})
    adapter._load_dynamic_voices()
    assert "af_nicole" in adapter.known_voice_ids() and "jf_alpha" not in adapter.known_voice_ids()

def test_pytorch_without_voice_files_falls_back_to_known_english_list(tmp_path):
    missing = str(tmp_path / "missing")
    adapter = KokoroAdapter({"kokoro_use_onnx": False, "kokoro_voices_json": missing, "kokoro_voice_dir": missing})
    adapter._load_dynamic_voices()
    assert adapter.known_voice_ids() == set(KOKORO_ENGLISH_VOICES)

def test_process_voice_keeps_discovered_ids_and_recipes(tmp_path):
    bundle = tmp_path / "v.bin"
    _write_bundle(bundle, ["af_nicole"])
    adapter = KokoroAdapter({"kokoro_use_onnx": True, "kokoro_voices_json": str(bundle)})
    adapter._load_dynamic_voices()
    assert adapter._process_voice("af_nicole") == "af_nicole"
    assert adapter._process_voice("af_bella+af_sky") == "af_bella+af_sky"

def test_loading_twice_keeps_discovered_voices(tmp_path):
    bundle = tmp_path / "v.bin"
    _write_bundle(bundle, ["af_nicole"])
    adapter = KokoroAdapter({"kokoro_use_onnx": True, "kokoro_voices_json": str(bundle)})
    adapter._load_dynamic_voices()
    adapter._load_dynamic_voices()
    assert "af_nicole" in adapter.known_voice_ids()

def test_process_voice_unknown_name_still_falls_back_and_warns(monkeypatch):
    warnings = []
    monkeypatch.setattr("tldw_Server_API.app.core.TTS.adapters.kokoro_adapter.logger.warning",
                        lambda msg, *a, **k: warnings.append(msg))
    assert KokoroAdapter({})._process_voice("nobody") == "af_bella"
    assert warnings


@pytest.mark.parametrize("content", [b"", b"not a zip"])
def test_unreadable_onnx_bundle_keeps_discovery_best_effort(tmp_path, content):
    bundle = tmp_path / "voices-v1.0.bin"
    bundle.write_bytes(content)
    adapter = KokoroAdapter({"kokoro_use_onnx": True, "kokoro_voices_json": str(bundle)})
    adapter._load_dynamic_voices()
    assert adapter._dynamic_voices == []
    assert set(adapter.VOICES) <= set(adapter.known_voice_ids())


def test_pytorch_prefers_installed_voice_directory_over_onnx_bundle(tmp_path) -> None:
    """Availability should reflect the files that the selected backend loads."""
    bundle = tmp_path / "onnx.bin"
    _write_bundle(bundle, ["bf_lily"])
    voices = tmp_path / "voices"
    voices.mkdir()
    (voices / "af_nicole.pt").touch()
    adapter = KokoroAdapter({
        "kokoro_use_onnx": False,
        "kokoro_voices_json": str(bundle),
        "kokoro_voice_dir": str(voices),
    })
    adapter._load_dynamic_voices()
    assert {v.id for v in adapter._dynamic_voices} == {"af_nicole"}
