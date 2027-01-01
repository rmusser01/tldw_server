"""Local ASR revisions must agree across processors, models, and active requests."""

import gc
import sys
import weakref
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from threading import Event
from types import SimpleNamespace

import numpy as np
import pytest

from tldw_Server_API.app.core.Ingestion_Media_Processing.Audio import (
    Audio_Transcription_Qwen3ASR as qwen,
)
from tldw_Server_API.app.core.Ingestion_Media_Processing.Audio import (
    Audio_Transcription_VibeVoice as vibe,
)

pytestmark = pytest.mark.unit


@pytest.fixture
def components(monkeypatch, tmp_path):
    calls = Counter()
    entered = Event()
    resume = Event()

    class Processor:
        def __init__(self, revision):
            self.revision = revision

        def __call__(self, **kwargs):
            return {"processor_revision": self.revision}

    class Model:
        device = "cpu"

        def __init__(self, revision):
            self.revision = revision

        def to(self, device):
            return self

        def eval(self):
            pass

        def align(self, processor_revision):
            assert self.revision == processor_revision
            if self.revision == "A":
                entered.set()
                assert resume.wait(timeout=10)
            return [{"word": self.revision, "start": 0, "end": 1}]

    def loader(cls):
        def load(path, *, revision, local_files_only, **kwargs):
            calls[(cls.__name__, revision, local_files_only)] += 1
            if cls is Model and revision == "broken":
                raise OSError("incomplete model")
            return cls(revision)

        return SimpleNamespace(from_pretrained=load)

    monkeypatch.setitem(sys.modules, "transformers", SimpleNamespace(
        AutoProcessor=loader(Processor), AutoModelForCausalLM=loader(Model),
    ))
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(
        float32="float32", float16="float16", bfloat16="bfloat16", no_grad=nullcontext,
    ))
    monkeypatch.setattr(qwen, "_MODEL_CACHE", {})
    monkeypatch.setattr(qwen, "_ALIGNER_CACHE", {})
    monkeypatch.setattr(vibe, "_MODEL_CACHE", {})
    settings = {
        "model_path": str(tmp_path), "aligner_path": str(tmp_path), "model_id": str(tmp_path),
        "cache_dir": str(tmp_path), "allow_download": False, "device": "cpu", "dtype": "float32",
    }
    return settings, calls, entered, resume


@pytest.mark.parametrize(("load", "field"), [
    (qwen._load_qwen3_asr_model, "model_revision"),
    (qwen._load_forced_aligner, "aligner_revision"),
    (vibe._load_local_components, "model_revision"),
])
def test_replacing_revision_drops_stale_cache_after_success(components, load, field):
    settings, calls, _, _ = components
    old = load({**settings, field: "A"})
    old_ref = weakref.ref(old[1])
    with pytest.raises(OSError, match="incomplete model"):
        load({**settings, field: "broken"})
    assert load({**settings, field: "A"})[1] is old[1]

    current = load({**settings, field: "B"})
    assert [obj.revision for obj in current[:2]] == ["B", "B"]
    assert load({**settings, field: " B "})[1] is current[1]
    assert calls[("Processor", "B", True)] == calls[("Model", "B", True)] == 1
    assert old_ref().revision == "A"
    del old
    gc.collect()
    assert old_ref() is None


def test_aligner_respects_changed_offline_policy(components):
    settings, calls, _, _ = components
    online = qwen._load_forced_aligner({**settings, "allow_download": True})
    offline = qwen._load_forced_aligner(settings)
    assert online[1] is not offline[1]
    assert calls[("Model", None, True)] == calls[("Model", None, False)] == 1


def test_vibevoice_reopens_model_in_selected_cache_directory(components, tmp_path):
    settings, _, _, _ = components
    original = vibe._load_local_components(settings)
    changed = {**settings, "cache_dir": str(tmp_path / "second")}
    selected = vibe._load_local_components(changed)
    assert selected[1] is not original[1]
    assert vibe._load_local_components(changed)[1] is selected[1]


def test_aligner_revision_changes_during_inference_keep_model_cache_and_active_pair(components):
    settings, _, entered, resume = components
    settings.update(model_revision="main", aligner_revision="A")
    asr_model = qwen._load_qwen3_asr_model(settings)[1]
    waveform = np.zeros(16, dtype=np.float32)
    with ThreadPoolExecutor(max_workers=1) as executor:
        request = executor.submit(qwen._run_forced_alignment, "speech", waveform, 16000, settings, None)
        try:
            assert entered.wait(timeout=10)
            current = {**settings, "aligner_revision": "B"}
            assert qwen._run_forced_alignment("speech", waveform, 16000, current, None)[0]["word"] == "B"
            assert qwen._load_qwen3_asr_model(current)[1] is asr_model
        finally:
            resume.set()
        assert request.result(timeout=10)[0]["word"] == "A"
