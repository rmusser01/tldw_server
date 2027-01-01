"""Check Parakeet artifact selection with tiny offline graphs and real CPU inference."""

import base64
import fnmatch
import json
from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pytest

from tldw_Server_API.app.core.exceptions import STTExecutionUnsupportedError
from tldw_Server_API.app.core.Ingestion_Media_Processing.Audio import Audio_Transcription_Parakeet_ONNX as parakeet

pytestmark = pytest.mark.unit

# ONNX IR 8/opset 13, one float32 waveforms[1,samples] input, constant int64
# token_ids[1,3] output [0,2,1]. This fixture runs without the ONNX compiler.
TOKEN_GRAPH = base64.b64decode(
    "CAg6cRIWcGFyYWtlZXRfYXJ0aWZhY3RfdGVzdCoWCAEIAxAHOgMAAgFCCXRva2VuX2lkc1oiCgl3"
    "YXZlZm9ybXMSFQoTCAESDwoCCAEKCRIHc2FtcGxlc2IbCgl0b2tlbl9pZHMSDgoMCAcSCAoCCAEKAggDQgIQDQ=="
)
VOCAB = {"▁café": 0, "<blank>": 1, "▁東京": 2}
AUDIO = np.full(1600, 0.25, dtype=np.float32)


@pytest.fixture(autouse=True)
def isolate_loader(monkeypatch, tmp_path):
    pytest.importorskip("onnxruntime")
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: tmp_path))
    monkeypatch.setattr(parakeet, "get_stt_config", lambda: {})
    parakeet.unload_onnx_models()
    yield
    parakeet.unload_onnx_models()


@pytest.mark.parametrize("chunk_duration", [None, 0.05])
def test_local_single_graph_preserves_token_zero_and_unicode(tmp_path, chunk_duration):
    (tmp_path / "speech.onnx").write_bytes(TOKEN_GRAPH)
    (tmp_path / "vocab.json").write_text(json.dumps(VOCAB))
    text = parakeet.transcribe_with_parakeet_onnx(
        AUDIO, model_path=str(tmp_path), chunk_duration=chunk_duration, overlap_duration=0, merge_algo="simple"
    )
    expected = "café 東京" if chunk_duration is None else "café 東京 café 東京"
    assert text == expected


def test_legacy_download_and_fresh_process_cache_keep_revision_pair(monkeypatch, tmp_path):
    revision = ["release/a"]
    model_id = "org/speech"
    exports = {
        "release/a": {"▁café": 0, "<blank>": 1, "▁東京": 2},
        "release_a": {"▁Łódź": 0, "<blank>": 1, "▁서울": 2},
    }
    calls = []

    def download(*, repo_id, revision, allow_patterns, **kwargs):
        assert repo_id == model_id
        path = tmp_path / "snapshots" / revision
        if kwargs.get("local_files_only"):
            if path.is_dir():
                return str(path)
            raise FileNotFoundError
        calls.append(revision)
        assert "local_dir" not in kwargs
        assert not kwargs["force_download"]
        path.mkdir(parents=True, exist_ok=True)
        for name, content in {
            "asr.onnx": TOKEN_GRAPH,
            "vocab.json": json.dumps(exports[revision]).encode(),
        }.items():
            if any(fnmatch.fnmatch(name, pattern) for pattern in allow_patterns):
                (path / name).write_bytes(content)
        return str(path)

    monkeypatch.setattr(parakeet, "_resolve_snapshot_download", lambda: download)
    monkeypatch.setattr(parakeet, "get_stt_config", lambda: {"parakeet_onnx_revision": revision[0]})
    for rev, expected in (("release/a", "café 東京"), ("release_a", "Łódź 서울"), ("release/a", "café 東京")):
        parakeet.unload_onnx_models()
        revision[0] = rev
        assert parakeet.transcribe_with_parakeet_onnx(AUDIO, model_path=model_id) == expected
    assert calls == ["release/a", "release_a"]


@pytest.mark.parametrize("kind", ["missing", "empty", "malformed", "duplicate_id", "two_graphs", "tdt_fragment"])
def test_incomplete_single_artifact_rejects_planning_and_execution(tmp_path, kind):
    (tmp_path / ("encoder-model.onnx" if kind == "tdt_fragment" else "model.onnx")).write_bytes(TOKEN_GRAPH)
    if kind != "missing":
        vocab = {"empty": "{}", "malformed": "{oops", "duplicate_id": '{"a": 0, "b": 0}'}.get(kind, json.dumps(VOCAB))
        (tmp_path / "vocab.json").write_text(vocab)
    if kind == "two_graphs":
        (tmp_path / "another.onnx").write_bytes(TOKEN_GRAPH)
    with pytest.raises(STTExecutionUnsupportedError, match="(?i)graph|vocab|tokenizer|artifact"):
        parakeet.validate_local_onnx_artifact(tmp_path)
    assert parakeet.transcribe_with_parakeet_onnx(AUDIO, model_path=str(tmp_path)).startswith("[Error:")
    assert not parakeet._onnx_model_cache


def test_unknown_emitted_token_is_model_error_instead_of_partial_or_silent_text(tmp_path):
    (tmp_path / "model.onnx").write_bytes(TOKEN_GRAPH)
    (tmp_path / "vocab.json").write_text(json.dumps({"<pad>": 0, "<blank>": 1}))
    for chunk in (None, 0.05):
        text = parakeet.transcribe_with_parakeet_onnx(
            AUDIO, model_path=str(tmp_path), chunk_duration=chunk, overlap_duration=0,
        )
        assert text.startswith("[Error:")


def test_huggingface_tokenizer_uses_its_exported_decoder(tmp_path):
    tokenizers = pytest.importorskip("tokenizers")
    model = tokenizers.Tokenizer(tokenizers.models.WordPiece({"rés": 0, "[PAD]": 1, "##umé": 2}))
    model.add_special_tokens(["[PAD]"])
    model.decoder = tokenizers.decoders.WordPiece()
    model.save(str(tmp_path / "tokenizer.json"))
    (tmp_path / "speech.onnx").write_bytes(TOKEN_GRAPH)
    assert parakeet.transcribe_with_parakeet_onnx(AUDIO, model_path=str(tmp_path)) == "résumé"


def test_unsupported_single_graph_returns_a_model_error(tmp_path):
    from onnxruntime.datasets import get_example

    (tmp_path / "model.onnx").write_bytes(Path(get_example("mul_1.onnx")).read_bytes())
    (tmp_path / "vocab.json").write_text(json.dumps(VOCAB))
    assert parakeet.transcribe_with_parakeet_onnx(AUDIO, model_path=str(tmp_path)).startswith("[Error:")
    assert not parakeet._onnx_model_cache


def test_complete_revision_in_real_hub_cache_works_offline(monkeypatch, tmp_path):
    import huggingface_hub
    from huggingface_hub import constants

    cache = tmp_path / "hub"
    revision = "a" * 40
    model = cache / "models--org--cached"
    (model / "refs").mkdir(parents=True)
    (model / "refs" / "main").write_text(revision)
    snapshot = model / "snapshots" / revision
    snapshot.mkdir(parents=True)
    (snapshot / "model.onnx").write_bytes(TOKEN_GRAPH)
    (snapshot / "vocab.json").write_text(json.dumps(VOCAB))
    monkeypatch.setattr(constants, "HF_HUB_CACHE", str(cache))
    monkeypatch.setattr(constants, "HF_HUB_OFFLINE", True)
    observed_download = Mock(wraps=huggingface_hub.snapshot_download)
    with monkeypatch.context() as patched:
        patched.setattr(huggingface_hub, "snapshot_download", observed_download)
        assert parakeet.transcribe_with_parakeet_onnx(AUDIO, model_path="org/cached") == "café 東京"
    parakeet.unload_onnx_models()
    assert parakeet.transcribe_with_parakeet_onnx(AUDIO, model_path="org/cached") == "café 東京"
    observed_download.assert_called_once()


def test_incomplete_old_cache_repairs_from_one_complete_revision(monkeypatch, tmp_path):
    partial = tmp_path / ".cache" / "parakeet_onnx" / "org_custom_default"
    partial.mkdir(parents=True)
    (partial / "vocab.json").write_text(json.dumps({"▁stale": 0, "<blank>": 1, "▁stale2": 2}))
    replacement = tmp_path / "snapshot"
    replacement.mkdir()
    (replacement / "model.onnx").write_bytes(TOKEN_GRAPH)
    calls = []

    def fetch(**kwargs):
        if kwargs["local_files_only"]:
            raise FileNotFoundError
        calls.append(kwargs)
        return str(replacement)

    monkeypatch.setattr(parakeet, "_resolve_snapshot_download", lambda: fetch)
    assert parakeet.transcribe_with_parakeet_onnx(AUDIO, model_path="org/custom").startswith("[Error:")
    assert not parakeet._onnx_model_cache
    (replacement / "vocab.json").write_text(json.dumps(VOCAB))
    assert parakeet.transcribe_with_parakeet_onnx(AUDIO, model_path="org/custom") == "café 東京"
    assert len(calls) == 2 and all(not call["force_download"] for call in calls)


def _graph_fixture(name):
    fixture = Path(__file__).with_name("fixtures") / "parakeet_constant_graphs.json"
    return base64.b64decode(json.loads(fixture.read_text())[name])


def test_real_tdt_encoder_decoder_and_vocabulary_transcribe_offline(tmp_path):
    pytest.importorskip("onnx_asr")
    # IR8/opset13: encoder emits one frame; decoder emits token 1 and advances one
    # frame. Its recurrent state tensors have the names and shapes onnx-asr consumes.
    for filename in ("encoder-model.onnx", "decoder_joint-model.onnx"):
        (tmp_path / filename).write_bytes(_graph_fixture(filename))
    (tmp_path / "nemo80.onnx").write_bytes(TOKEN_GRAPH)  # upstream uses the NumPy preprocessor
    (tmp_path / "config.json").write_text(json.dumps({"model_type": "nemo-conformer-tdt", "features_size": 80}))
    (tmp_path / "vocab.txt").write_text("<blk> 0\n▁東京 1\n", encoding="utf-8")
    assert parakeet.transcribe_with_parakeet_onnx(AUDIO, model_path=str(tmp_path)) == "東京"


def test_planned_cpu_execution_decodes_same_local_pair(tmp_path, monkeypatch):
    from tldw_Server_API.app.core.Ingestion_Media_Processing.Audio import stt_provider_adapter as spa

    (tmp_path / "model.onnx").write_bytes(TOKEN_GRAPH)
    (tmp_path / "vocab.json").write_text(json.dumps(VOCAB))
    monkeypatch.setattr(spa, "get_stt_config", lambda: {"parakeet_onnx_model_id": str(tmp_path)})
    monkeypatch.setattr(parakeet, "_resolve_snapshot_download", lambda: pytest.fail("planned download"))
    plan = spa.ParakeetAdapter().plan_batch_execution(
        model="parakeet-onnx", language="en", task="transcribe", word_timestamps=False,
        prompt=None, hotwords=None, diarization=False, mode="neutral-v1",
    )
    outcome = parakeet.transcribe_with_parakeet_onnx(AUDIO, model_path=str(tmp_path), execution_plan=plan)
    assert outcome.artifact["text"] == "café 東京"
    assert outcome.actual_execution.device == "cpu"


def test_conflicting_vocabulary_files_are_not_interchangeable(tmp_path):
    (tmp_path / "model.onnx").write_bytes(TOKEN_GRAPH)
    (tmp_path / "tokenizer.json").write_text(json.dumps(VOCAB))
    (tmp_path / "vocab.json").write_text(json.dumps({"▁東京": 0, "<blank>": 1, "▁café": 2}))
    with pytest.raises(STTExecutionUnsupportedError, match="(?i)tokenizer|vocab"):
        parakeet.validate_local_onnx_artifact(tmp_path)


def test_failed_token_decode_can_be_repaired_without_restarting(tmp_path):
    (tmp_path / "model.onnx").write_bytes(TOKEN_GRAPH)
    path = tmp_path / "vocab.json"
    path.write_text(json.dumps({"<pad>": 0, "<blank>": 1}))
    assert parakeet.transcribe_with_parakeet_onnx(AUDIO, model_path=str(tmp_path)).startswith("[Error:")
    path.write_text(json.dumps(VOCAB))
    assert parakeet.transcribe_with_parakeet_onnx(AUDIO, model_path=str(tmp_path)) == "café 東京"


@pytest.mark.parametrize("vocab", ['["a", "a", "b"]', '{"a": 1, "a": 0, "b": 2}'])
def test_duplicate_tokens_are_not_silently_overwritten(tmp_path, vocab):
    (tmp_path / "model.onnx").write_bytes(TOKEN_GRAPH)
    (tmp_path / "vocab.json").write_text(vocab)
    with pytest.raises(STTExecutionUnsupportedError, match="(?i)duplicate"):
        parakeet.validate_local_onnx_artifact(tmp_path)


def test_logits_must_cover_the_declared_vocabulary(tmp_path):
    (tmp_path / "model.onnx").write_bytes(_graph_fixture("logits.onnx"))
    vocab = tmp_path / "vocab.json"
    vocab.write_text(json.dumps({"<blank>": 0, "x": 1}))
    assert parakeet.transcribe_with_parakeet_onnx(AUDIO, model_path=str(tmp_path)).startswith("[Error:")
    assert not parakeet._onnx_model_cache
    vocab.write_text(json.dumps(VOCAB))
    assert parakeet.transcribe_with_parakeet_onnx(AUDIO, model_path=str(tmp_path)) == "café 東京"


def test_output_length_cannot_be_mistaken_for_token_ids(tmp_path):
    (tmp_path / "model.onnx").write_bytes(_graph_fixture("length-first.onnx"))
    (tmp_path / "vocab.json").write_text(json.dumps(VOCAB))
    assert parakeet.transcribe_with_parakeet_onnx(AUDIO, model_path=str(tmp_path)).startswith("[Error:")
    assert not parakeet._onnx_model_cache


def test_tdt_vocabulary_without_a_blank_is_not_an_executable_artifact(tmp_path):
    for filename in ("encoder-model.onnx", "decoder_joint-model.onnx", "nemo80.onnx"):
        (tmp_path / filename).write_bytes(TOKEN_GRAPH)
    (tmp_path / "config.json").write_text('{"model_type":"nemo-conformer-tdt","features_size":80}')
    (tmp_path / "vocab.txt").write_text("▁東京 0\n", encoding="utf-8")
    with pytest.raises(STTExecutionUnsupportedError, match="(?i)blank|<blk>"):
        parakeet.validate_local_onnx_artifact(tmp_path)


def test_unreadable_cached_graph_is_repaired_once_from_a_fresh_snapshot(tmp_path, monkeypatch):
    cached = tmp_path / ".cache" / "parakeet_onnx" / "org_custom_default"
    cached.mkdir(parents=True)
    (cached / "model.onnx").write_bytes(b"incomplete model")
    (cached / "vocab.json").write_text(json.dumps(VOCAB))
    replacement = tmp_path / "snapshot"
    replacement.mkdir()
    (replacement / "model.onnx").write_bytes(TOKEN_GRAPH)
    (replacement / "vocab.json").write_text(json.dumps({"▁Łódź": 0, "<blank>": 1, "▁서울": 2}))
    downloads = []

    def fetch(**kwargs):
        if kwargs.get("local_files_only"):
            if downloads:
                return str(replacement)
            raise FileNotFoundError
        downloads.append(kwargs)
        return str(replacement)

    monkeypatch.setattr(parakeet, "_resolve_snapshot_download", lambda: fetch)
    assert parakeet.transcribe_with_parakeet_onnx(AUDIO, model_path="org/custom") == "Łódź 서울"
    parakeet.unload_onnx_models()
    assert parakeet.transcribe_with_parakeet_onnx(AUDIO, model_path="org/custom") == "Łódź 서울"
    assert len(downloads) == 1 and downloads[0]["force_download"]


def test_complete_legacy_cache_works_without_hub_or_download(tmp_path, monkeypatch):
    cached = tmp_path / ".cache" / "parakeet_onnx" / "org_custom_default"
    cached.mkdir(parents=True)
    (cached / "speech.onnx").write_bytes(TOKEN_GRAPH)
    (cached / "vocab.txt").write_text("▁café 0\n<blank> 1\n▁東京 2\n", encoding="utf-8")
    monkeypatch.setattr(parakeet, "_resolve_snapshot_download", lambda: None)
    assert parakeet.transcribe_with_parakeet_onnx(AUDIO, model_path="org/custom") == "café 東京"


def test_corrupted_hub_snapshot_sidecar_forces_redownload_and_recovers(tmp_path, monkeypatch):
    cached = tmp_path / "snapshot"
    cached.mkdir()
    (cached / "model.onnx").write_bytes(TOKEN_GRAPH)
    (cached / "vocab.json").write_text("{corrupted", encoding="utf-8")
    calls = []

    def fetch(**kwargs):
        calls.append(kwargs)
        if kwargs["local_files_only"]:
            return str(cached)
        if kwargs["force_download"]:
            (cached / "vocab.json").write_text(json.dumps(VOCAB), encoding="utf-8")
        return str(cached)

    monkeypatch.setattr(parakeet, "_resolve_snapshot_download", lambda: fetch)
    assert parakeet.transcribe_with_parakeet_onnx(AUDIO, model_path="org/custom") == "café 東京"
    assert [(call["local_files_only"], call["force_download"]) for call in calls] == [
        (True, False),
        (False, True),
    ]
