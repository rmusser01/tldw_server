# Audio_Transcription_Parakeet_ONNX.py
#########################################
# ONNX Parakeet Model Transcription with Proper Decoding
# This module provides transcription using ONNX-optimized Parakeet models
# with full preprocessing, inference, and decoding support.
#
####################
# Function List
#
# 1. load_parakeet_onnx_model() - Load and cache ONNX model with tokenizer
# 2. preprocess_audio_for_onnx() - Prepare audio for ONNX inference
# 3. decode_onnx_output() - Decode model outputs to text
# 4. transcribe_with_parakeet_onnx() - Main transcription function
# 5. transcribe_chunked_onnx() - Chunked transcription for long audio
#
####################

import dataclasses
import json
import os
import threading
from pathlib import Path
from typing import Any, Callable, Optional, Union

import numpy as np
import soundfile as sf
from loguru import logger

from tldw_Server_API.app.core.config import get_stt_config
from tldw_Server_API.app.core.exceptions import (
    STTExecutionPlanError,
    STTExecutionUnsupportedError,
    STTTranscriptionError,
)
from tldw_Server_API.app.core.Ingestion_Media_Processing.Audio.stt_execution_contract import (
    SttBatchExecutionPlan,
    SttExecutionRoute,
    SttLoadedRuntime,
    SttTranscriptionOutcome,
    actual_execution_from_route,
    raise_for_planned_stt_sentinel,
    require_local_execution_route,
    validate_stt_loaded_runtime,
)
from tldw_Server_API.app.core.Ingestion_Media_Processing.path_utils import (
    is_explicit_local_model_path as _is_explicit_local_model_path,
)

try:
    import onnxruntime as ort
except ImportError:
    ort = None
    logger.warning("ONNX Runtime not installed. Install with: pip install onnxruntime")

try:
    from huggingface_hub import snapshot_download
except ImportError:
    snapshot_download = None
    logger.warning("huggingface_hub not installed. Install with: pip install huggingface_hub")

# Global cache for model and tokenizer. Loads run under the lock so concurrent
# misses on one key load once; cached hits skip the lock.
# ponytail: one module lock serialises loads of different models too; per-key locks if that matters.
_onnx_model_cache: dict[tuple[str, str | None, str], Any] = {}
_onnx_model_cache_lock = threading.Lock()
_PARAKEET_ONNX_ALLOW_PATTERNS = [
    "*.onnx",
    "**/*.onnx",
    "*.onnx.data",
    "**/*.onnx.data",
    "vocab.txt",
    "vocab.json",
    "tokenizer.json",
    "config.json",
]
_PARAKEET_ONNX_REQUIRED_SIDECARS = ("vocab.txt", "config.json")
_PARAKEET_ONNX_SILENCE_ABS_THRESHOLD = 1e-6
# Longer than the closures inside words, so a chunk ends between words.
_CHUNK_PAUSE_SECONDS = 0.3
_CHUNK_GAP_SECONDS = 0.03

logger = logger


_imported_snapshot_download = snapshot_download


def _resolve_snapshot_download() -> Any:
    """Read the active Hub downloader without retaining temporary overrides."""
    if snapshot_download is not _imported_snapshot_download:
        return snapshot_download
    try:
        from huggingface_hub import snapshot_download as current_download
    except ImportError:
        return snapshot_download
    return current_download


class _ArtifactError(ValueError):
    """An incomplete or incompatible export that the operator can replace."""


def _unique_json_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    values = dict(pairs)
    if len(values) != len(pairs):
        raise _ArtifactError("Parakeet vocabulary contains duplicate keys")
    return values


class ParakeetONNXTokenizer:
    """Decode only token IDs declared by the installed Parakeet export."""

    def __init__(self, vocab_path: Union[Path, dict[str, int]], *, tdt: bool = False):
        self._exported = None
        if isinstance(vocab_path, dict):
            vocab = vocab_path
        elif vocab_path.suffix == ".txt":
            vocab = {}
            for index, line in enumerate(vocab_path.read_text(encoding="utf-8").splitlines()):
                if not line:
                    continue
                parts = line.rsplit(" ", 1)
                if tdt and len(parts) != 2:
                    raise _ArtifactError("Parakeet TDT vocabulary requires explicit token IDs")
                try:
                    token, token_id = (parts[0], int(parts[1])) if len(parts) == 2 else (line, index)
                except ValueError as exc:
                    raise _ArtifactError("Parakeet vocabulary contains an invalid token ID") from exc
                if token in vocab:
                    raise _ArtifactError("Parakeet vocabulary contains a duplicate token")
                vocab[token] = token_id
        else:
            try:
                content = vocab_path.read_text(encoding="utf-8")
                vocab = json.loads(content, object_pairs_hook=_unique_json_keys)
            except _ArtifactError:
                raise
            except (OSError, ValueError) as exc:
                raise _ArtifactError("Parakeet vocabulary is missing or invalid JSON") from exc
            if isinstance(vocab, dict) and isinstance(vocab.get("model"), dict):
                try:
                    from tokenizers import Tokenizer
                    self._exported = Tokenizer.from_str(content)
                except ImportError as exc:
                    raise _ArtifactError("An exported tokenizer.json requires the tokenizers package") from exc
                except Exception as exc:
                    raise _ArtifactError("Parakeet tokenizer.json contains an invalid tokenizer") from exc
                vocab = self._exported.get_vocab()
            elif isinstance(vocab, list) and all(isinstance(token, str) for token in vocab):
                if len(vocab) != len(set(vocab)):
                    raise _ArtifactError("Parakeet vocabulary contains duplicate tokens")
                vocab = {token: index for index, token in enumerate(vocab)}

        if not isinstance(vocab, dict) or not vocab or any(
            not isinstance(token, str) or type(token_id) is not int or token_id < 0
            for token, token_id in vocab.items()
        ):
            raise _ArtifactError("Parakeet vocabulary must map tokens to nonnegative integer IDs")
        self.vocab = vocab
        self.inv_vocab = {token_id: token for token, token_id in vocab.items()}
        if len(self.inv_vocab) != len(vocab):
            raise _ArtifactError("Parakeet vocabulary contains duplicate token IDs")
        if tdt and ("<blk>" not in vocab or max(self.inv_vocab) != len(vocab) - 1):
            raise _ArtifactError("Parakeet TDT vocabulary requires consecutive IDs and a <blk> token")

    def decode(self, token_ids: list[int]) -> str:
        """Decode a sequence using its exported tokenizer or SentencePiece vocabulary."""
        if any(token_id not in self.inv_vocab for token_id in token_ids):
            raise _ArtifactError("Parakeet graph emitted a token ID missing from its vocabulary")
        ids = [
            token_id for token_id in token_ids
            if self.inv_vocab[token_id] not in {"<pad>", "<s>", "</s>", "<blank>", "<blk>", "<unk>"}
            and not self.inv_vocab[token_id].startswith("<|")
        ]
        if self._exported is not None:
            return self._exported.decode(ids).strip()
        text = "".join(self.inv_vocab[token_id] for token_id in ids).replace("▁", " ")
        return " ".join(text.split())


class ParakeetOnnxAsrRuntime:
    """Thin adapter around upstream onnx-asr for Parakeet TDT exports."""

    def __init__(self, upstream_model: Any) -> None:
        self.upstream_model = upstream_model

    def transcribe(self, audio_data: np.ndarray, sample_rate: int = 16000) -> str:
        """Transcribe with upstream onnx-asr instead of local TDT decoding."""
        waveform = np.asarray(audio_data, dtype=np.float32)
        if waveform.size == 0:
            return "[No speech detected]"
        if float(np.max(np.abs(waveform))) <= _PARAKEET_ONNX_SILENCE_ABS_THRESHOLD:
            return "[No speech detected]"
        text = self.upstream_model.recognize(
            waveform,
            sample_rate=int(sample_rate),
            channel="mean",
        )
        if isinstance(text, list):
            text = " ".join(str(part).strip() for part in text if str(part).strip())
        result = str(text).strip()
        return result if result else "[No speech detected]"


_MEL_WINDOW = 400
_MEL_HOP = 160


def _optional_librosa() -> Any:
    """Return the optional centered mel extractor when installed."""
    try:
        import librosa
    except ImportError:
        return None
    return librosa


def _mel_frame_count(sample_count: int, *, centered: bool) -> int:
    """Count frames for librosa's centered FFT or the fallback's full windows."""
    if sample_count == 0:
        return 0
    start = 0 if centered else _MEL_WINDOW
    return 1 + max(0, (sample_count - start) // _MEL_HOP)


def get_mel_features(audio: np.ndarray, sample_rate: int = 16000) -> np.ndarray:
    """
    Extract mel-spectrogram features from audio.

    Args:
        audio: Audio samples
        sample_rate: Sample rate

    Returns:
        Mel-spectrogram features
    """
    librosa = _optional_librosa()

    # Ensure audio is float32
    if audio.dtype != np.float32:
        audio = audio.astype(np.float32)

    # Normalize audio
    if np.abs(audio).max() > 1.0:
        audio = audio / np.abs(audio).max()

    if librosa is not None:
        # Extract mel-spectrogram via librosa
        mel_spec = librosa.feature.melspectrogram(
            y=audio,
            sr=sample_rate,
            n_fft=512,
            hop_length=_MEL_HOP,
            win_length=_MEL_WINDOW,
            center=True,
            n_mels=80,
            fmin=0,
            fmax=8000
        )
        log_mel = np.log(mel_spec + 1e-10).T  # (time, features)
    else:
        # Minimal fallback: frame and compute simple energy-based features
        logger.debug("librosa not installed; using lightweight fallback feature extractor")
        frame = _MEL_WINDOW
        hop = _MEL_HOP
        if audio.ndim != 1:
            audio = audio.reshape(-1)
        # Pad to full frames
        total = len(audio)
        if total < frame:
            pad = frame - total
            audio = np.pad(audio, (0, pad), mode='constant')
            total = len(audio)
        num_frames = _mel_frame_count(total, centered=False)
        feats = np.zeros((num_frames, 80), dtype=np.float32)
        for i in range(num_frames):
            start = i * hop
            end = start + frame
            window = audio[start:end]
            if window.size < frame:
                window = np.pad(window, (0, frame - window.size), mode='constant')
            # Simple features: RMS energy + downsampled autocorrelation like proxy
            rms = np.sqrt(np.mean(window ** 2) + 1e-10)
            # Fill first channel with rms and others as scaled variants
            feats[i, 0] = rms
            if rms > 0:
                for k in range(1, 80):
                    feats[i, k] = feats[i, 0] * (1.0 - (k / 80.0))
        log_mel = feats

    # Normalize
    mean = np.mean(log_mel, axis=0, keepdims=True)
    std = np.std(log_mel, axis=0, keepdims=True)
    log_mel = (log_mel - mean) / (std + 1e-10)

    return log_mel.astype(np.float32)


# Backwards-compatible private name used in tests for patching
def _preprocess_audio(audio: np.ndarray, sample_rate: int = 16000) -> np.ndarray:
    """Compatibility wrapper used in tests; delegates to get_mel_features."""
    features = get_mel_features(audio, sample_rate)
    # Add batch dimension like tests often expect
    if features.ndim == 2:
        features = np.expand_dims(features, axis=0)
    return features


def _onnx_input_name(input_meta: Any) -> str:
    """Return a stable string input name from ONNX metadata or test doubles."""
    name = getattr(input_meta, "name", "")
    if isinstance(name, str):
        return name
    mock_name = getattr(input_meta, "_mock_name", "")
    return str(mock_name or name or "")


def _onnx_input_rank(input_meta: Any) -> int | None:
    """Return the declared ONNX input rank when metadata exposes one."""
    shape = getattr(input_meta, "shape", None)
    if isinstance(shape, (list, tuple)):
        return len(shape)
    return None


def _is_length_input_name(name: str) -> bool:
    lname = str(name or "").lower()
    if not lname:
        return False
    return (
        "length" in lname
        or "lens" in lname
        or lname.endswith("_len")
        or lname.endswith("_lens")
        or lname in {"len", "lens", "lengths"}
    )


def _is_raw_waveform_input(input_meta: Any) -> bool:
    name = _onnx_input_name(input_meta)
    lname = name.lower()
    rank = _onnx_input_rank(input_meta)
    if _is_length_input_name(name):
        return False
    if (
        lname in {"targets", "target"}
        or lname.startswith("input_state")
        or lname.startswith("output_state")
        or "encoder_output" in lname
    ):
        return False
    if "feature" in lname or "mel" in lname or "encoder" in lname or "processed_signal" in lname:
        return False
    if "waveform" in lname or "audio_signal" in lname or "raw_audio" in lname or lname in {"audio", "samples"}:
        return rank is None or rank <= 2
    return rank == 2


def _is_feature_input(input_meta: Any) -> bool:
    name = _onnx_input_name(input_meta)
    lname = name.lower()
    rank = _onnx_input_rank(input_meta)
    if _is_length_input_name(name):
        return False
    if lname in {"targets", "target"} or lname.startswith("input_state") or lname.startswith("output_state"):
        return False
    return (
        "feature" in lname
        or "mel" in lname
        or "encoder" in lname
        or "processed_signal" in lname
        or "speech" in lname
        or rank is not None and rank >= 3
    )


def _prepare_waveform_input(audio_data: np.ndarray) -> np.ndarray:
    waveform = np.asarray(audio_data, dtype=np.float32)
    if waveform.ndim > 1:
        waveform = waveform.reshape(-1)
    return np.expand_dims(waveform, axis=0)


@dataclasses.dataclass(frozen=True)
class _OnnxInputLayout:
    """Graph inputs and the units expected for its signal."""

    signal: str | None
    waveform: bool
    lengths: tuple[str, ...]
    batches: tuple[str, ...]


def _onnx_input_layout(session: Any) -> _OnnxInputLayout:
    """Resolve the signal and auxiliary inputs once per transcription."""
    metadata = list(session.get_inputs() or [])
    signal = next((item for item in metadata if _is_raw_waveform_input(item)), None)
    waveform = signal is not None
    if signal is None:
        signal = next((item for item in metadata if _is_feature_input(item)), None)
        if signal is None:
            signal = next(
                (item for item in metadata if not _is_length_input_name(_onnx_input_name(item))),
                None,
            )
            waveform = _onnx_input_rank(signal) == 2

    name = _onnx_input_name(signal) if signal is not None else None
    auxiliary = [_onnx_input_name(item) for item in metadata if item is not signal]
    lengths = tuple(key for key in auxiliary if _is_length_input_name(key) or "seq_len" in key.lower())
    batches = tuple(key for key in auxiliary if key not in lengths and "batch" in key.lower())
    return _OnnxInputLayout(name, waveform, lengths, batches)


def _prepare_onnx_inputs(
    layout: _OnnxInputLayout,
    audio: np.ndarray,
    sample_rate: int,
    valid_samples: int,
) -> dict[str, np.ndarray] | None:
    """Prepare only the graph's signal, with lengths measured before chunk padding."""
    if audio.size == 0:
        raise ValueError("Cannot prepare an empty Parakeet ONNX input")
    if layout.waveform:
        tensor = _prepare_waveform_input(audio)
        length = valid_samples
    else:
        # Padding must not reach the extractor: silence would skew its normalisation.
        features = get_mel_features(audio[:valid_samples], sample_rate)
        if features.size == 0:
            return None
        length = features.shape[0]
        padding = _mel_frame_count(len(audio), centered=_optional_librosa() is not None) - length
        if padding > 0:
            # Each band's lowest level reads as quiet to graphs without a length input.
            features = np.pad(features, ((0, padding), (0, 0)), mode="minimum")
        tensor = np.expand_dims(features, axis=0)

    inputs = {layout.signal: tensor} if layout.signal is not None else {}
    for key in layout.lengths:
        inputs[key] = np.array([length], dtype=np.int64)
    for key in layout.batches:
        inputs[key] = np.array([tensor.shape[0]], dtype=np.int64)
    return inputs


def _existing_path(path: Path) -> Path | None:
    """Return a path only when it exists."""
    return path if path.is_file() else None


def _select_graph_path(model_dir: Path, candidates: list[str]) -> Path | None:
    """Pick the first available ONNX graph from an ordered candidate list."""
    for candidate in candidates:
        path = _existing_path(model_dir / candidate)
        if path is not None:
            return path
    return None


def _resolve_parakeet_tdt_bundle_paths(
    model_dir: Path,
    quantization: str | None,
) -> dict[str, Path] | None:
    """Resolve the multi-graph Parakeet TDT ONNX export layout when present."""
    preprocessor_path = _select_graph_path(model_dir, ["nemo128.onnx", "nemo80.onnx"])
    suffix = ".int8" if quantization == "int8" else ""
    encoder_path = _existing_path(model_dir / f"encoder-model{suffix}.onnx")
    decoder_joint_path = _existing_path(model_dir / f"decoder_joint-model{suffix}.onnx")
    vocab_path = _existing_path(model_dir / "vocab.txt")
    config_path = _existing_path(model_dir / "config.json")

    if preprocessor_path and encoder_path and decoder_joint_path and vocab_path and config_path:
        return {
            "preprocessor": preprocessor_path,
            "encoder": encoder_path,
            "decoder_joint": decoder_joint_path,
            "vocab": vocab_path,
            "config": config_path,
        }
    return None


def _resolve_parakeet_tdt_quantization(model_dir: Path) -> str | None:
    """Return the preferred onnx-asr quantization suffix for available graph files."""
    if (
        (model_dir / "encoder-model.int8.onnx").exists()
        and (model_dir / "decoder_joint-model.int8.onnx").exists()
    ):
        return "int8"
    return None


def _resolve_onnx_asr_load_model() -> Callable[..., Any] | None:
    """Resolve upstream onnx-asr load_model when installed."""
    try:
        import importlib

        onnx_asr = importlib.import_module("onnx_asr")
    except (ImportError, ModuleNotFoundError, RuntimeError):
        return None
    load_model = getattr(onnx_asr, "load_model", None)
    return load_model if callable(load_model) else None


def _has_parakeet_tdt_graphs(model_dir: Path) -> bool:
    """Return True when a directory has the Parakeet TDT multi-graph ONNX files."""
    return bool(
        _select_graph_path(model_dir, ["nemo128.onnx", "nemo80.onnx"])
        and _select_graph_path(model_dir, ["encoder-model.int8.onnx", "encoder-model.onnx"])
        and _select_graph_path(model_dir, ["decoder_joint-model.int8.onnx", "decoder_joint-model.onnx"])
    )


def _single_graph_artifact(model_dir: Path) -> tuple[Path, ParakeetONNXTokenizer]:
    """Resolve one standalone graph and its own exported vocabulary."""
    graphs = sorted(path for path in model_dir.glob("*.onnx") if path.is_file())
    if _config_declares_parakeet_tdt(model_dir) or any(
        path.name.startswith(("encoder-model.", "decoder_joint-model.", "nemo80.", "nemo128."))
        for path in graphs
    ):
        raise _ArtifactError("Parakeet TDT graph bundle is incomplete")
    if len(graphs) != 1:
        raise _ArtifactError("Parakeet requires exactly one standalone ONNX graph or a complete TDT bundle")
    vocabularies = [
        ParakeetONNXTokenizer(model_dir / name)
        for name in ("tokenizer.json", "vocab.json", "vocab.txt") if (model_dir / name).is_file()
    ]
    if not vocabularies:
        raise _ArtifactError("Parakeet graph requires a complete exported tokenizer or vocabulary")
    tokenizer = vocabularies[0]
    for alternate in vocabularies[1:]:
        if any(tokenizer.vocab.get(token) != token_id for token, token_id in alternate.vocab.items()):
            raise _ArtifactError("Parakeet tokenizer and vocabulary files disagree on token IDs")
    return graphs[0], tokenizer


def _remote_parakeet_cache_needs_refresh(model_dir: Path) -> bool:
    """Both single-graph and TDT caches must contain their matching sidecars."""
    try:
        _validate_artifact_files(model_dir)
    except (OSError, ValueError):
        return True
    return False


def _validate_single_graph(session: Any, tokenizer: ParakeetONNXTokenizer) -> None:
    """Check the input and primary output that the standalone execution path consumes."""
    signals = [
        item for item in session.get_inputs()
        if not _is_length_input_name(item.name) and "batch" not in item.name.lower()
    ]
    if (
        len(signals) != 1 or signals[0].type != "tensor(float)"
        or not (_is_raw_waveform_input(signals[0]) or _is_feature_input(signals[0]))
    ):
        raise _ArtifactError("Unsupported Parakeet graph inputs: expected a waveform or feature tensor")
    outputs = session.get_outputs()
    if not outputs or _is_length_input_name(outputs[0].name):
        raise _ArtifactError("Parakeet requires a primary token or logits output")
    output = outputs[0]
    shape = output.shape or []
    if output.type in {"tensor(int32)", "tensor(int64)"} and len(shape) in (1, 2):
        return
    if output.type in {"tensor(float)", "tensor(float16)", "tensor(double)"} and len(shape) == 3:
        width = shape[-1]
        if isinstance(width, int) and (
            len(tokenizer.inv_vocab) != width or max(tokenizer.inv_vocab) != width - 1
        ):
            raise _ArtifactError("Parakeet graph logits do not match the exported vocabulary")
        return
    raise _ArtifactError("Unsupported Parakeet graph output: expected token IDs or batched vocabulary logits")


def _open_single_graph(model_dir: Path, runtime: Any, options: Any, providers: list[str]) -> tuple[Any, ParakeetONNXTokenizer]:
    graph, tokenizer = _single_graph_artifact(model_dir)
    session = runtime.InferenceSession(str(graph), sess_options=options, providers=providers)
    _validate_single_graph(session, tokenizer)
    return session, tokenizer


def _config_declares_parakeet_tdt(model_dir: Path) -> bool:
    """Return whether config.json identifies an onnx-asr Parakeet TDT bundle."""
    try:
        with (model_dir / "config.json").open("rt", encoding="utf-8") as config_file:
            config = json.load(config_file)
    except (OSError, TypeError, ValueError):
        return False
    return isinstance(config, dict) and config.get("model_type") == "nemo-conformer-tdt"


def _load_parakeet_features_size(config_path: Path, model_dir: Path) -> int | None:
    """Read the positive integer feature count required by onnx-asr."""
    try:
        with config_path.open("rt", encoding="utf-8") as config_file:
            config = json.load(config_file)
    except (OSError, TypeError, ValueError):
        config = None

    if config is None:
        logger.error("Invalid Parakeet ONNX config in {}: unreadable or malformed JSON", model_dir)
        return None

    if not isinstance(config, dict):
        logger.error("Invalid Parakeet ONNX config in {}: expected a JSON object", model_dir)
        return None

    if config.get("model_type", "nemo-conformer-tdt") != "nemo-conformer-tdt":
        logger.error("Parakeet ONNX config does not declare a TDT model")
        return None

    features_size = config.get("features_size")
    if isinstance(features_size, bool) or not isinstance(features_size, int) or features_size <= 0:
        logger.error(
            "Invalid Parakeet ONNX config in {}: features_size must be a positive integer",
            model_dir,
        )
        return None
    return features_size


def _encoder_features_match_config(
    runtime: Any,
    encoder_path: Path,
    session_options: Any,
    configured_features: int,
    model_dir: Path,
) -> bool:
    """Validate a static encoder feature axis with a CPU-only metadata session."""
    try:
        encoder_session = runtime.InferenceSession(
            str(encoder_path),
            sess_options=session_options,
            providers=["CPUExecutionProvider"],
        )
        audio_input = next(
            (input_meta for input_meta in encoder_session.get_inputs() if _onnx_input_name(input_meta) == "audio_signal"),
            None,
        )
    except Exception as exc:
        logger.exception("Failed to inspect Parakeet ONNX encoder in {}: {}", model_dir, exc)
        return False

    if audio_input is None:
        logger.error("Invalid Parakeet ONNX encoder in {}: audio_signal input is missing", model_dir)
        return False

    shape = getattr(audio_input, "shape", None)
    declared_features = shape[1] if isinstance(shape, (list, tuple)) and len(shape) > 1 else None
    if (
        isinstance(declared_features, int)
        and not isinstance(declared_features, bool)
        and declared_features > 0
        and declared_features != configured_features
    ):
        logger.error(
            "Parakeet ONNX feature mismatch in {}: config features_size={} but encoder expects {}",
            model_dir,
            configured_features,
            declared_features,
        )
        return False
    return True


def _quietest_sample(audio: np.ndarray, start: int, end: int, sample_rate: int) -> int:
    """
    Return a quiet point to split audio[start:end] at.

    Finds the quietest 300 ms (the last one on a tie), then the quiet 30 ms
    nearest its centre: a gap shorter than the window can sit beside a word
    that covers the centre.
    """
    window = min(max(1, int(_CHUNK_PAUSE_SECONDS * sample_rate)), end - start)
    power = np.square(np.asarray(audio[start:end], dtype=np.float64))
    total = np.concatenate(([0.0], np.cumsum(power)))
    energy = total[window:] - total[:-window]
    first = len(energy) - 1 - int(np.argmin(energy[::-1]))

    run = min(max(1, int(_CHUNK_GAP_SECONDS * sample_rate)), window)
    inside = total[first : first + window + 1]
    energy = inside[run:] - inside[:-run]
    # Background noise varies, so runs up to twice the quietest count as equally quiet.
    quiet = energy <= 2 * energy.min() + 1e-9
    distance = np.abs(np.arange(len(energy)) - (window - run) // 2)
    nearest = int(np.argmin(np.where(quiet, distance, window)))
    return start + first + nearest + run // 2


def _chunk_spans(
    audio: np.ndarray,
    sample_rate: int,
    chunk_duration: float,
    overlap_duration: float,
    merge_algo: str,
) -> list[tuple[int, int]]:
    """
    Plan the sample ranges to transcribe separately.

    'middle' ends each chunk at the quietest point of its last overlap_duration
    seconds and starts the next one there. The recogniser returns plain text, so
    text heard twice in an overlap cannot be located and removed reliably. The
    last chunk keeps at least the searched length, so it is not a sliver without
    context. Other algorithms keep fixed, overlapping chunks.
    """
    total = len(audio)
    chunk = max(1, int(chunk_duration * sample_rate))
    overlap = max(0, int(overlap_duration * sample_rate))
    if merge_algo != "middle":
        stride = max(1, chunk - overlap)
        count = max(1, int(np.ceil((total - overlap) / stride)))
        return [(i * stride, min(i * stride + chunk, total)) for i in range(count)]

    # Searching at most a quarter chunk keeps all but the last at least half full.
    search = min(overlap, chunk // 4)
    spans: list[tuple[int, int]] = []
    start = 0
    while total - start > chunk:
        limit = min(start + chunk, total - search)
        end = _quietest_sample(audio, limit - search, limit, sample_rate) if search else limit
        spans.append((start, end))
        start = end
    spans.append((start, total))
    return spans


def _effective_onnx_device(session: object) -> str | None:
    devices = {
        "CUDAExecutionProvider": "cuda",
        "CoreMLExecutionProvider": "mps",
        "CPUExecutionProvider": "cpu",
    }
    pending = [session]
    visited: set[int] = set()
    effective: list[str] = []
    nested_attributes = (
        "upstream_model",
        "model",
        "asr",
        "_encoder",
        "_decoder_joint",
        "_decoder",
        "_model",
    )
    while pending:
        component = pending.pop()
        component_id = id(component)
        if component_id in visited:
            continue
        visited.add(component_id)
        get_providers = getattr(component, "get_providers", None)
        if callable(get_providers):
            for provider in map(str, get_providers()):
                if provider in devices:
                    effective.append(devices[provider])
                    break
        for attribute in nested_attributes:
            nested = getattr(component, attribute, None)
            if nested is not None:
                pending.append(nested)
    if not effective or len(set(effective)) != 1:
        return None
    return effective[0]


def _onnx_loaded_runtime(
    route: SttExecutionRoute,
    session: object,
    tokenizer: object,
) -> SttLoadedRuntime:
    device = _effective_onnx_device(session)
    if device is None:
        raise STTExecutionPlanError(
            "Parakeet ONNX did not expose an effective execution provider"
        )
    actual = actual_execution_from_route(
        route,
        device=device,
    )
    return SttLoadedRuntime(
        components=(session, tokenizer),
        actual_execution=actual,
    )


def _validate_artifact_files(model_dir: Path) -> None:
    bundle = _resolve_parakeet_tdt_bundle_paths(model_dir, _resolve_parakeet_tdt_quantization(model_dir))
    if bundle is None:
        _single_graph_artifact(model_dir)
        return
    if _load_parakeet_features_size(bundle["config"], model_dir) is None:
        raise _ArtifactError("Parakeet TDT requires a compatible config.json")
    ParakeetONNXTokenizer(bundle["vocab"], tdt=True)


def validate_local_onnx_artifact(model_path: str | Path) -> Path:
    """Require a complete local ONNX graph and tokenizer artifact."""
    path = Path(model_path)
    if not path.is_dir() or path.is_symlink():
        raise STTExecutionUnsupportedError(
            "Planned Parakeet ONNX requires a complete local artifact"
        )
    resolved = path.resolve()
    try:
        _validate_artifact_files(resolved)
    except _ArtifactError as exc:
        raise STTExecutionUnsupportedError(str(exc)) from None
    except (OSError, ValueError):
        raise STTExecutionUnsupportedError("Parakeet model metadata could not be read") from None
    return resolved


def load_parakeet_onnx_model(
    model_path: Optional[str] = None,
    device: str = "cpu",
    *,
    allow_download: bool = True,
    execution_route: SttExecutionRoute | None = None,
) -> tuple[Any, Any] | SttLoadedRuntime:
    """
    Load Parakeet ONNX model and tokenizer.

    Args:
        model_path: Path to ONNX model directory or HuggingFace repo
        device: Device to run on ('cpu' or 'cuda')

    Returns:
        An ONNX session and its exported tokenizer, or (None, None) for a runtime
        load failure. Incompatible standalone exports raise a descriptive ValueError.
    """
    global ort
    planned = execution_route is not None
    if ort is None or not hasattr(ort, 'InferenceSession'):
        # Attempt a late import to support tests that patch onnxruntime
        try:
            import onnxruntime as _ort
            ort = _ort
        except ImportError:
            try:
                import sys as _sys
                ort = _sys.modules.get('onnxruntime', None)
            except (AttributeError, RuntimeError, TypeError):
                ort = None
    if ort is None or not hasattr(ort, 'InferenceSession'):
        logger.error("ONNX Runtime not available")
        if planned:
            raise STTExecutionUnsupportedError(
                "Planned Parakeet ONNX execution requires ONNX Runtime"
            )
        return None, None

    if execution_route is not None:
        require_local_execution_route(
            execution_route,
            provider="parakeet",
            backend="onnxruntime",
        )
        if allow_download:
            raise STTExecutionPlanError(
                "Planned Parakeet ONNX execution must prohibit downloads"
            )
    if not allow_download:
        if model_path is None:
            raise STTExecutionUnsupportedError(
                "No-download Parakeet ONNX execution requires an explicit local model directory"
            )
        planned_dir = validate_local_onnx_artifact(model_path)
        model_path = str(planned_dir)
        stt_cfg: dict[str, Any] = {}
    else:
        try:
            stt_cfg = get_stt_config() or {}
        except (AttributeError, LookupError, OSError, RuntimeError, TypeError, ValueError):
            stt_cfg = {}

    # Default model
    if model_path is None:
        configured_model_id = str(stt_cfg.get("parakeet_onnx_model_id", "")).strip()
        model_path = configured_model_id or "istupakov/parakeet-tdt-0.6b-v3-onnx"

    raw_configured_revision = stt_cfg.get("parakeet_onnx_revision", "")
    configured_revision = (
        str(raw_configured_revision).strip()
        if raw_configured_revision is not None
        else None
    )
    revision = (
        None
        if planned
        else configured_revision or os.getenv("PARAKEET_ONNX_REVISION")
    )

    cache_key = (model_path, revision, device)
    cached = _onnx_model_cache.get(cache_key)
    if cached is None:
        with _onnx_model_cache_lock:
            cached = _onnx_model_cache.get(cache_key)
            if cached is None:
                return _load_parakeet_onnx_uncached(
                    model_path,
                    device,
                    cache_key=cache_key,
                    revision=revision,
                    allow_download=allow_download,
                    planned=planned,
                    execution_route=execution_route,
                )
    logger.debug(
        "Using cached planned local ONNX model"
        if planned
        else f"Using cached ONNX model: {model_path}"
    )
    cached_session, cached_tokenizer = cached
    if execution_route is None:
        return cached_session, cached_tokenizer
    return _onnx_loaded_runtime(
        execution_route,
        cached_session,
        cached_tokenizer,
    )


def _load_parakeet_onnx_uncached(
    model_path: str,
    device: str,
    *,
    cache_key: tuple[str, str | None, str],
    revision: Optional[str],
    allow_download: bool,
    planned: bool,
    execution_route: SttExecutionRoute | None,
) -> tuple[Any, Any] | SttLoadedRuntime:
    """Load and cache the ONNX bundle; caller holds _onnx_model_cache_lock."""
    try:
        # Check if it's a local path or HuggingFace repo
        model_dir = Path(model_path).expanduser()

        is_existing_local_dir = model_dir.exists() and model_dir.is_dir()
        is_explicit_local_path = _is_explicit_local_model_path(model_path)
        is_local_model = is_existing_local_dir or is_explicit_local_path
        if is_explicit_local_path and not is_existing_local_dir:
            logger.error("Local Parakeet ONNX model directory does not exist: {}", model_dir)
            return None, None

        download_fn = _resolve_snapshot_download() if allow_download and not is_local_model else None

        def snapshot(*, offline: bool = False, repair: bool = False) -> Path:
            return Path(download_fn(
                repo_id=model_path, revision=revision, allow_patterns=_PARAKEET_ONNX_ALLOW_PATTERNS,
                local_files_only=offline, force_download=repair,
            ))

        repair_attempted = False
        if not is_local_model:
            # Older releases installed into a flattened cache name. Read unambiguous
            # entries offline; new downloads use the Hub's immutable commit directory.
            legacy_dir = Path.home() / ".cache" / "parakeet_onnx" / (
                f"{model_path.replace('/', '_')}_{revision or 'default'}"
            )
            legacy_key_safe = "_" not in model_path and (
                revision is None or (revision != "default" and all(c.isalnum() or c in ".-" for c in revision))
            )
            cached_dir: Path | None = None
            if download_fn is not None:
                try:
                    cached_dir = snapshot(offline=True)
                except FileNotFoundError:
                    cached_dir = None
            hub_cached = cached_dir is not None
            if cached_dir is None and legacy_key_safe and legacy_dir.is_dir():
                cached_dir = legacy_dir

            if cached_dir is None or _remote_parakeet_cache_needs_refresh(cached_dir):
                if download_fn is None:
                    raise _ArtifactError("Incomplete Parakeet cache; install the complete model locally")
                cached_dir = snapshot(repair=hub_cached)
                repair_attempted = True
                if _remote_parakeet_cache_needs_refresh(cached_dir):
                    logger.error("Remote Parakeet ONNX cache remains incomplete after refresh")
                    return None, None
            model_dir = cached_dir

        # Set up providers
        providers = [
            "CUDAExecutionProvider"
            if device == "cuda"
            else "CPUExecutionProvider"
        ] if planned else (
            ["CUDAExecutionProvider", "CPUExecutionProvider"]
            if device == "cuda"
            else ["CPUExecutionProvider"]
        )

        # Create ONNX sessions. Use a fresh import so patched attributes are respected.
        try:
            import importlib as _importlib
            _runtime = _importlib.import_module('onnxruntime')
        except (ImportError, ModuleNotFoundError, RuntimeError):
            _runtime = ort
        if planned:
            get_available_providers = getattr(
                _runtime,
                "get_available_providers",
                None,
            )
            available = (
                set(map(str, get_available_providers()))
                if callable(get_available_providers)
                else set()
            )
            if callable(get_available_providers) and providers[0] not in available:
                raise STTExecutionUnsupportedError(
                    "Planned Parakeet ONNX device provider is unavailable"
                )

        session_options = _runtime.SessionOptions()
        session_options.graph_optimization_level = _runtime.GraphOptimizationLevel.ORT_ENABLE_ALL

        for _attempt in range(2):
            quantization = _resolve_parakeet_tdt_quantization(model_dir)
            bundle_paths = _resolve_parakeet_tdt_bundle_paths(model_dir, quantization)
            if bundle_paths is None:
                break

            features_size = _load_parakeet_features_size(bundle_paths["config"], model_dir)
            encoder_matches = features_size is not None and _encoder_features_match_config(
                _runtime,
                bundle_paths["encoder"],
                session_options,
                features_size,
                model_dir,
            )
            if not encoder_matches:
                if not is_local_model and download_fn is not None and not repair_attempted:
                    logger.warning("Refreshing remote Parakeet ONNX cache after validation failure")
                    model_dir = snapshot(repair=True)
                    repair_attempted = True
                    continue
                return None, None

            load_onnx_asr_model = _resolve_onnx_asr_load_model()
            if load_onnx_asr_model is None:
                if planned:
                    raise STTExecutionUnsupportedError(
                        "Planned Parakeet ONNX execution requires onnx-asr"
                    )
                logger.error(
                    "Parakeet ONNX TDT export found in {} but onnx-asr is not installed. "
                    "Install with: pip install 'onnx-asr[hub]'",
                    model_dir,
                )
                return None, None

            if planned:
                logger.info("Loading planned local Parakeet ONNX graph bundle")
            else:
                logger.info(
                    "Loading Parakeet TDT ONNX graph bundle through upstream onnx-asr from: {}",
                    model_dir,
                )
            try:
                upstream_model = load_onnx_asr_model(
                    "nemo-conformer-tdt",
                    path=model_dir,
                    quantization=quantization,
                    sess_options=session_options,
                    providers=providers,
                    preprocessor_config={"use_numpy_preprocessors": True},
                )
            except Exception:
                if not is_local_model and download_fn is not None and not repair_attempted:
                    logger.warning("Refreshing remote Parakeet ONNX cache after model load failure")
                    model_dir = snapshot(repair=True)
                    repair_attempted = True
                    continue
                raise
            tokenizer = ParakeetONNXTokenizer(bundle_paths["vocab"], tdt=True)
            session = ParakeetOnnxAsrRuntime(upstream_model)
            _onnx_model_cache[cache_key] = (session, tokenizer)
            logger.info("Successfully loaded Parakeet TDT ONNX graph bundle through onnx-asr")
            if execution_route is None:
                return session, tokenizer
            return _onnx_loaded_runtime(execution_route, session, tokenizer)
        if _config_declares_parakeet_tdt(model_dir):
            if planned:
                raise STTExecutionUnsupportedError(
                    "Planned Parakeet ONNX graph bundle is incomplete"
                )
            logger.error("Parakeet ONNX TDT graph bundle in {} remains incomplete", model_dir)
            return None, None
        if _has_parakeet_tdt_graphs(model_dir):
            missing_sidecars = [
                sidecar
                for sidecar in _PARAKEET_ONNX_REQUIRED_SIDECARS
                if not (model_dir / sidecar).exists()
            ]
            if planned:
                detail = (
                    "missing required sidecars"
                    if missing_sidecars
                    else "lacks a compatible encoder/decoder graph pair"
                )
                raise STTExecutionUnsupportedError(
                    f"Planned Parakeet ONNX graph bundle {detail}"
                )
            if missing_sidecars:
                logger.error(
                    "Parakeet ONNX TDT graph bundle in {} is missing required sidecar(s): {}",
                    model_dir,
                    ", ".join(missing_sidecars),
                )
            else:
                logger.error(
                    "Parakeet ONNX TDT graph bundle in {} lacks a compatible encoder/decoder graph pair",
                    model_dir,
                )
            return None, None

        try:
            session, tokenizer = _open_single_graph(model_dir, _runtime, session_options, providers)
        except Exception:
            if is_local_model or download_fn is None or repair_attempted:
                raise
            logger.warning("Refreshing remote Parakeet ONNX snapshot after standalone model load failure")
            session, tokenizer = _open_single_graph(snapshot(repair=True), _runtime, session_options, providers)

        # Cache the model
        _onnx_model_cache[cache_key] = (session, tokenizer)

        logger.info(f"Successfully loaded ONNX model with {len(session.get_inputs())} inputs")
        if execution_route is None:
            return session, tokenizer
        return _onnx_loaded_runtime(execution_route, session, tokenizer)

    except _ArtifactError as exc:
        if planned:
            raise STTExecutionUnsupportedError(str(exc)) from None
        raise
    except (STTExecutionPlanError, STTExecutionUnsupportedError):
        raise
    except Exception as e:
        if planned:
            raise STTExecutionUnsupportedError(
                "Planned local Parakeet ONNX artifact could not be loaded"
            ) from None
        logger.exception(f"Failed to load ONNX model: {e}")
        return None, None


def _invalid_token_output(session: Any, error: _ArtifactError) -> str:
    """Release an incompatible pair so a corrected local vocabulary can be retried."""
    with _onnx_model_cache_lock:
        for key, (cached, _) in list(_onnx_model_cache.items()):
            if cached is session:
                del _onnx_model_cache[key]
    return f"[Error: {error}]"


def transcribe_with_parakeet_onnx(
    audio_data: Union[np.ndarray, str, Path],
    sample_rate: int = 16000,
    model_path: Optional[str] = None,
    device: str = 'cpu',
    chunk_duration: Optional[float] = None,
    overlap_duration: float = 0.5,
    merge_algo: str = 'middle',
    chunk_callback: Optional[Callable[[int, int], None]] = None,
    *,
    execution_plan: SttBatchExecutionPlan | None = None,
    execution_route: SttExecutionRoute | None = None,
) -> str | SttTranscriptionOutcome:
    """
    Transcribe audio using Parakeet ONNX model.

    Args:
        audio_data: Audio data as numpy array or file path
        sample_rate: Sample rate of audio
        model_path: Path to ONNX model or HuggingFace repo
        device: Device to run on ('cpu' or 'cuda')
        chunk_duration: Duration for chunking in seconds (None = no chunking)
        overlap_duration: Seconds at the end of a chunk to search for a pause to
            split at ('middle'), or the overlap between chunks (other algorithms)
        merge_algo: Algorithm for merging chunks ('middle', 'overlap', 'simple')
        chunk_callback: Progress callback for chunks

    Returns:
        Transcribed text
    """
    loaded_runtime: SttLoadedRuntime | None = None

    def _finish(text: str) -> str | SttTranscriptionOutcome:
        if loaded_runtime is None:
            return text
        raise_for_planned_stt_sentinel(text)
        return SttTranscriptionOutcome(
            artifact={
                "text": text,
                "segments": [
                    {
                        "start_seconds": 0.0,
                        "end_seconds": 0.0,
                        "Text": text,
                    }
                ],
                "language": execution_plan.language if execution_plan else None,
            },
            actual_execution=loaded_runtime.actual_execution,
        )

    # Load model
    try:
        loaded = load_parakeet_onnx_model(
            model_path,
            device,
            allow_download=execution_plan is None,
            execution_route=(
                execution_route or execution_plan.descriptor.primary_route
                if execution_plan is not None
                else None
            ),
        )
        if execution_plan is not None:
            route = execution_route or execution_plan.descriptor.primary_route
            loaded_runtime = validate_stt_loaded_runtime(loaded, route)
            session, tokenizer = loaded_runtime.components
        else:
            session, tokenizer = loaded
    except _ArtifactError as exc:
        return _finish(f"[Error: {exc}]")
    except (STTExecutionPlanError, STTExecutionUnsupportedError):
        raise
    except Exception as e:
        if execution_plan is not None:
            raise STTTranscriptionError(
                "Parakeet ONNX model load failed during planned execution"
            ) from None
        logger.exception(f"Failed to load ONNX model: {e}")
        return _finish("[Error: Failed to load ONNX model]")
    if session is None or tokenizer is None:
        return _finish("[Error: Failed to load ONNX model]")

    # Load audio if it's a file path
    if isinstance(audio_data, (str, Path)):
        try:
            waveform: np.ndarray
            waveform, file_sr = sf.read(str(audio_data))
            # SoundFile returns frames × channels. Resample the mono time series.
            if waveform.ndim > 1:
                waveform = waveform.mean(axis=1)
            if file_sr != sample_rate:
                # Resample if needed
                import librosa
                waveform = librosa.resample(
                    waveform,
                    orig_sr=file_sr,
                    target_sr=sample_rate
                )
            audio_data = waveform
        except (ImportError, OSError, RuntimeError, TypeError, ValueError) as e:
            if execution_plan is not None:
                raise STTTranscriptionError(
                    "Parakeet ONNX audio decode failed during planned execution"
                ) from None
            logger.exception(f"Failed to load audio file: {e}")
            return _finish("[Error: Failed to load audio]")

    elif not isinstance(audio_data, np.ndarray):
        return _finish("[Error: Invalid audio data type]")
    elif audio_data.ndim > 1:
        audio_data = audio_data.mean(axis=1)

    # Check if we need chunking
    audio_duration = len(audio_data) / sample_rate

    bundle_transcribe = getattr(session, "transcribe", None)
    session_run = getattr(session, "run", None)
    if isinstance(session, ParakeetOnnxAsrRuntime) or (
        callable(bundle_transcribe) and not callable(session_run)
    ):
        try:
            if chunk_duration and audio_duration > chunk_duration:
                transcripts: list[str] = []
                spans = _chunk_spans(audio_data, sample_rate, chunk_duration, overlap_duration, merge_algo)
                for i, (start, end) in enumerate(spans):
                    text = bundle_transcribe(audio_data[start:end], sample_rate)
                    if text and not text.startswith("["):
                        transcripts.append(text)
                    if chunk_callback:
                        chunk_callback(i + 1, len(spans))
                result = (
                    merge_with_overlap_removal(transcripts)
                    if merge_algo == "overlap"
                    else " ".join(transcripts)
                )
                return _finish(
                    result.strip() if result.strip() else "[No speech detected]"
                )
            return _finish(bundle_transcribe(audio_data, sample_rate))
        except (STTExecutionPlanError, STTExecutionUnsupportedError, STTTranscriptionError):
            raise
        except Exception as e:
            if execution_plan is not None:
                raise STTTranscriptionError(
                    "Parakeet ONNX transcription failed during planned execution"
                ) from None
            logger.exception(f"Parakeet TDT ONNX graph bundle transcription error: {e}")
            return _finish("[Error: Parakeet ONNX transcription failed]")

    if chunk_duration and audio_duration > chunk_duration:
        # Use chunked transcription
        return _finish(transcribe_chunked_onnx(
            audio_data,
            sample_rate,
            session,
            tokenizer,
            chunk_duration,
            overlap_duration,
            merge_algo,
            chunk_callback
        ))

    # Single transcription
    try:
        layout = _onnx_input_layout(session)
        inputs = _prepare_onnx_inputs(layout, audio_data, sample_rate, len(audio_data))
        if inputs is None:
            return _finish("[Error: Feature extraction failed]")
        output_names = [out.name for out in session.get_outputs()]

        # Run inference
        outputs = session.run(output_names, inputs)

        # Decode outputs
        if outputs and len(outputs) > 0:
            # Get the main output (usually logits or token IDs)
            output = outputs[0]

            # Handle different output formats
            if output.ndim == 3:
                # (batch, time, vocab) - take argmax
                token_ids = np.argmax(output[0], axis=-1)
            elif output.ndim == 2:
                # (batch, time) - already token IDs
                token_ids = output[0]
            else:
                token_ids = output.flatten()

            # Decode to text
            text = tokenizer.decode(token_ids.tolist())
            return _finish(text if text else "[No speech detected]")

        return _finish("[Error: No output from model]")

    except _ArtifactError as exc:
        return _finish(_invalid_token_output(session, exc))
    except (STTExecutionPlanError, STTExecutionUnsupportedError, STTTranscriptionError):
        raise
    except Exception as e:
        if execution_plan is not None:
            raise STTTranscriptionError(
                "Parakeet ONNX transcription failed during planned execution"
            ) from None
        logger.exception(f"Transcription error: {e}")
        return _finish("[Error: Parakeet ONNX transcription failed]")


def transcribe_chunked_onnx(
    audio_data: np.ndarray,
    sample_rate: int,
    session: ort.InferenceSession,
    tokenizer: ParakeetONNXTokenizer,
    chunk_duration: float,
    overlap_duration: float,
    merge_algo: str,
    chunk_callback: Optional[Callable[[int, int], None]] = None
) -> str:
    """
    Transcribe long audio using chunking with ONNX model.

    Args:
        audio_data: Audio samples
        sample_rate: Sample rate
        session: ONNX inference session
        tokenizer: Tokenizer for decoding
        chunk_duration: Chunk duration in seconds
        overlap_duration: Seconds at the end of a chunk to search for a pause to
            split at ('middle'), or the overlap between chunks (other algorithms)
        merge_algo: Merge algorithm ('middle', 'overlap', 'simple')
        chunk_callback: Progress callback

    Returns:
        Merged transcription text
    """
    chunk_samples = int(chunk_duration * sample_rate)
    spans = _chunk_spans(audio_data, sample_rate, chunk_duration, overlap_duration, merge_algo)
    num_chunks = len(spans)

    transcripts = []

    layout: _OnnxInputLayout | None = None
    output_names = [out.name for out in session.get_outputs()]

    for i, (start, end) in enumerate(spans):
        # Extract chunk
        raw_chunk = audio_data[start:end]
        chunk_length = len(raw_chunk)
        chunk = raw_chunk

        # Pad if needed
        if len(chunk) < chunk_samples:
            chunk = np.pad(chunk, (0, chunk_samples - len(chunk)), mode='constant')

        try:
            if layout is None:
                layout = _onnx_input_layout(session)
            inputs = _prepare_onnx_inputs(layout, chunk, sample_rate, chunk_length)
            if inputs is None:
                continue

            # Run inference
            outputs = session.run(output_names, inputs)

            if outputs and len(outputs) > 0:
                output = outputs[0]

                # Get token IDs
                if output.ndim == 3:
                    token_ids = np.argmax(output[0], axis=-1)
                elif output.ndim == 2:
                    token_ids = output[0]
                else:
                    token_ids = output.flatten()

                # Decode
                text = tokenizer.decode(token_ids.tolist())

                if text:
                    transcripts.append(text)

        except _ArtifactError as exc:
            return _invalid_token_output(session, exc)
        except Exception as e:
            logger.exception(f"Error processing chunk {i+1}/{num_chunks}: {e}")

        # Progress callback
        if chunk_callback:
            chunk_callback(i + 1, num_chunks)

    # Merge transcripts
    if merge_algo == 'simple':
        # Simple concatenation
        result = ' '.join(transcripts)
    elif merge_algo == 'overlap':
        # Remove duplicate words at boundaries
        result = merge_with_overlap_removal(transcripts)
    else:  # 'middle'
        # Chunks meet at pauses, so there is no shared text to remove
        result = ' '.join(transcripts)

    return result.strip() if result else "[No speech detected]"


def merge_with_overlap_removal(transcripts: list[str]) -> str:
    """
    Merge the longest case-sensitive boundary overlap of up to five words.

    Each match normalizes accumulated whitespace. Later disjoint fragments
    retain their original spacing and are separated by a single space.

    Args:
        transcripts: List of transcript segments

    Returns:
        Merged transcript
    """
    if not transcripts:
        return ""

    if len(transcripts) == 1:
        return transcripts[0]

    words = transcripts[0].split()
    raw_tail = [transcripts[0]]
    normalized_until = 0
    for current in transcripts[1:]:
        if not current:
            continue
        curr_words = current.split()
        overlap = min(5, len(words), len(curr_words))
        while overlap and words[-overlap:] != curr_words[:overlap]:
            overlap -= 1
        words.extend(curr_words[overlap:])
        if overlap:
            # A match normalizes all text so far; later disjoint fragments keep their spacing.
            normalized_until = len(words)
            raw_tail.clear()
        else:
            raw_tail.append(current)

    if normalized_until:
        del words[normalized_until:]
        words.extend(raw_tail)
        return " ".join(words)
    return " ".join(raw_tail)


def unload_onnx_models():
    """Unload all cached ONNX models to free memory."""
    with _onnx_model_cache_lock:
        _onnx_model_cache.clear()
    logger.info("Unloaded all ONNX models from cache")


#######################################################################################################################
# End of Audio_Transcription_Parakeet_ONNX.py
#######################################################################################################################
