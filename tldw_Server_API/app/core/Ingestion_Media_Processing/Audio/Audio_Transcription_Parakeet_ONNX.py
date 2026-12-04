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

logger = logger


def _resolve_snapshot_download() -> Any:
    """Resolve snapshot_download with patch-friendly precedence.

    Why:
    - Some tests patch ``huggingface_hub.snapshot_download``.
    - Others patch this module's ``snapshot_download`` symbol directly.
    - Import order can otherwise leave a stale function bound here.
    """
    global snapshot_download

    local_fn = snapshot_download
    runtime_fn = None
    try:
        import importlib as _importlib
        hub_mod = _importlib.import_module("huggingface_hub")
        runtime_fn = getattr(hub_mod, "snapshot_download", None)
    except (ImportError, ModuleNotFoundError, RuntimeError):
        runtime_fn = None

    if runtime_fn is None:
        return local_fn
    if local_fn is None:
        snapshot_download = runtime_fn
        return runtime_fn
    if local_fn is runtime_fn:
        return local_fn

    # Respect explicit direct patches against this module-level symbol.
    local_mod = str(getattr(local_fn, "__module__", ""))
    local_cls_mod = str(getattr(getattr(local_fn, "__class__", object), "__module__", ""))
    if local_mod.startswith("unittest.mock") or local_cls_mod.startswith("unittest.mock"):
        return local_fn

    # Otherwise prefer runtime symbol so patched huggingface_hub lookups are honored.
    snapshot_download = runtime_fn
    return runtime_fn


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


def get_mel_features(audio: np.ndarray, sample_rate: int = 16000) -> np.ndarray:
    """
    Extract mel-spectrogram features from audio.

    Args:
        audio: Audio samples
        sample_rate: Sample rate

    Returns:
        Mel-spectrogram features
    """
    try:
        import librosa
        use_librosa = True
    except ImportError:
        logger.debug("librosa not installed; using lightweight fallback feature extractor")
        use_librosa = False

    # Ensure audio is float32
    if audio.dtype != np.float32:
        audio = audio.astype(np.float32)

    # Normalize audio
    if np.abs(audio).max() > 1.0:
        audio = audio / np.abs(audio).max()

    if use_librosa:
        # Extract mel-spectrogram via librosa
        mel_spec = librosa.feature.melspectrogram(
            y=audio,
            sr=sample_rate,
            n_fft=512,
            hop_length=160,  # 10ms hop
            win_length=400,  # 25ms window
            n_mels=80,
            fmin=0,
            fmax=8000
        )
        log_mel = np.log(mel_spec + 1e-10).T  # (time, features)
    else:
        # Minimal fallback: frame and compute simple energy-based features
        frame = 400
        hop = 160
        if audio.ndim != 1:
            audio = audio.reshape(-1)
        # Pad to full frames
        total = len(audio)
        if total < frame:
            pad = frame - total
            audio = np.pad(audio, (0, pad), mode='constant')
            total = len(audio)
        num_frames = 1 + max(0, (total - frame) // hop)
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


def _prepare_onnx_inputs(
    session: Any,
    features: np.ndarray,
    waveform: Optional[np.ndarray] = None,
    signal_length: int | None = None,
) -> dict[str, np.ndarray]:
    """
    Build a best-effort ONNX input map from runtime input names.

    Different exported Parakeet variants use different names for the feature
    or waveform tensor (e.g. `input_features`, `encoder_outputs`, `waveforms`).
    This helper keeps mapping resilient across those variants and test doubles.
    """
    inputs_meta = list(session.get_inputs() or [])
    input_names = [_onnx_input_name(inp) for inp in inputs_meta]
    prepared: dict[str, np.ndarray] = {}
    explicit_signal_length: int | None = None
    if signal_length is not None:
        try:
            explicit_signal_length = max(0, int(signal_length))
        except (OverflowError, TypeError, ValueError):
            explicit_signal_length = None

    signal_name: str | None = None
    signal_tensor = features
    signal_length = int(features.shape[1]) if features.ndim >= 2 else int(features.size)

    if waveform is not None:
        for input_meta in inputs_meta:
            if _is_raw_waveform_input(input_meta):
                signal_name = _onnx_input_name(input_meta)
                signal_tensor = waveform.astype(np.float32, copy=False)
                signal_length = (
                    explicit_signal_length
                    if explicit_signal_length is not None
                    else int(signal_tensor.shape[-1])
                )
                break

    if signal_name is None:
        for input_meta in inputs_meta:
            if _is_feature_input(input_meta):
                signal_name = _onnx_input_name(input_meta)
                signal_tensor = features
                signal_length = int(features.shape[1]) if features.ndim >= 2 else int(features.size)
                break

    if signal_name is None:
        for input_meta in inputs_meta:
            name = _onnx_input_name(input_meta)
            if _is_length_input_name(name):
                continue
            signal_name = name
            if waveform is not None and _onnx_input_rank(input_meta) == 2:
                signal_tensor = waveform.astype(np.float32, copy=False)
                signal_length = (
                    explicit_signal_length
                    if explicit_signal_length is not None
                    else int(signal_tensor.shape[-1])
                )
            break

    if signal_name is not None:
        prepared[signal_name] = signal_tensor

    for name in input_names:
        if name == signal_name:
            continue
        lname = str(name).lower()
        if _is_length_input_name(name) or "seq_len" in lname:
            prepared[name] = np.array([signal_length], dtype=np.int64)
        elif "batch" in lname:
            prepared[name] = np.array([signal_tensor.shape[0]], dtype=np.int64)

    return prepared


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


def _middle_trimmed_chunk_text(text: str, chunk_duration: float, overlap_duration: float) -> str:
    """Trim the start of a chunk transcript using the existing middle-merge heuristic."""
    if chunk_duration <= 0 or overlap_duration <= 0:
        return text
    overlap_chars = int(len(text) * overlap_duration / chunk_duration)
    if overlap_chars <= 0:
        return text
    return text[overlap_chars // 2:]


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

    if planned:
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

        download_fn = _resolve_snapshot_download() if allow_download else None

        is_existing_local_dir = model_dir.exists() and model_dir.is_dir()
        is_explicit_local_path = _is_explicit_local_model_path(model_path)
        is_local_model = is_existing_local_dir or is_explicit_local_path
        if is_explicit_local_path and not is_existing_local_dir:
            logger.error("Local Parakeet ONNX model directory does not exist: {}", model_dir)
            return None, None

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
            model_dir = None
            if download_fn is not None:
                try:
                    model_dir = snapshot(offline=True)
                except FileNotFoundError:
                    model_dir = None
            if model_dir is None and legacy_key_safe and legacy_dir.is_dir():
                model_dir = legacy_dir

            if model_dir is None or _remote_parakeet_cache_needs_refresh(model_dir):
                if download_fn is None:
                    raise _ArtifactError("Incomplete Parakeet cache; install the complete model locally")
                model_dir = snapshot()
                repair_attempted = True
                if _remote_parakeet_cache_needs_refresh(model_dir):
                    logger.error("Remote Parakeet ONNX cache remains incomplete after refresh")
                    return None, None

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
        overlap_duration: Overlap between chunks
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
            session, tokenizer = loaded.components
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
            audio_data, file_sr = sf.read(str(audio_data))
            if file_sr != sample_rate:
                # Resample if needed
                import librosa
                audio_data = librosa.resample(
                    audio_data,
                    orig_sr=file_sr,
                    target_sr=sample_rate
                )
        except (ImportError, OSError, RuntimeError, TypeError, ValueError) as e:
            if execution_plan is not None:
                raise STTTranscriptionError(
                    "Parakeet ONNX audio decode failed during planned execution"
                ) from None
            logger.exception(f"Failed to load audio file: {e}")
            return _finish("[Error: Failed to load audio]")

    # Ensure numpy array
    if not isinstance(audio_data, np.ndarray):
        return _finish("[Error: Invalid audio data type]")

    # Convert to mono if stereo
    if len(audio_data.shape) > 1:
        audio_data = np.mean(audio_data, axis=1)

    # Check if we need chunking
    audio_duration = len(audio_data) / sample_rate

    bundle_transcribe = getattr(session, "transcribe", None)
    session_run = getattr(session, "run", None)
    if isinstance(session, ParakeetOnnxAsrRuntime) or (
        callable(bundle_transcribe) and not callable(session_run)
    ):
        try:
            if chunk_duration and audio_duration > chunk_duration:
                chunk_samples = int(chunk_duration * sample_rate)
                overlap_samples = int(overlap_duration * sample_rate)
                stride_samples = max(1, chunk_samples - overlap_samples)
                transcripts: list[str] = []
                total_samples = len(audio_data)
                num_chunks = max(
                    1,
                    int(np.ceil(max(1, total_samples - overlap_samples) / stride_samples)),
                )
                for i in range(num_chunks):
                    start = i * stride_samples
                    end = min(start + chunk_samples, total_samples)
                    chunk = audio_data[start:end]
                    text = bundle_transcribe(chunk, sample_rate)
                    if text and not text.startswith("["):
                        if merge_algo == "middle" and i > 0 and overlap_samples > 0:
                            text = _middle_trimmed_chunk_text(
                                text,
                                chunk_duration,
                                overlap_duration,
                            )
                        transcripts.append(text)
                    if chunk_callback:
                        chunk_callback(i + 1, num_chunks)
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
        # Extract features
        features = get_mel_features(audio_data, sample_rate)

        if features.size == 0:
            return _finish("[Error: Feature extraction failed]")

        # Prepare input for ONNX
        # Add batch dimension
        features = np.expand_dims(features, axis=0)
        waveform = _prepare_waveform_input(audio_data)

        output_names = [out.name for out in session.get_outputs()]

        # Prepare inputs
        inputs = _prepare_onnx_inputs(session, features, waveform=waveform)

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
        overlap_duration: Overlap between chunks
        merge_algo: Merge algorithm ('middle', 'overlap', 'simple')
        chunk_callback: Progress callback

    Returns:
        Merged transcription text
    """
    chunk_samples = int(chunk_duration * sample_rate)
    overlap_samples = int(overlap_duration * sample_rate)
    stride_samples = chunk_samples - overlap_samples

    total_samples = len(audio_data)
    num_chunks = max(1, int(np.ceil((total_samples - overlap_samples) / stride_samples)))

    transcripts = []

    # Get input/output names
    output_names = [out.name for out in session.get_outputs()]

    for i in range(num_chunks):
        start = i * stride_samples
        end = min(start + chunk_samples, total_samples)

        # Extract chunk
        raw_chunk = audio_data[start:end]
        chunk_length = len(raw_chunk)
        chunk = raw_chunk

        # Pad if needed
        if len(chunk) < chunk_samples:
            chunk = np.pad(chunk, (0, chunk_samples - len(chunk)), mode='constant')

        try:
            # Extract features
            features = get_mel_features(chunk, sample_rate)

            if features.size == 0:
                continue

            # Add batch dimension
            features = np.expand_dims(features, axis=0)
            waveform = _prepare_waveform_input(chunk)

            # Prepare inputs
            inputs = _prepare_onnx_inputs(
                session,
                features,
                waveform=waveform,
                signal_length=chunk_length,
            )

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
                    if merge_algo == 'middle' and i > 0 and overlap_samples > 0:
                        text = _middle_trimmed_chunk_text(
                            text,
                            chunk_duration,
                            overlap_duration,
                        )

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
        # Already handled trimming above
        result = ' '.join(transcripts)

    return result.strip() if result else "[No speech detected]"


def merge_with_overlap_removal(transcripts: list[str]) -> str:
    """
    Merge transcripts by removing duplicate words at boundaries.

    Args:
        transcripts: List of transcript segments

    Returns:
        Merged transcript
    """
    if not transcripts:
        return ""

    if len(transcripts) == 1:
        return transcripts[0]

    result = transcripts[0]

    for i in range(1, len(transcripts)):
        current = transcripts[i]
        if not current:
            continue

        # Find overlapping words
        prev_words = result.split()
        curr_words = current.split()

        if not prev_words or not curr_words:
            result = result + " " + current
            continue

        # Look for overlap (simplified - check last few words)
        overlap_found = False
        for overlap_size in range(min(5, len(prev_words), len(curr_words)), 0, -1):
            if prev_words[-overlap_size:] == curr_words[:overlap_size]:
                # Found overlap, merge without duplicates
                result = ' '.join(prev_words + curr_words[overlap_size:])
                overlap_found = True
                break

        if not overlap_found:
            result = result + " " + current

    return result


def unload_onnx_models():
    """Unload all cached ONNX models to free memory."""
    with _onnx_model_cache_lock:
        _onnx_model_cache.clear()
    logger.info("Unloaded all ONNX models from cache")


#######################################################################################################################
# End of Audio_Transcription_Parakeet_ONNX.py
#######################################################################################################################
