"""Sample-based Silero framing, iterator spans and per-stream ONNX state."""

from collections.abc import Iterator
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np


def frame_size(rate: int) -> int:
    """Silero accepts exactly 32 ms at either native sample rate."""
    if rate not in (8000, 16000):
        raise ValueError("Unsupported Silero sample rate")
    return rate * 32 // 1000


def file_frames(audio: Any, rate: int) -> Iterator[tuple[int, Any]]:
    """Yield full windows and pad a final short window without converting a whole file."""
    width = frame_size(rate)
    for offset in range(0, len(audio), width):
        frame = audio[offset : offset + width]
        if len(frame) < width:
            padded = frame.new_zeros(width) if hasattr(frame, "new_zeros") else np.zeros(width, np.float32)
            padded[: len(frame)] = frame
            frame = padded
        yield offset, frame


def iterator_spans(iterator: Any, audio: Any, rate: int) -> list[dict[str, int]]:
    """Pair native absolute transitions, also accepting legacy frame-relative spans."""
    spans = []
    start = None
    try:
        for offset, frame in file_frames(audio, rate):
            event = iterator(frame, return_seconds=False)
            if not event:
                continue
            for span in event.get("speech_timestamps", []):
                left = max(0, offset + int(span["start"]))
                right = min(len(audio), offset + int(span["end"]))
                if left < right:
                    spans.append({"start": left, "end": right})
            if "start" in event:
                start = max(0, int(event["start"]))
            if "end" in event and start is not None:
                end = min(len(audio), int(event["end"]))
                if start < end:
                    spans.append({"start": start, "end": end})
                start = None
        if start is not None and start < len(audio):
            spans.append({"start": start, "end": len(audio)})
        return spans
    finally:
        iterator.reset_states()


class UnsupportedSignature(ValueError):
    """The graph cannot be bound to the supported mono Silero contract."""


def _validate(meta: Any, shape: tuple[int, ...], dtype: str = "tensor(float)") -> None:
    """Reject conflicting fixed dimensions while allowing symbolic batch and time."""
    if meta.type != dtype or meta.shape is None or len(meta.shape) != len(shape):
        raise UnsupportedSignature(meta.name)
    for dim, expected in zip(meta.shape, shape, strict=True):
        if isinstance(dim, int) and dim != expected:
            raise UnsupportedSignature(meta.name)


@lru_cache(maxsize=4)
def _session(factory: Any, path: str, version: tuple[int, int, int], providers: tuple[str, ...]) -> Any:
    """Cache only the read-only graph. Replacement of the model invalidates it."""
    return factory(path, providers=list(providers))


def load_predictor(runtime: Any, path: Path, rate: int) -> "SileroPredictor":
    """Create fresh recurrent state even when two streams share the same session."""
    stat = path.stat()
    version = (stat.st_ino, stat.st_mtime_ns, stat.st_size)
    providers = tuple(runtime.get_available_providers())
    try:
        session = _session(runtime.InferenceSession, str(path), version, providers)
    except Exception as exc:
        if providers != ("CPUExecutionProvider",) and "CPUExecutionProvider" in providers:
            try:
                session = _session(runtime.InferenceSession, str(path), version, ("CPUExecutionProvider",))
            except Exception as cpu_exc:
                # The runtime defines its own exception hierarchy in a native extension.
                raise RuntimeError("onnx_session_error") from cpu_exc
        else:
            # The runtime defines its own exception hierarchy in a native extension.
            raise RuntimeError("onnx_session_error") from exc
    return SileroPredictor(session, rate)


class SileroPredictor:
    """Bind a stateless waveform, combined state, or split h/c export once."""

    def __init__(self, session: Any, rate: int):
        self.session = session
        self.width = frame_size(rate)
        inputs = {m.name: m for m in session.get_inputs()}
        outputs = {m.name: m for m in session.get_outputs()}
        self.feed: dict[str, np.ndarray] = {}
        self.states: dict[str, str] = {}
        if len(inputs) == 1:
            wave = next(iter(inputs.values()))
        else:
            wave = inputs.pop("input", None)
            if wave is None:
                raise UnsupportedSignature("input")
            if "sr" in inputs:
                sr = inputs.pop("sr")
                shape = (1,) if sr.shape else ()
                _validate(sr, shape, "tensor(int64)")
                self.feed["sr"] = np.array(rate, np.int64).reshape(shape)
            if "state" in inputs:
                self._bind(inputs, outputs, "state", (2, 1, 128))
            else:
                for key in ("h", "c"):
                    self._bind(inputs, outputs, key, (2, 1, 64))
            if "context" in inputs:
                self._bind(inputs, outputs, "context", (1, self.width // 8))
            if inputs:
                raise UnsupportedSignature("extra inputs")

        if not wave.shape or len(wave.shape) > 3 or len(outputs) != 1:
            raise UnsupportedSignature("waveform or probability")
        self.wave = wave.name
        # Current Silero combined-state models expect 64/32 preceding samples.
        # A fixed bare frame, explicit context, and legacy h/c do not.
        self.prefix = 0
        if "state" in self.states and "context" not in self.states and wave.shape[-1] != self.width:
            self.prefix = self.width // 8
        self.shape = (1,) * (len(wave.shape) - 1) + (self.width + self.prefix,)
        _validate(wave, self.shape)
        prob = next(iter(outputs.values()))
        if prob.shape is None or len(prob.shape) > 3:
            raise UnsupportedSignature("probability")
        _validate(prob, (1,) * len(prob.shape))
        self.names = [prob.name, *self.states.values()]
        self.context = np.zeros(self.prefix, np.float32)

    def _bind(self, inputs: dict, outputs: dict, name: str, shape: tuple[int, ...]) -> None:
        """Match every recurrent input to a named output before inference."""
        target = next((k for k in (name + "N", name + "_out", name + "n") if k in outputs), None)
        if name not in inputs or not target:
            raise UnsupportedSignature(name)
        _validate(inputs.pop(name), shape)
        _validate(outputs.pop(target), shape)
        self.states[name] = target
        self.feed[name] = np.zeros(shape, np.float32)

    def reset_states(self) -> None:
        """Clear this stream's recurrent inputs between turns."""
        self.context = np.zeros(self.prefix, np.float32)
        for name in self.states:
            self.feed[name] = np.zeros_like(self.feed[name])

    def __call__(self, frame: np.ndarray) -> float:
        """Advance one frame and retain only its context and next recurrent state."""
        audio = np.concatenate((self.context, frame)) if self.prefix else frame
        try:
            result = self.session.run(self.names, {**self.feed, self.wave: audio.reshape(self.shape)})
        except Exception as exc:
            raise RuntimeError("onnx_inference_error") from exc
        probability = float(np.asarray(result[0]).item())
        if not 0.0 <= probability <= 1.0:
            raise ValueError("Invalid Silero probability")
        for key, state in zip(self.states, result[1:], strict=True):
            if state.shape != self.feed[key].shape or state.dtype != np.float32:
                raise ValueError("Invalid Silero state")
            self.feed[key] = state
        if self.prefix:
            self.context = frame[-self.prefix :].copy()
        return probability


def probability_spans(
    predictor: SileroPredictor, audio: np.ndarray, rate: int, threshold: float, silence: float, pad_ms: int
) -> list[dict[str, float]]:
    """Return padded seconds, bounded by the original audio length."""
    spans = []
    pad = round(rate * pad_ms / 1000)
    start = None
    last = 0
    for offset, frame in file_frames(audio, rate):
        if predictor(frame) >= threshold:
            if start is None:
                start = max(0, offset - pad)
            last = min(len(audio), offset + len(frame))
        elif start is not None and offset + len(frame) - last >= silence * rate:
            spans.append({"start": start / rate, "end": min(last + pad, len(audio)) / rate})
            start = None
    if start is not None:
        spans.append({"start": start / rate, "end": len(audio) / rate})
    return spans
