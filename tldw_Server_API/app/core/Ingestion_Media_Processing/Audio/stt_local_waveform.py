"""Waveform preparation for local Qwen3-ASR and VibeVoice inference."""

from collections.abc import Callable
from pathlib import Path

import numpy as np
from loguru import logger

from tldw_Server_API.app.core.exceptions import BadRequestError


def load_mono_waveform(
    audio_path: Path,
    target_sample_rate: int,
    *,
    read: Callable[..., tuple[np.ndarray, int]],
    resample: Callable[[np.ndarray, int, int], tuple[np.ndarray, int]],
) -> tuple[np.ndarray, int, float]:
    """Decode float32 samples and report the rate and duration actually returned."""
    try:
        samples, rate = read(str(audio_path), dtype="float32")
    except Exception as exc:
        raise BadRequestError(f"Failed to read audio file {audio_path}: {exc}") from exc

    samples = np.asarray(samples, dtype=np.float32)
    if samples.ndim > 1:
        # Accumulate the channel mean in double precision, directly into a float32 output.
        # This also handles finite floating-point WAV samples whose channel sum overflows float32.
        weights = np.full(samples.shape[1], 1.0 / samples.shape[1])
        mono = np.empty(samples.shape[0], dtype=np.float32)
        np.einsum("fc,c->f", samples, weights, out=mono, dtype=np.float64, casting="unsafe")
        samples = mono
    if target_sample_rate > 0 and rate != target_sample_rate:
        samples, rate = resample(samples, rate, target_sample_rate)
    return samples, int(rate), len(samples) / float(rate or 1)


def maybe_resample_waveform(
    audio_np: np.ndarray,
    sample_rate: int,
    target_sample_rate: int,
    *,
    provider: str,
    recoverable_errors: tuple[type[BaseException], ...],
) -> tuple[np.ndarray, int]:
    """Use the optional torchaudio resampler, retaining native audio on recoverable failures."""
    if sample_rate == target_sample_rate:
        return audio_np, sample_rate
    try:
        import torch
        from torchaudio.functional import resample

        batched = torch.from_numpy(np.asarray(audio_np, dtype=np.float32)).unsqueeze(0)
        output = resample(batched, sample_rate, target_sample_rate)
        return np.asarray(output.squeeze(0).cpu().numpy(), dtype=np.float32), target_sample_rate
    except recoverable_errors as exc:
        logger.warning(
            "{}: resampling from {} Hz to {} Hz failed; proceeding at original rate. Error: {}",
            provider,
            sample_rate,
            target_sample_rate,
            exc,
        )
        return audio_np, sample_rate
