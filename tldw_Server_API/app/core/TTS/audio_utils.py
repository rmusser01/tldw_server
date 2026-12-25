# audio_utils.py
# Description: Audio processing utilities for TTS voice cloning/reference
#
# Imports
import asyncio
import base64
import binascii
import importlib.util
import io
import math
import os
import shutil
import subprocess  # nosec B404
import sys
import tempfile
import wave
from collections.abc import Iterator
from functools import lru_cache
from pathlib import Path
from typing import Any, Optional, TypedDict

#
# Third-party Imports
import numpy as np
import regex
from loguru import logger

_AUDIO_PROCESS_EXCEPTIONS = (
    EOFError,
    ImportError,
    OSError,
    RuntimeError,
    TimeoutError,
    TypeError,
    ValueError,
    wave.Error,
)
_AUDIO_BASE64_EXCEPTIONS = (binascii.Error, TypeError, ValueError)
_AUDIO_INT_PARSE_EXCEPTIONS = (OverflowError, TypeError, ValueError)


def _audio_codec_exceptions() -> tuple[type[Exception], ...]:
    """Return process exceptions plus loaded audioread/librosa/soundfile base errors."""
    excs: list[type[Exception]] = list(_AUDIO_PROCESS_EXCEPTIONS)
    for mod_name, attr in (
        ("audioread.exceptions", "DecodeError"),
        ("audioread", "DecodeError"),
        ("librosa.util.exceptions", "LibrosaError"),
        ("soundfile", "SoundFileError"),
    ):
        mod = sys.modules.get(mod_name)
        if mod is None:
            continue
        exc_cls = getattr(mod, attr, None)
        if isinstance(exc_cls, type) and issubclass(exc_cls, Exception) and exc_cls not in excs:
            excs.append(exc_cls)
    return tuple(excs)

#
#######################################################################################################################
#
# Audio Processing Utilities for Voice Cloning

class _ReferenceRequirements(TypedDict):
    """Voice reference bounds and target format for one provider."""

    min_duration: float
    max_duration: float
    preferred_sample_rate: int
    formats: set[str]


class AudioProcessor:
    """Process and validate audio for voice cloning/reference"""

    # Supported audio formats
    SUPPORTED_FORMATS = {'.wav', '.mp3', '.flac', '.ogg', '.m4a'}

    # Provider-specific requirements
    PROVIDER_REQUIREMENTS: dict[str, _ReferenceRequirements] = {
        'higgs': {
            'min_duration': 3.0,
            'max_duration': 10.0,
            'preferred_sample_rate': 24000,
            'formats': {'.wav', '.mp3', '.flac'}
        },
        'chatterbox': {
            'min_duration': 5.0,
            'max_duration': 20.0,
            'preferred_sample_rate': 24000,
            'formats': {'.wav', '.mp3'}
        },
        'vibevoice': {
            'min_duration': 3.0,
            'max_duration': 30.0,
            'preferred_sample_rate': 22050,
            'formats': {'.wav', '.mp3'}
        },
        'pocket_tts': {
            'min_duration': 1.0,
            'max_duration': 60.0,
            'preferred_sample_rate': 24000,
            'formats': {'.wav', '.mp3', '.flac', '.ogg', '.m4a'}
        },
        'lux_tts': {
            'min_duration': 3.0,
            'max_duration': 60.0,
            'preferred_sample_rate': 24000,
            'formats': {'.wav', '.mp3', '.flac', '.ogg', '.m4a'}
        },
        'echo_tts': {
            'min_duration': 1.0,
            'max_duration': 300.0,
            'preferred_sample_rate': 44100,
            'formats': {'.wav', '.mp3', '.flac', '.ogg', '.m4a'}
        }
    }

    def __init__(self, ffmpeg_path: str | None = None):
        """Initialize audio processor"""
        self.ffmpeg_path: Optional[str] = None
        self.ffmpeg_available = self._check_ffmpeg(ffmpeg_path)
        self.librosa_available = self._check_librosa()

    def _check_ffmpeg(self, ffmpeg_path: str | None = None) -> bool:
        """Pin an injected or PATH-resolved ffmpeg identity without executing it."""
        try:
            candidate = ffmpeg_path if ffmpeg_path is not None else shutil.which('ffmpeg')
            if not candidate:
                return False
            self.ffmpeg_path = str(Path(candidate).expanduser().resolve())
            return True
        except _AUDIO_PROCESS_EXCEPTIONS as e:
            logger.warning(
                "ffmpeg path could not be resolved; audio conversion limited ({})",
                type(e).__name__,
            )
            return False

    @staticmethod
    def _is_executable_path(value: str | None) -> bool:
        """Return whether value is an absolute, currently executable file path."""
        if not value:
            return False
        path = Path(value)
        try:
            return path.is_absolute() and path.is_file() and os.access(path, os.X_OK)
        except OSError:
            return False

    def _check_librosa(self) -> bool:
        """Check if librosa is available for audio processing"""
        if importlib.util.find_spec("librosa") is None:
            logger.warning("librosa not installed - advanced audio processing unavailable")
            return False
        return True

    def decode_base64_audio(self, base64_data: str) -> bytes:
        """
        Decode base64-encoded audio data.

        Args:
            base64_data: Base64-encoded audio string

        Returns:
            Raw audio bytes

        Raises:
            ValueError: If decoding fails
        """
        try:
            # Remove data URL prefix if present
            if ',' in base64_data:
                base64_data = base64_data.split(',')[1]

            # Decode base64
            audio_bytes = base64.b64decode(base64_data)
            return audio_bytes

        except _AUDIO_BASE64_EXCEPTIONS as e:
            raise ValueError(f"Failed to decode base64 audio: {e}") from e

    def encode_audio_base64(self, audio_bytes: bytes) -> str:
        """
        Encode audio bytes to base64.

        Args:
            audio_bytes: Raw audio bytes

        Returns:
            Base64-encoded string
        """
        return base64.b64encode(audio_bytes).decode('utf-8')

    def validate_audio(
        self,
        audio_bytes: bytes,
        provider: str,
        check_duration: bool = True,
        check_quality: bool = False
    ) -> tuple[bool, Optional[str], dict[str, Any]]:
        """
        Validate audio for a specific provider.

        Args:
            audio_bytes: Raw audio bytes
            provider: TTS provider name
            check_duration: Whether to check duration requirements
            check_quality: Whether to check audio quality (noise, etc.)

        Returns:
            Tuple of (is_valid, error_message, audio_info)
        """
        if provider.lower() not in self.PROVIDER_REQUIREMENTS or not self.librosa_available:
            return True, None, {}
        try:
            data, rate = _decode_reference(audio_bytes)
            return self._validate_waveform(data, rate, provider, check_duration, check_quality)
        except _audio_codec_exceptions() as exc:
            logger.error("Audio validation error ({})", type(exc).__name__)
            detail = str(exc) or type(exc).__name__
            return False, f"Failed to validate audio: {detail}", {}

    def _validate_waveform(
        self, audio_data: np.ndarray, sample_rate: int, provider: str,
        check_duration: bool, check_quality: bool,
    ) -> tuple[bool, str | None, dict[str, Any]]:
        """Apply provider limits to an already decoded mono signal."""
        info: dict[str, Any] = {}
        requirements = self.PROVIDER_REQUIREMENTS[provider.lower()]
        if not len(audio_data) or sample_rate <= 0 or not np.isfinite(audio_data).all():
            return False, "Invalid audio samples", info
        # Get audio info
        info['sample_rate'] = sample_rate
        info['duration'] = len(audio_data) / sample_rate
        info['channels'] = 1 if audio_data.ndim == 1 else audio_data.shape[0]

        # Check duration
        if check_duration:
            if info['duration'] < requirements['min_duration']:
                return False, f"Audio too short: {info['duration']:.1f}s (minimum {requirements['min_duration']}s)", info
            if info['duration'] > requirements['max_duration']:
                return False, f"Audio too long: {info['duration']:.1f}s (maximum {requirements['max_duration']}s)", info

        # Check quality (optional)
        if check_quality:
            # Check for silence
            rms = np.sqrt(np.mean(audio_data**2))
            if rms < 0.001:
                return False, "Audio appears to be silent", info

            # Check for clipping
            if np.any(np.abs(audio_data) > 0.99):
                info['has_clipping'] = True
                logger.warning("Audio may have clipping")

        return True, None, info

    def convert_audio(
        self,
        audio_bytes: bytes,
        target_format: str = 'wav',
        target_sample_rate: Optional[int] = None,
        provider: Optional[str] = None,
        strict: bool = False,
        timeout_seconds: float | None = None,
        ffmpeg_path: str | None = None,
        max_output_bytes: int | None = None,
    ) -> bytes:
        """
        Convert audio to target format and sample rate.

        Args:
            audio_bytes: Input audio bytes
            target_format: Target format (wav, mp3, flac)
            target_sample_rate: Target sample rate (Hz)
            provider: Provider name for specific requirements
            strict: Raise when conversion fails instead of returning original bytes
            timeout_seconds: Optional finite positive ffmpeg subprocess timeout
            ffmpeg_path: Optional pinned absolute ffmpeg executable identity
            max_output_bytes: Optional positive bound for converted output bytes

        Returns:
            Converted audio bytes
        """
        if timeout_seconds is not None:
            try:
                invalid_timeout = (
                    isinstance(timeout_seconds, bool)
                    or not math.isfinite(timeout_seconds)
                    or timeout_seconds <= 0
                )
            except (OverflowError, TypeError, ValueError):
                invalid_timeout = True
            if invalid_timeout:
                raise ValueError("timeout_seconds must be a finite positive number")
        if max_output_bytes is not None and (
            isinstance(max_output_bytes, bool)
            or not isinstance(max_output_bytes, int)
            or max_output_bytes <= 0
        ):
            raise ValueError("max_output_bytes must be a positive integer")

        def conversion_failure(error: Exception) -> bytes:
            logger.error("Audio conversion failed ({})", type(error).__name__)
            if strict:
                raise RuntimeError("Audio conversion failed") from error
            return audio_bytes

        if (
            timeout_seconds is None
            and ffmpeg_path is None
            and not self.ffmpeg_available
            and not self.librosa_available
        ):
            logger.warning("No audio conversion libraries available")
            if strict:
                raise RuntimeError("Audio conversion failed: no conversion libraries available")
            return audio_bytes

        # Get provider requirements if specified
        if provider and provider.lower() in self.PROVIDER_REQUIREMENTS:
            requirements = self.PROVIDER_REQUIREMENTS[provider.lower()]
            if not target_sample_rate:
                target_sample_rate = requirements['preferred_sample_rate']

        input_path: str | None = None
        output_path: str | None = None
        effective_ffmpeg_path = (
            ffmpeg_path
            if ffmpeg_path is not None
            else getattr(self, 'ffmpeg_path', None)
        )
        try:
            use_ffmpeg = (
                timeout_seconds is not None
                or max_output_bytes is not None
                or not self.librosa_available
            )
            if use_ffmpeg:
                if effective_ffmpeg_path is None and timeout_seconds is None:
                    discovered = shutil.which('ffmpeg')
                    if discovered:
                        effective_ffmpeg_path = str(Path(discovered).resolve())
                if not self._is_executable_path(effective_ffmpeg_path):
                    raise OSError("ffmpeg executable unavailable")

            with tempfile.NamedTemporaryFile(suffix='.wav', delete=False) as input_file:
                input_path = input_file.name
                input_file.write(audio_bytes)

            output_suffix = f'.{target_format.lower()}'
            with tempfile.NamedTemporaryFile(suffix=output_suffix, delete=False) as output_file:
                output_path = output_file.name

            if not use_ffmpeg:
                import librosa
                import soundfile as sf

                audio_data, original_sr = librosa.load(input_path, sr=None)

                if target_sample_rate and target_sample_rate != original_sr:
                    audio_data = librosa.resample(
                        audio_data,
                        orig_sr=original_sr,
                        target_sr=target_sample_rate
                    )
                    sample_rate = target_sample_rate
                else:
                    sample_rate = original_sr

                sf.write(output_path, audio_data, sample_rate, format=target_format.upper())
            else:
                cmd = [effective_ffmpeg_path, '-i', input_path, '-y']

                if target_sample_rate:
                    cmd.extend(['-ar', str(target_sample_rate)])

                if provider and provider.lower() in self.PROVIDER_REQUIREMENTS and target_format.lower() == "wav":
                    cmd.extend(["-ac", "1", "-c:a", "pcm_s16le"])
                if max_output_bytes is not None:
                    cmd.extend(['-fs', str(max_output_bytes + 1)])
                cmd.append(output_path)
                result = subprocess.run(  # nosec B603
                    cmd, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                    timeout=timeout_seconds if timeout_seconds is not None else 60.0,
                    check=False,
                )
                if result.returncode != 0:
                    raise RuntimeError("ffmpeg conversion failed")

            with open(output_path, 'rb') as f:
                converted = (
                    f.read(max_output_bytes + 1)
                    if max_output_bytes is not None
                    else f.read()
                )
            if max_output_bytes is not None and len(converted) > max_output_bytes:
                raise ValueError("converted audio exceeds max_output_bytes")
            return converted

        except subprocess.TimeoutExpired as e:
            return conversion_failure(e)
        except _audio_codec_exceptions() as e:
            return conversion_failure(e)
        finally:
            if input_path is not None:
                Path(input_path).unlink(missing_ok=True)
            if output_path is not None:
                Path(output_path).unlink(missing_ok=True)

    async def convert_audio_async(
        self,
        audio_bytes: bytes,
        target_format: str = 'wav',
        target_sample_rate: Optional[int] = None,
        provider: Optional[str] = None,
        strict: bool = False,
        timeout_seconds: float | None = None,
        ffmpeg_path: str | None = None,
        max_output_bytes: int | None = None,
    ) -> bytes:
        """
        Async-friendly wrapper around convert_audio.

        Offloads the potentially blocking conversion (ffmpeg/librosa) to a
        background thread so it does not block the event loop when called
        from async adapters.
        """
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(
            None,
            lambda: self.convert_audio(
                audio_bytes,
                target_format=target_format,
                target_sample_rate=target_sample_rate,
                provider=provider,
                strict=strict,
                timeout_seconds=timeout_seconds,
                ffmpeg_path=ffmpeg_path,
                max_output_bytes=max_output_bytes,
            ),
        )

    def extract_clean_segment(
        self,
        audio_bytes: bytes,
        target_duration: float = 10.0
    ) -> bytes:
        """
        Extract a clean segment from audio (remove silence, find best part).

        Args:
            audio_bytes: Input audio bytes
            target_duration: Target duration in seconds

        Returns:
            Extracted audio segment bytes
        """
        if not self.librosa_available:
            return audio_bytes

        try:
            import librosa
            import soundfile as sf

            # Write to temp file
            with tempfile.NamedTemporaryFile(suffix='.wav', delete=False) as tmp_file:
                tmp_file.write(audio_bytes)
                tmp_path = tmp_file.name

            try:
                # Load audio
                audio_data, sample_rate = librosa.load(tmp_path, sr=None)

                # Remove silence from beginning and end
                audio_trimmed, _ = librosa.effects.trim(audio_data, top_db=20)

                # If still too long, take the middle portion
                if len(audio_trimmed) / sample_rate > target_duration:
                    target_samples = int(target_duration * sample_rate)
                    start = (len(audio_trimmed) - target_samples) // 2
                    audio_trimmed = audio_trimmed[start:start + target_samples]

                # Write output
                output_path = tmp_path + '_clean.wav'
                sf.write(output_path, audio_trimmed, sample_rate)

                # Read cleaned audio
                with open(output_path, 'rb') as f:
                    clean_bytes = f.read()

                Path(output_path).unlink(missing_ok=True)
                return clean_bytes

            finally:
                Path(tmp_path).unlink(missing_ok=True)

        except _audio_codec_exceptions() as e:
            logger.error("Failed to extract clean segment ({})", type(e).__name__)
            return audio_bytes


def _decode_reference(data: bytes) -> tuple[np.ndarray, int]:
    """Keep file-based decoder support for formats not readable from a buffer."""
    import librosa

    with tempfile.TemporaryDirectory() as directory:
        source = Path(directory) / "reference.wav"
        source.write_bytes(data)
        waveform, sample_rate = librosa.load(str(source), sr=None)
        return waveform, sample_rate


def _reference_pcm(data: bytes, rate: int) -> bytes | None:
    """Accept only complete, nonempty 16-bit mono PCM in the requested WAV container."""
    try:
        with wave.open(io.BytesIO(data), "rb") as stream:
            if stream.getframerate() != rate or stream.getnchannels() != 1 or stream.getsampwidth() != 2:
                return None
            frames = stream.getnframes()
            samples = stream.readframes(frames)
            return samples if frames and len(samples) == frames * 2 else None
    except (EOFError, OSError, wave.Error):
        return None


def _reference_wav(samples: bytes, rate: int) -> bytes:
    """Package mono 16-bit samples without a temporary output file."""
    output = io.BytesIO()
    with wave.open(output, "wb") as stream:
        stream.setparams((1, 2, rate, 0, "NONE", ""))
        stream.writeframes(samples)
    return output.getvalue()


def _convert_reference(
    processor: AudioProcessor, raw: bytes, provider: str, rate: int,
    decoded: tuple[np.ndarray, int] | None,
) -> tuple[bytes, bytes]:
    """Reuse validated samples or run the pinned transcoder, then verify its output."""
    if decoded is not None:
        data, original_rate = decoded
        try:
            if rate != original_rate:
                import librosa

                data = librosa.resample(data, orig_sr=original_rate, target_sr=rate)
            if not len(data) or not np.isfinite(data).all():
                raise ValueError("Invalid resampled voice reference")
            samples = np.clip(data * 32768, -32768, 32767).astype("<i2").tobytes()
            if not samples:
                raise ValueError("Invalid resampled voice reference")
            return _reference_wav(samples, rate), samples
        except _audio_codec_exceptions() as exc:
            logger.warning("Voice resampling failed ({})", type(exc).__name__)

    requirements = processor.PROVIDER_REQUIREMENTS.get(provider.lower())
    max_duration = float(requirements.get("max_duration", 30.0)) if requirements else 30.0
    max_output_bytes = max(32 * 1024 * 1024, int((max_duration + 5.0) * rate * 2) + 4096)
    converted = processor.convert_audio(
        raw,
        target_format="wav",
        target_sample_rate=rate,
        provider=provider,
        strict=True,
        timeout_seconds=30,
        max_output_bytes=max_output_bytes,
    )
    pcm = _reference_pcm(converted, rate)
    if pcm is None:
        raise RuntimeError("Audio conversion failed: invalid output WAV")
    return converted, pcm


@lru_cache(maxsize=1)
def _reference_processor(processor_type: type[AudioProcessor]) -> AudioProcessor:
    """Pin the processor's read-only codec capabilities across requests. Audio stays local."""
    return processor_type()


def _process_voice_reference(
    source: str | bytes, provider: str, validate: bool, convert: bool, *,
    check_quality: bool = True, target_sample_rate: int | None = None,
    trim_seconds: int | None = None, async_call: bool = False,
) -> tuple[bytes | None, str | None]:
    """Prepare a single reference on the caller's worker, retaining no shared audio state."""
    try:
        processor = _reference_processor(AudioProcessor)
        raw = source if isinstance(source, bytes) else processor.decode_base64_audio(source)
        requirements = processor.PROVIDER_REQUIREMENTS.get(provider.lower())
        if not requirements or not (convert or validate):
            return raw, None

        rate = target_sample_rate or requirements["preferred_sample_rate"]
        pcm = _reference_pcm(raw, rate)
        decoded = None
        if processor.librosa_available and pcm is None:
            try:
                decoded = _decode_reference(raw)
            except _audio_codec_exceptions() as exc:
                logger.warning("Voice reference decode failed ({})", type(exc).__name__)
                if validate and not convert:
                    return None, "Failed to validate audio"
        if validate and decoded is not None:
            valid, error, _ = processor._validate_waveform(*decoded, provider, True, check_quality)
            if not valid:
                return None, error or "Invalid audio"

        if convert and pcm is None:
            raw, pcm = _convert_reference(processor, raw, provider, rate, decoded)

        if validate and decoded is None and pcm is not None:
            samples = np.frombuffer(pcm, dtype="<i2").astype(np.float32) / 32768
            valid, error, _ = processor._validate_waveform(samples, rate, provider, True, check_quality)
            if not valid:
                return None, error or "Invalid audio"
        if convert and trim_seconds and pcm and len(pcm) > trim_seconds * rate * 2:
            raw = _reference_wav(pcm[:trim_seconds * rate * 2], rate)
        return raw, None
    except _audio_codec_exceptions() as exc:
        suffix = " (async)" if async_call else ""
        logger.error("Failed to process voice reference{} ({})", suffix, type(exc).__name__)
        return None, str(exc) or type(exc).__name__


def process_voice_reference(
    base64_audio: str | bytes,
    provider: str,
    validate: bool = True,
    convert: bool = True,
) -> tuple[bytes | None, str | None]:
    """Prepare a base64 string or the already decoded bytes supplied by TTS adapters."""
    return _process_voice_reference(base64_audio, provider, validate, convert)


async def process_voice_reference_async(
    base64_audio: str | bytes,
    provider: str,
    validate: bool = True,
    convert: bool = True,
    *,
    check_quality: bool = True,
    target_sample_rate: int | None = None,
    trim_seconds: int | None = None,
) -> tuple[bytes | None, str | None]:
    """Run discovery, decoding, validation and conversion on one bounded pool worker."""
    return await asyncio.to_thread(
        _process_voice_reference, base64_audio, provider, validate, convert,
        check_quality=check_quality, target_sample_rate=target_sample_rate,
        trim_seconds=trim_seconds, async_call=True,
    )


def _split_sentences(text: str) -> Iterator[str]:
    """End a sentence after the entire punctuation grapheme, including any marks."""
    start = 0
    for punctuation in regex.finditer(r"(?=[.!?。！？])\X", text):
        yield text[start:punctuation.end()].strip()
        start = punctuation.end()
    if tail := text[start:].strip():
        yield tail


def _split_long_word(word: str, limit: int) -> Iterator[str]:
    """Keep graphemes intact unless one grapheme alone exceeds the provider limit."""
    start = 0
    for grapheme in regex.finditer(r"\X", word):
        if grapheme.end() - start <= limit:
            continue
        if grapheme.start() > start:
            yield word[start:grapheme.start()]
            start = grapheme.start()
        while grapheme.end() - start > limit:
            yield word[start:start + limit]
            start += limit
    yield word[start:]


def split_text_into_chunks(
    text: str,
    target_chars: int = 120,
    max_chars: int = 150,
    min_chars: int = 50,
) -> list[str]:
    """Split at sentences and words within a hard code-point limit.

    Oversize sentences collapse word separators to a space. Long tokens retain
    their text, including clusters that require multiple code points.
    """
    if not isinstance(text, str):
        text = str(text or "")
    text = text.strip()
    if not text:
        return []

    if max_chars <= 0:
        raise ValueError("max_chars must be positive")
    target_chars = min(target_chars, max_chars)
    if len(text) <= max_chars:
        return [text]

    chunks: list[str] = []
    current = ""

    for sentence in _split_sentences(text):
        if len(sentence) > max_chars:
            if current:
                chunks.append(current.strip())
                current = ""
            words = sentence.split()
            buf = ""
            for word in words:
                if len(word) > max_chars:
                    if buf:
                        chunks.append(buf)
                    pieces = list(_split_long_word(word, max_chars))
                    chunks.extend(pieces[:-1])
                    buf = pieces[-1]
                elif len(buf) + len(word) + 1 <= target_chars:
                    buf = f"{buf} {word}".strip()
                else:
                    if buf:
                        chunks.append(buf.strip())
                    buf = word
            if buf:
                chunks.append(buf.strip())
            continue

        if len(current) + len(sentence) + 1 <= target_chars:
            current = f"{current} {sentence}".strip()
        else:
            if current:
                chunks.append(current.strip())
            current = sentence

    if current:
        chunks.append(current.strip())

    if len(chunks) >= 2 and len(chunks[-1]) < min_chars and len(chunks[-2]) + 1 + len(chunks[-1]) <= max_chars:
        chunks[-2] = f"{chunks[-2]} {chunks[-1]}".strip()
        chunks.pop()

    return chunks


def _fade_sample_count(sample_rate: int, crossfade_ms: int) -> int:
    """Return the requested number of overlapping samples, or zero for no fade."""
    try:
        return max(0, int(sample_rate * (crossfade_ms / 1000.0)))
    except _AUDIO_INT_PARSE_EXCEPTIONS:
        return 0


def crossfade_audio(
    left: np.ndarray,
    right: np.ndarray,
    sample_rate: int,
    crossfade_ms: int = 50,
) -> np.ndarray:
    """Crossfade two audio arrays by a fixed duration."""
    if left is None or left.size == 0:
        return right
    if right is None or right.size == 0:
        return left

    fade_samples = _fade_sample_count(sample_rate, crossfade_ms)
    if fade_samples <= 0:
        return np.concatenate([left, right])

    fade_samples = min(fade_samples, left.shape[-1], right.shape[-1])
    if fade_samples <= 0:
        return np.concatenate([left, right])

    def _to_float(audio: np.ndarray) -> np.ndarray:
        if np.issubdtype(audio.dtype, np.integer):
            return audio.astype(np.float32) / np.iinfo(audio.dtype).max
        return audio.astype(np.float32)

    left_f = _to_float(left)
    right_f = _to_float(right)
    t = np.linspace(0.0, 1.0, fade_samples, dtype=np.float32)
    left_tail = left_f[-fade_samples:] * (1.0 - t)
    right_head = right_f[:fade_samples] * t
    merged = np.concatenate([left_f[:-fade_samples], left_tail + right_head, right_f[fade_samples:]])

    if np.issubdtype(left.dtype, np.integer):
        max_val = np.iinfo(left.dtype).max
        merged = np.clip(merged, -1.0, 1.0) * max_val
        return merged.astype(left.dtype)
    return merged.astype(np.float32)


def crossfade_audio_parts(parts: list[np.ndarray], sample_rate: int, crossfade_ms: int = 50) -> np.ndarray:
    """Join mono segments with the sample values and dtype of successive two-part fades."""
    audio = [part for part in parts if part.size]
    if not audio:
        return parts[-1] if parts else np.empty(0, dtype=np.float32)
    if len(audio) == 1:
        return audio[0]

    fade = _fade_sample_count(sample_rate, crossfade_ms)
    if not fade:
        # Pairwise promotion can differ from taking a common dtype across all inputs.
        dtype = audio[0].dtype
        pending = [audio[0]]
        for part in audio[1:]:
            promoted = np.promote_types(dtype, part.dtype)
            if promoted != dtype and len(pending) > 1:
                pending = [np.concatenate(pending, dtype=dtype)]
            pending.append(part)
            dtype = promoted
        return np.concatenate(pending, dtype=dtype)

    first = audio[0]
    size = first.size
    for part in audio[1:]:
        size += part.size - min(fade, size, part.size)
    output_dtype = first.dtype if np.issubdtype(first.dtype, np.integer) else np.float32
    output = np.empty(size, dtype=output_dtype)
    used = first.size
    output[:used] = first
    pending_start = 0
    for part in audio[1:]:
        overlap_start = used - min(fade, used, part.size)
        # The previous join's new samples must go through left-side quantization
        # on this fade. Earlier finalized samples can stay in the output buffer.
        start = min(pending_start, overlap_start)
        joined = crossfade_audio(output[start:used], part, sample_rate, crossfade_ms)
        used = start + joined.size
        output[start:used] = joined
        pending_start = overlap_start
    return output


def _to_float_mono(audio: np.ndarray) -> np.ndarray:
    arr = np.asarray(audio)
    if arr.ndim > 1:
        arr = arr.mean(axis=0) if arr.shape[0] <= arr.shape[-1] else arr.mean(axis=1)
    arr = arr.reshape(-1)
    if np.issubdtype(arr.dtype, np.integer):
        max_val = np.iinfo(arr.dtype).max
        if max_val > 0:
            return arr.astype(np.float32) / float(max_val)
    return arr.astype(np.float32)


def compute_audio_rms(audio: np.ndarray) -> float:
    """Compute RMS for a PCM audio buffer."""
    audio_f = _to_float_mono(audio)
    if audio_f.size == 0:
        return 0.0
    return float(np.sqrt(np.mean(audio_f ** 2)))


def compute_audio_peak(audio: np.ndarray) -> float:
    """Compute peak absolute amplitude for a PCM audio buffer."""
    audio_f = _to_float_mono(audio)
    if audio_f.size == 0:
        return 0.0
    return float(np.max(np.abs(audio_f)))


def trailing_silence_duration_ms(
    audio: np.ndarray,
    sample_rate: int,
    threshold: float = 0.01,
) -> int:
    """Return trailing silence duration in milliseconds."""
    if sample_rate <= 0:
        return 0
    audio_f = _to_float_mono(audio)
    if audio_f.size == 0:
        return 0
    mask = np.abs(audio_f) > float(threshold)
    if not np.any(mask):
        return int(round((len(audio_f) / float(sample_rate)) * 1000))
    last_idx = int(np.where(mask)[0][-1])
    trailing_samples = len(audio_f) - last_idx - 1
    return int(round((trailing_samples / float(sample_rate)) * 1000))


def trim_trailing_silence(
    audio: np.ndarray,
    sample_rate: int,
    threshold: float = 0.01,
    min_silence_ms: int = 0,
) -> np.ndarray:
    """Trim trailing silence from a PCM buffer, preserving dtype."""
    if sample_rate <= 0:
        return audio
    audio_f = _to_float_mono(audio)
    if audio_f.size == 0:
        return audio
    mask = np.abs(audio_f) > float(threshold)
    if not np.any(mask):
        return audio
    last_idx = int(np.where(mask)[0][-1])
    trailing_samples = len(audio_f) - last_idx - 1
    if min_silence_ms > 0:
        min_samples = int(sample_rate * (min_silence_ms / 1000.0))
        if trailing_samples < min_samples:
            return audio
    return np.asarray(audio).reshape(-1)[: last_idx + 1]


def analyze_audio_signal(
    audio: np.ndarray,
    sample_rate: int,
    silence_threshold: float = 0.01,
) -> dict[str, float]:
    """Compute basic audio metrics for quality checks."""
    audio_f = _to_float_mono(audio)
    duration_sec = len(audio_f) / float(sample_rate or 1)
    rms = compute_audio_rms(audio_f)
    peak = compute_audio_peak(audio_f)
    trailing_ms = trailing_silence_duration_ms(audio_f, sample_rate, threshold=silence_threshold)
    return {
        "duration_sec": float(duration_sec),
        "rms": float(rms),
        "peak": float(peak),
        "trailing_silence_ms": float(trailing_ms),
    }


def evaluate_audio_quality(
    audio: np.ndarray,
    sample_rate: int,
    *,
    text_length: int = 0,
    min_text_length: int = 40,
    min_rms: float = 0.001,
    min_peak: float = 0.02,
    silence_threshold: float = 0.01,
    trailing_silence_ms: int = 800,
    expected_chars_per_sec: float = 15.0,
    min_duration_ratio: float = 0.5,
    min_duration_seconds: float = 0.4,
) -> tuple[dict[str, float], list[str]]:
    """Evaluate audio quality and return metrics + warning codes."""
    metrics = analyze_audio_signal(audio, sample_rate, silence_threshold=silence_threshold)
    warnings: list[str] = []

    if metrics["rms"] < min_rms or metrics["peak"] < min_peak:
        warnings.append(
            f"low_levels(rms={metrics['rms']:.4f}, peak={metrics['peak']:.4f})"
        )

    if trailing_silence_ms > 0 and metrics["trailing_silence_ms"] >= trailing_silence_ms:
        warnings.append(f"trailing_silence_ms={metrics['trailing_silence_ms']:.0f}")

    if expected_chars_per_sec > 0 and text_length >= min_text_length:
        expected = text_length / float(expected_chars_per_sec)
        min_expected = max(min_duration_seconds, expected * min_duration_ratio)
        if metrics["duration_sec"] < min_expected:
            warnings.append(
                f"duration_short(actual={metrics['duration_sec']:.2f}s, expected>={min_expected:.2f}s)"
            )

    return metrics, warnings

#
# End of audio_utils.py
#######################################################################################################################
