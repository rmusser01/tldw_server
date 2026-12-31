"""NeuTTS adapter (Air/Nano)

Integrates the NeuTTS Air text-to-speech model (on-device, voice cloning)
into the unified TTS adapter framework. Supports:
- Non-streaming generation (all backends)
- Streaming generation when using a GGUF backbone (llama-cpp)

Requirements (install as needed):
- neucodec>=0.0.4
- librosa, phonemizer, transformers
- optional: llama-cpp-python (for GGUF streaming), onnxruntime (if using ONNX codec)

Reference upstream: https://github.com/neuphonic/neutts-air
"""
from __future__ import annotations

import asyncio
import tempfile
from collections.abc import AsyncGenerator, Callable
from contextlib import aclosing
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
from loguru import logger

from ..tts_exceptions import (
    TTSGenerationError,
    TTSModelLoadError,
    TTSProviderNotConfiguredError,
    TTSValidationError,
)
from ..tts_validation import validate_tts_request
from ..utils import hold_tts_engine, parse_bool, tts_model_load_lock
from .base import (
    AudioFormat,
    ProviderStatus,
    TTSAdapter,
    TTSCapabilities,
    TTSRequest,
    TTSResponse,
)

if TYPE_CHECKING:
    from ..vendors.neuttsair.neutts import NeuTTSAir


def _safe_exception_label(exc: BaseException) -> str:
    """Return a non-sensitive exception identifier for logs."""
    return type(exc).__name__


class NeuTTSAdapter(TTSAdapter):
    """Adapter for NeuTTS provider (Air/Nano)."""

    def __init__(self, config: dict[str, Any] | None = None):
        super().__init__(config=config)
        self.sample_rate: int = int(self.config.get("sample_rate", 24000))

        # NeuTTS backbone/codec configuration
        self.backbone_repo: str = str(
            self.config.get("backbone_repo", "neuphonic/neutts-air")
        )
        self.backbone_device: str = str(self.config.get("backbone_device", "cpu"))
        self.codec_repo: str = str(
            self.config.get("codec_repo", "neuphonic/neucodec")
        )
        self.codec_device: str = str(self.config.get("codec_device", "cpu"))

        # Will be set after init
        self._engine: NeuTTSAir | None = None
        # Engine calls run on worker threads; one at a time, as a llama-cpp context is not thread-safe.
        self._engine_lock = asyncio.Lock()
        self._is_quantized_model = False
        self._supports_streaming = False
        self.audio_normalizer = None

    async def _cleanup_resources(self) -> None:
        self._engine = None

    async def initialize(self) -> bool:
        """Initialize NeuTTS Air engine and dependencies."""
        try:
            logger.info(
                f"NeuTTS: loading backbone={self.backbone_repo} codec={self.codec_repo}"
            )
            load_lock = tts_model_load_lock(self.provider_key, f"{self.backbone_repo}:{self.codec_repo}")
            async with hold_tts_engine(load_lock) as run:
                engine = await run(self._load_engine)
                self._engine = engine
            try:
                from ..tts_resource_manager import get_resource_manager
                resource_manager = await get_resource_manager()
                await self._register_managed_model(
                    resource_manager,
                    provider=self.provider_name.lower(),
                    model_instance=engine,
                    cleanup_callback=self._model_slot_cleanup("_engine", self._release_evicted_model),
                    model_key=f"{self.backbone_repo}:{self.codec_repo}",
                )
            except Exception as registration_error:
                logger.debug(
                    "NeuTTS provider registration failed; continuing; exception_type={}",
                    _safe_exception_label(registration_error),
                )

            if self._engine is not engine:
                return False
            # Detect capabilities from engine flags
            self._is_quantized_model = getattr(self._engine, "_is_quantized_model", False)
            self._supports_streaming = bool(self._is_quantized_model)

            # Utilities
            from tldw_Server_API.app.core.TTS.streaming_audio_writer import AudioNormalizer
            self.audio_normalizer = AudioNormalizer()

            self._status = ProviderStatus.AVAILABLE
            logger.info(
                f"NeuTTS initialized (streaming={'yes' if self._supports_streaming else 'no'})"
            )
            return True

        except ImportError as e:
            logger.error(
                "NeuTTS import error; exception_type={}",
                _safe_exception_label(e),
            )
            raise TTSModelLoadError(
                "NeuTTS dependencies missing",
                provider=self.provider_name,
                details={
                    "error": str(e),
                    "suggestion": "Install: neucodec>=0.0.4, librosa, phonemizer, transformers; optional llama-cpp-python for GGUF",
                },
            ) from e
        except Exception as e:
            logger.error(
                "NeuTTS initialization failed; exception_type={}",
                _safe_exception_label(e),
            )
            raise TTSModelLoadError(
                "Failed to initialize NeuTTS",
                provider=self.provider_name,
                details={"error": str(e)},
            ) from e

    def _load_engine(self) -> Any:
        """Import the vendored NeuTTS engine and load its model; blocks, so it runs on a worker thread."""
        # Lazy import of vendored engine to avoid global import failures
        from tldw_Server_API.app.core.TTS.vendors.neuttsair.neutts import NeuTTSAir

        return NeuTTSAir(
            backbone_repo=self.backbone_repo,
            backbone_device=self.backbone_device,
            codec_repo=self.codec_repo,
            codec_device=self.codec_device,
            # Respect auto_download toggle from provider config (default True)
            auto_download=parse_bool(self.config.get("auto_download", True), default=True),
        )

    async def encode_stored_reference(self, audio_path: Path) -> list[int]:
        """Encode a stored voice on the same worker lock used by synthesis."""
        engine = self._engine
        if engine is None:
            raise TTSProviderNotConfiguredError("NeuTTS not initialized", provider=self.provider_name)

        def encode() -> list[int]:
            codes = engine.encode_reference(str(audio_path))
            if hasattr(codes, "tolist"):
                codes = codes.tolist()
            if not isinstance(codes, (list, tuple)):
                raise TTSGenerationError("NeuTTS encoder returned invalid ref_codes", provider=self.provider_name)
            return [int(code) for code in codes]

        ref_codes: list[int] = await self._engine_call(encode)
        return ref_codes

    async def get_capabilities(self) -> TTSCapabilities:
        return TTSCapabilities(
            provider_name="NeuTTS",
            supported_languages={"en", "en-us", "en-gb"},
            supported_voices=[],  # voice is driven by reference cloning
            supported_formats={
                AudioFormat.MP3,
                AudioFormat.WAV,
                AudioFormat.OPUS,
                AudioFormat.FLAC,
                AudioFormat.PCM,
            },
            max_text_length=1000,
            supports_streaming=self._supports_streaming,
            supports_voice_cloning=True,
            supports_emotion_control=False,
            supports_speech_rate=True,
            supports_pitch_control=False,
            supports_volume_control=False,
            supports_ssml=False,
            supports_phonemes=True,
            supports_multi_speaker=False,
            supports_background_audio=False,
            latency_ms=400 if self._supports_streaming else 3500,
            sample_rate=self.sample_rate,
            default_format=AudioFormat.WAV,
        )

    async def generate(self, request: TTSRequest) -> TTSResponse:
        if not await self.ensure_initialized():
            raise TTSProviderNotConfiguredError(
                "NeuTTS not initialized",
                provider=self.provider_name,
            )

        # Validate request
        try:
            validate_tts_request(request, provider="neutts")
        except Exception as e:
            logger.error(
                "NeuTTS request validation failed; exception_type={}",
                _safe_exception_label(e),
            )
            raise

        if request.stream:
            if not self._supports_streaming:
                raise TTSGenerationError(
                    "NeuTTS streaming requires a GGUF backbone (llama-cpp)",
                    provider=self.provider_name,
                )
            if request.format == AudioFormat.WAV:
                raise TTSValidationError(
                    "NeuTTS streaming does not support WAV output. Use PCM/MP3/OPUS or disable streaming.",
                    provider=self.provider_name,
                    details={"format": request.format.value},
                )
            return TTSResponse(
                audio_stream=self._stream_with_engine(request, self._engine),
                format=request.format,
                sample_rate=self.sample_rate,
                text_processed=request.text,
                provider=self.provider_name,
                model=self.backbone_repo,
            )

        # Resolve reference inputs
        ref_text = None
        extras = request.extra_params or {}
        # Accept `reference_text` or `ref_text` in extra_params
        ref_text = (
            extras.get("reference_text")
            or extras.get("ref_text")
            or extras.get("voice_reference_text")
        )

        # Optionally override engine repos/devices per request
        self._maybe_override_engine(extras)

        # Ref codes may be provided directly (list of ints)
        ref_codes = extras.get("ref_codes")
        if ref_codes is not None and not isinstance(ref_codes, (list, tuple)):
            raise TTSValidationError(
                "ref_codes must be a list of integers",
                details={"type": type(ref_codes).__name__},
            )

        # If ref codes not provided, use voice_reference audio to encode
        engine = self._engine
        if engine is None:
            raise TTSGenerationError("NeuTTS engine is not loaded", provider=self.provider_name)
        try:
            if ref_codes is None:
                if not request.voice_reference:
                    raise TTSValidationError(
                        "NeuTTS requires voice_reference audio or pre-encoded ref_codes",
                        details={"hint": "pass base64 voice_reference or extra_params.ref_codes"},
                    )
                ref_codes = await self._engine_call(self._encode_reference, engine.encode_reference, request.voice_reference)

            if not ref_text or not isinstance(ref_text, str) or not ref_text.strip():
                raise TTSValidationError(
                    "NeuTTS requires reference_text corresponding to the reference audio",
                    details={"param": "extra_params.reference_text"},
                )

            # Generate waveform
            logger.info("NeuTTS: generating waveform")
            wav = await self._engine_call(engine.infer, request.text, ref_codes, ref_text)
            # Normalize to int16
            from tldw_Server_API.app.core.TTS.streaming_audio_writer import AudioNormalizer
            normalizer = self.audio_normalizer or AudioNormalizer()
            audio_i16 = normalizer.normalize(wav, target_dtype=np.int16)

            # Convert to requested format (single shot)
            audio_bytes = await self.convert_audio_format(
                audio_i16, target_format=request.format, sample_rate=self.sample_rate
            )
            return TTSResponse(
                audio_data=audio_bytes,
                format=request.format,
                sample_rate=self.sample_rate,
                text_processed=request.text,
                provider=self.provider_name,
                model=self.backbone_repo,
            )
        except TTSValidationError:
            raise
        except Exception as e:
            logger.error(
                "NeuTTS generation error; exception_type={}",
                _safe_exception_label(e),
            )
            raise TTSGenerationError(
                "NeuTTS generation failed",
                provider=self.provider_name,
                details={"error": str(e)},
            ) from e

    async def generate_stream(self, request: TTSRequest) -> AsyncGenerator[bytes, None]:
        if not await self.ensure_initialized():
            raise TTSProviderNotConfiguredError(
                "NeuTTS not initialized",
                provider=self.provider_name,
            )
        if not self._supports_streaming:
            raise TTSGenerationError(
                "NeuTTS streaming requires a GGUF backbone (llama-cpp)",
                provider=self.provider_name,
            )
        if request.format == AudioFormat.WAV:
            raise TTSValidationError(
                "NeuTTS streaming does not support WAV output. Use PCM/MP3/OPUS or disable streaming.",
                provider=self.provider_name,
                details={"format": request.format.value},
            )

        # Validate request
        try:
            validate_tts_request(request, provider="neutts")
        except Exception as e:
            logger.error(
                "NeuTTS request validation failed; exception_type={}",
                _safe_exception_label(e),
            )
            raise

        async with aclosing(self._stream_with_engine(request, self._engine)) as stream:
            async for chunk in stream:
                yield chunk

    async def _stream_with_engine(self, request: TTSRequest, engine: Any) -> AsyncGenerator[bytes, None]:
        """Keep the selected engine even if the stream is first consumed after a reload."""
        # Resolve reference inputs
        extras = request.extra_params or {}
        ref_text = (
            extras.get("reference_text")
            or extras.get("ref_text")
            or extras.get("voice_reference_text")
        )
        ref_codes = extras.get("ref_codes")

        try:
            if ref_codes is None:
                if not request.voice_reference:
                    raise TTSValidationError(
                        "NeuTTS streaming requires voice_reference audio or pre-encoded ref_codes",
                        details={"hint": "pass base64 voice_reference or extra_params.ref_codes"},
                    )
                ref_codes = await self._engine_call(self._encode_reference, engine.encode_reference, request.voice_reference)

            if not ref_text or not isinstance(ref_text, str) or not ref_text.strip():
                raise TTSValidationError(
                    "NeuTTS requires reference_text corresponding to the reference audio",
                    details={"param": "extra_params.reference_text"},
                )

            # Set up streaming writer for target format
            from tldw_Server_API.app.core.TTS.streaming_audio_writer import AudioNormalizer, StreamingAudioWriter
            from tldw_Server_API.app.core.TTS.waveform_streamer import stream_audio_chunks
            writer = StreamingAudioWriter(
                format=request.format.value,
                sample_rate=self.sample_rate,
                channels=1,
            )
            normalizer = self.audio_normalizer or AudioNormalizer()
            chunk_idx = 0
            try:
                chunks = None
                done = object()

                def next_chunk():
                    nonlocal chunks
                    if chunks is None:
                        chunks = engine.infer_stream(request.text, ref_codes, ref_text)
                    return next(chunks, done)

                def close_chunks():
                    close = getattr(chunks, "close", None)
                    if close is not None:
                        close()

                async with hold_tts_engine(self._engine_lock, close=close_chunks) as run:
                    while True:
                        chunk = await run(next_chunk)
                        if chunk is done:
                            break
                        if chunk is None or len(chunk) == 0:
                            continue
                        chunk_idx += 1
                        normalized = normalizer.normalize(chunk, target_dtype=np.int16)
                        async for encoded in stream_audio_chunks(writer, normalized):
                            yield encoded
                # Finalize
                async for final_bytes in stream_audio_chunks(writer, finalize=True):
                    yield final_bytes
                logger.info(f"NeuTTS streamed {chunk_idx} chunks")
            finally:
                writer.close()

        except TTSValidationError:
            raise
        except Exception as e:
            logger.error(
                "NeuTTS streaming error; exception_type={}",
                _safe_exception_label(e),
            )
            raise TTSGenerationError(
                "NeuTTS streaming failed",
                provider=self.provider_name,
                details={"error": str(e)},
            ) from e

    @staticmethod
    def _encode_reference(encode: Callable[[str], Any], audio: bytes) -> Any:
        """Keep the reference on disk until the native worker finishes reading it."""
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "reference.wav"
            path.write_bytes(audio)
            return encode(str(path))

    async def _engine_call(self, func: Callable[..., Any], *args: Any) -> Any:
        """Run one engine call on a worker thread, holding the engine lock until it returns."""
        async with hold_tts_engine(self._engine_lock) as run:
            return await run(func, *args)

    def _maybe_override_engine(self, extras: dict[str, Any]):
        """Allow per-request override of model repos/devices via extra_params."""
        # No hot-reload to different repos; only accept if same repos to avoid reinit
        bb = extras.get("backbone_repo")
        cr = extras.get("codec_repo")
        if (bb and bb != self.backbone_repo) or (cr and cr != self.codec_repo):
            logger.warning(
                "NeuTTS per-request repo override ignored (engine already initialized)."
            )
        # Device overrides are safe to ignore at runtime; could be used in future
