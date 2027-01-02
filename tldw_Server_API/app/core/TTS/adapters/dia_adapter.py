# dia_adapter.py
# Description: Dia TTS adapter implementation for ultra-realistic dialogue generation
#
# Imports
import importlib
import io
import os
import re
from collections.abc import AsyncGenerator
from typing import Any, Optional

import numpy as np

#
# Third-party Imports
from loguru import logger

from ...testing import env_flag_enabled, is_test_context
from ..tts_exceptions import (
    TTSAudioProcessingError,
    TTSGPUError,
    TTSInvalidInputError,
    TTSInvalidVoiceReferenceError,
    TTSModelLoadError,
    TTSProviderInitializationError,
    TTSProviderNotConfiguredError,
)
from ..tts_resource_manager import get_resource_manager
from ..tts_validation import validate_tts_request
from ..utils import parse_bool, run_tts_blocking_call

#
# Local Imports
from .base import AudioFormat, ProviderStatus, TTSAdapter, TTSCapabilities, TTSRequest, TTSResponse, VoiceInfo

#
#######################################################################################################################
#
# Dia TTS Adapter Implementation

torch: Any | None = None
_TORCH_IMPORT_ERROR: Exception | None = None
_TORCH_IMPORT_ATTEMPTED: bool = False


def _get_torch(*, allow_import: bool) -> Any | None:
    global torch, _TORCH_IMPORT_ERROR, _TORCH_IMPORT_ATTEMPTED

    if torch is not None:
        return torch
    if _TORCH_IMPORT_ERROR is not None:
        return None
    if not allow_import:
        return None
    if _TORCH_IMPORT_ATTEMPTED:
        return None

    _TORCH_IMPORT_ATTEMPTED = True
    try:
        torch = importlib.import_module("torch")
        _TORCH_IMPORT_ERROR = None
    except Exception as exc:
        _TORCH_IMPORT_ERROR = exc
        torch = None
    return torch


def _torch_cuda_available(*, allow_import: bool = False) -> bool:
    torch_mod = _get_torch(allow_import=allow_import and not (is_test_context() or env_flag_enabled("MINIMAL_TEST_APP")))
    if torch_mod is None:
        return False
    try:
        return bool(torch_mod.cuda.is_available())
    except Exception:
        return False


def _torch_mps_available(*, allow_import: bool = False) -> bool:
    torch_mod = _get_torch(allow_import=allow_import and not (is_test_context() or env_flag_enabled("MINIMAL_TEST_APP")))
    if torch_mod is None:
        return False
    try:
        return bool(hasattr(torch_mod.backends, "mps") and torch_mod.backends.mps.is_available())
    except Exception:
        return False


def _safe_exception_label(exc: BaseException | None) -> str:
    if exc is None:
        return "unknown"
    return type(exc).__name__


class DiaAdapter(TTSAdapter):
    """Adapter for Dia TTS model (dialogue generation specialist)"""

    # Dia special tags for nonverbal audio
    NONVERBAL_TAGS = {
        "(laughs)", "(coughs)", "(gasps)", "(sighs)", "(clears throat)",
        "(sniffles)", "(yawns)", "(groans)", "(whispers)", "(shouts)",
        "(mumbles)", "(stutters)", "(pauses)", "(hesitates)", "(breathes)"
    }

    # Default speaker voices (Dia generates dynamic voices)
    DEFAULT_SPEAKERS = {
        "speaker1": VoiceInfo(
            id="speaker1",
            name="Speaker 1",
            gender="neutral",
            description="Primary dialogue speaker"
        ),
        "speaker2": VoiceInfo(
            id="speaker2",
            name="Speaker 2",
            gender="neutral",
            description="Secondary dialogue speaker"
        ),
        "speaker3": VoiceInfo(
            id="speaker3",
            name="Speaker 3",
            gender="neutral",
            description="Tertiary dialogue speaker"
        ),
        "narrator": VoiceInfo(
            id="narrator",
            name="Narrator",
            gender="neutral",
            description="Narration voice"
        )
    }
    # Expose presets alias for tests and UI parity
    VOICE_PRESETS = DEFAULT_SPEAKERS

    def __init__(self, config: Optional[dict[str, Any]] = None):
        super().__init__(config)

        # Model configuration
        self.model_path = self.config.get("dia_model_path", "nari-labs/Dia-1.6B-0626")
        self.model_revision = self.config.get("dia_model_revision") or os.getenv("DIA_MODEL_REVISION")
        # Device selection: prefer explicit; fallback to CUDA if available else CPU
        preferred = self.config.get("dia_device")
        if preferred:
            pref = str(preferred).lower()
            if pref == "cuda":
                self.device = "cuda" if _torch_cuda_available(allow_import=True) else "cpu"
            elif pref == "cpu":
                self.device = "cpu"
            elif pref == "mps":
                self.device = "mps" if _torch_mps_available(allow_import=True) else ("cuda" if _torch_cuda_available(allow_import=True) else "cpu")
            else:
                self.device = "cuda" if _torch_cuda_available(allow_import=True) else "cpu"
        else:
            self.device = "cuda" if _torch_cuda_available(allow_import=True) else "cpu"

        # Auto-download toggle: config override > env overrides > default True
        cfg_auto = self.config.get("dia_auto_download")
        env_auto = os.getenv("DIA_AUTO_DOWNLOAD") or os.getenv("TTS_AUTO_DOWNLOAD")
        self.auto_download = parse_bool(cfg_auto, default=parse_bool(env_auto, default=True))

        # The processor's codec owns the rate once loaded.
        self.sample_rate = 44100

        # Model instances
        self.model: Any | None = None
        self.processor: Any | None = None

        # Dialogue processing
        self.auto_detect_speakers = self.config.get("dia_auto_detect_speakers", True)
        self.max_speakers = self.config.get("dia_max_speakers", 5)

        # Performance settings
        self.use_safetensors = self.config.get("dia_use_safetensors", True)
        self.use_bf16 = self.config.get("dia_use_bf16", True) and self.device == "cuda"

    async def initialize(self) -> bool:
        """Initialize the Dia TTS model"""
        if _get_torch(allow_import=True) is None:
            logger.warning(
                f"{self.provider_name}: torch unavailable; disabling provider. "
                f"exception_type={_safe_exception_label(_TORCH_IMPORT_ERROR)}"
            )
            self._status = ProviderStatus.NOT_CONFIGURED
            return False
        try:
            logger.info(f"{self.provider_name}: Loading Dia TTS model (1.6B parameters)...")

            # Get resource manager for memory monitoring
            resource_manager = await get_resource_manager()

            # Load model and processor (callable for testing patching)
            await self._load_dia_model()

            # Register model with resource manager
            engine = self.model
            if engine:
                await self._register_managed_model(
                    resource_manager,
                    provider=self.provider_name.lower(),
                    model_instance=engine,
                    cleanup_callback=self._model_slot_cleanup("model", self._release_evicted_model),
                    model_key=str(self.model_path),
                )
                if self.model is not engine:
                    return False

            logger.info(
                f"{self.provider_name}: Initialized successfully "
                f"(Device: {self.device}, BF16: {self.use_bf16})"
            )
            self._status = ProviderStatus.AVAILABLE
            return True

        except TTSModelLoadError:
            raise
        except RuntimeError as e:
            if "CUDA" in str(e) or "GPU" in str(e):
                raise TTSGPUError(
                    f"GPU error initializing {self.provider_name}",
                    provider=self.provider_name,
                    details={"error": str(e), "device": self.device}
                ) from e
            raise
        except Exception as e:
            logger.error(
                f"{self.provider_name}: Initialization failed; "
                f"exception_type={_safe_exception_label(e)}"
            )
            self._status = ProviderStatus.ERROR
            raise TTSProviderInitializationError(
                f"Failed to initialize {self.provider_name}",
                provider=self.provider_name,
                details={"error": str(e), "model_path": self.model_path}
            ) from e

    async def _load_dia_model(self) -> bool:
        """Load Dia processor and model. Split out for easier testing/mocking."""
        try:
            from transformers import AutoProcessor, DiaForConditionalGeneration
        except ImportError as e:
            logger.error(f"{self.provider_name}: transformers library not installed")
            self._status = ProviderStatus.NOT_CONFIGURED
            raise TTSModelLoadError(
                "Failed to import required dependencies",
                provider=self.provider_name,
                details={"error": str(e), "suggestion": "pip install transformers torch"}
            ) from e

        # Load processor
        logger.info(f"{self.provider_name}: Loading processor from {self.model_path}")
        processor_kwargs: dict[str, Any] = {"local_files_only": (not self.auto_download)}
        if self.model_revision:
            processor_kwargs["revision"] = self.model_revision
        self.processor = AutoProcessor.from_pretrained(
            self.model_path,
            **processor_kwargs,
        )  # nosec B615

        if self.processor is None or not self._has_decoder():
            raise TTSModelLoadError("Dia requires a working audio decoder", provider=self.provider_name)
        codec_config = getattr(self.processor.audio_tokenizer, "config", None)
        rate = getattr(codec_config, "sampling_rate", None)
        if not isinstance(rate, int) or rate <= 1:
            raise TTSModelLoadError("Invalid Dia codec sample rate", provider=self.provider_name)
        self.sample_rate = rate

        # Load model with appropriate dtype
        logger.info(f"{self.provider_name}: Loading model from {self.model_path}")
        model_kwargs: dict[str, Any] = {"use_safetensors": self.use_safetensors}
        if self.model_revision:
            model_kwargs["revision"] = self.model_revision
        torch_mod = _get_torch(allow_import=True)
        if torch_mod is None:
            raise TTSModelLoadError(
                "Failed to import required dependencies",
                provider=self.provider_name,
                details={"error": str(_TORCH_IMPORT_ERROR), "suggestion": "pip install torch"},
            )
        if self.use_bf16:
            model_kwargs["torch_dtype"] = torch_mod.bfloat16

        model: Any = DiaForConditionalGeneration.from_pretrained(
            self.model_path,
            local_files_only=(not self.auto_download),
            **model_kwargs,
        )  # nosec B615
        model = model.to(self.device)
        model.eval()
        self.model = model
        return True

    def _has_decoder(self) -> bool:
        """The processor must handle the delay pattern and own a working DAC."""
        codec = getattr(self.processor, "audio_tokenizer", None)
        return callable(getattr(self.processor, "batch_decode", None)) and callable(getattr(codec, "decode", None))

    def _supports_prompt(self) -> bool:
        """Prompt encoding and prefix exclusion are both required for cloning."""
        codec = getattr(self.processor, "audio_tokenizer", None)
        return (
            self._has_decoder()
            and callable(getattr(codec, "encode", None))
            and callable(getattr(self.processor, "get_audio_prompt_len", None))
            and getattr(getattr(self.processor, "feature_extractor", None), "sampling_rate", None) == self.sample_rate
        )

    async def get_capabilities(self) -> TTSCapabilities:
        """Get Dia TTS capabilities"""
        return TTSCapabilities(
            provider_name="Dia",
            supported_languages={"en"},  # Currently English only
            supported_voices=list(self.DEFAULT_SPEAKERS.values()),
            supported_formats={
                AudioFormat.WAV,
                AudioFormat.MP3,
                AudioFormat.OPUS,
                AudioFormat.FLAC,
                AudioFormat.PCM
            },
            max_text_length=30000,
            supports_streaming=True,
            supports_voice_cloning=self.processor is None or self._supports_prompt(),
            supports_emotion_control=False,  # Emotion through nonverbal tags
            supports_speech_rate=True,
            supports_pitch_control=False,
            supports_volume_control=False,
            supports_ssml=False,
            supports_phonemes=False,
            supports_multi_speaker=True,  # Core feature - multi-speaker dialogue
            supports_background_audio=False,
            latency_ms=500 if self.device == "cuda" else 3000,
            sample_rate=self.sample_rate,
            default_format=AudioFormat.WAV
        )

    async def generate(self, request: TTSRequest) -> TTSResponse:
        """Generate speech using Dia TTS"""
        if not await self.ensure_initialized():
            raise TTSProviderNotConfiguredError(
                f"{self.provider_name} not initialized",
                provider=self.provider_name
            )

        # Validate request using new validation system
        try:
            validate_tts_request(request, provider=self.provider_key)
        except Exception as e:
            logger.error(
                f"{self.provider_name} request validation failed; "
                f"exception_type={_safe_exception_label(e)}"
            )
            raise

        if not self._has_decoder():
            raise TTSProviderNotConfiguredError("Dia audio decoder unavailable", provider=self.provider_name)
        if request.voice_reference is not None:
            if not request.voice_reference or not self._supports_prompt():
                raise TTSInvalidVoiceReferenceError(
                    "Dia requires nonempty reference audio and a processor with prompt support",
                    provider=self.provider_name,
                )
            try:
                import soundfile as _sf  # noqa: F401 - fail fast before accepting a streaming response
            except ImportError as exc:
                raise TTSProviderNotConfiguredError(
                    "Dia reference audio requires the soundfile package",
                    provider=self.provider_name,
                ) from exc

        # Validate generation parameters before accepting a streaming response.
        self._build_generation_kwargs(request)

        # Process text for dialogue
        dialogue_parts = self._process_dialogue(request.text, request.speakers, default_voice=request.voice)

        logger.info(
            f"{self.provider_name}: Generating dialogue with {len(dialogue_parts)} parts, "
            f"format={request.format.value}"
        )

        codec_rate = self.sample_rate
        output_rate = self._output_sample_rate(request.format, codec_rate)
        if output_rate != codec_rate:
            try:
                from scipy.signal import resample_poly as _rp  # noqa: F401 - fail fast before accepting a stream
            except ImportError as exc:
                raise TTSProviderNotConfiguredError(
                    "Dia Opus output resampling requires scipy",
                    provider=self.provider_name,
                ) from exc
        try:
            if request.stream:
                # Return streaming response
                return TTSResponse(
                    audio_stream=self._stream_audio_dia(
                        dialogue_parts, request,
                    ),
                    format=request.format,
                    sample_rate=output_rate,
                    channels=1,
                    provider=self.provider_name,
                    voice_used=request.voice,
                    metadata={"dialogue_parts": len(dialogue_parts)}
                )
            else:
                # Generate complete audio
                audio_data = await self._generate_complete_dia(dialogue_parts, request)
                return TTSResponse(
                    audio_data=audio_data,
                    format=request.format,
                    sample_rate=output_rate,
                    channels=1,
                    provider=self.provider_name,
                    voice_used=request.voice,
                    metadata={"dialogue_parts": len(dialogue_parts)}
                )

        except Exception as e:
            logger.error(
                f"{self.provider_name} generation error; "
                f"exception_type={_safe_exception_label(e)}"
            )
            raise

    @staticmethod
    def _output_sample_rate(fmt: AudioFormat, codec_rate: int) -> int:
        """Select an encoder-compatible output rate (libopus forbids 44.1 kHz)."""
        if fmt == AudioFormat.OPUS and codec_rate not in (8000, 12000, 16000, 24000, 48000):
            return 48000
        return codec_rate

    def _stream_audio_dia(
        self,
        dialogue_parts: list[dict[str, Any]],
        request: TTSRequest,
    ) -> AsyncGenerator[bytes, None]:
        """Capture the active model and codec before the first stream read."""
        return self._stream_from_model(dialogue_parts, request, self.model, self.processor, self.sample_rate)

    async def _stream_from_model(
        self,
        dialogue_parts: list[dict[str, Any]],
        request: TTSRequest,
        model: Any,
        processor: Any,
        sample_rate: int,
    ) -> AsyncGenerator[bytes, None]:
        """Use one model, decoder and sample rate throughout generation."""
        if model is None or processor is None:
            raise ValueError("Dia model not initialized")

        # Import StreamingAudioWriter for format conversion
        from tldw_Server_API.app.core.TTS.streaming_audio_writer import AudioNormalizer, StreamingAudioWriter
        from tldw_Server_API.app.core.TTS.waveform_streamer import stream_audio_chunks

        output_rate = self._output_sample_rate(request.format, sample_rate)
        normalizer = AudioNormalizer()
        writer = StreamingAudioWriter(
            format=request.format.value,
            sample_rate=output_rate,
            channels=1
        )

        try:
            input_text = self._format_dia_input(dialogue_parts, request)
            audio_array = await run_tts_blocking_call(
                self._synthesize, input_text, request, model, processor, sample_rate
            )

            # Process audio in chunks for streaming
            chunk_size = int(output_rate * 0.5)  # 0.5 second chunks
            for i in range(0, len(audio_array), chunk_size):
                chunk = audio_array[i:i + chunk_size]

                if len(chunk) > 0:
                    # Normalize to int16
                    normalized_chunk = normalizer.normalize(chunk, target_dtype=np.int16)

                    # Encode to target format
                    async for encoded_bytes in stream_audio_chunks(writer, normalized_chunk):
                        yield encoded_bytes

            # Finalize stream
            async for final_bytes in stream_audio_chunks(writer, finalize=True):
                yield final_bytes

            logger.info(f"{self.provider_name}: Successfully generated dialogue audio")

        except Exception as e:
            logger.error(
                f"{self.provider_name} streaming error; "
                f"exception_type={_safe_exception_label(e)}"
            )
            raise
        finally:
            writer.close()

    async def _generate_complete_dia(
        self,
        dialogue_parts: list[dict[str, Any]],
        request: TTSRequest
    ) -> bytes:
        """Generate complete audio from Dia"""
        # bytearray, not bytes: b"" += chunk reallocates and full-copies every
        # iteration, so draining a long stream is O(N*K). Measured 1032x slower at
        # 8000 chunks (~1.1s of pure memcpy on the event loop thread).
        all_audio = bytearray()
        async for chunk in self._stream_audio_dia(dialogue_parts, request):
            all_audio += chunk
        return bytes(all_audio)

    def _process_dialogue(
        self,
        text: str,
        speakers: Optional[dict[str, str]] = None,
        default_voice: Optional[str] = None,
    ) -> list[dict[str, Any]]:
        """
        Process text into dialogue parts with speaker assignments.
        Returns list of dicts with speaker, text, and any nonverbal cues.
        """
        parts = []

        # Check if text already has speaker markers
        if self._has_speaker_markers(text):
            # Parse existing dialogue format
            dialogue_pieces = self.parse_dialogue(text)
            for speaker, content in dialogue_pieces:
                # Extract nonverbal cues
                content, nonverbal = self._extract_nonverbal(content)
                parts.append({
                    "speaker": speaker,
                    "text": content.strip(),
                    "nonverbal": nonverbal,
                    "voice": speakers.get(speaker, speaker) if speakers else speaker
                })
        else:
            default_speaker = self.map_voice(default_voice) if default_voice else "speaker1"
            # Treat as single speaker or auto-detect
            if self.auto_detect_speakers and not text.lstrip().startswith(("[S1]", "[S2]")):
                # Quotation marks only imply speaker changes in untagged dialogue.
                segments = self._split_on_quotes(text)
                if len(segments) == 1 and default_voice:
                    segment, nonverbal = self._extract_nonverbal(segments[0])
                    parts.append({
                        "speaker": default_speaker,
                        "text": segment.strip(),
                        "nonverbal": nonverbal,
                        "voice": speakers.get(default_speaker, default_speaker) if speakers else default_speaker
                    })
                else:
                    for i, segment in enumerate(segments):
                        if segment.strip():
                            speaker = f"speaker{(i % self.max_speakers) + 1}"
                            segment, nonverbal = self._extract_nonverbal(segment)
                            parts.append({
                                "speaker": speaker,
                                "text": segment.strip(),
                                "nonverbal": nonverbal,
                                "voice": speakers.get(speaker, speaker) if speakers else speaker
                            })
            else:
                # Single speaker
                text, nonverbal = self._extract_nonverbal(text)
                parts.append({
                    "speaker": default_speaker,
                    "text": text.strip(),
                    "nonverbal": nonverbal,
                    "voice": speakers.get(default_speaker, default_speaker) if speakers else default_speaker
                })

        return parts

    def _has_speaker_markers(self, text: str) -> bool:
        """Check if text has speaker markers like 'Name:'"""
        pattern = r'^[A-Za-z0-9]+:\s*'
        return bool(re.search(pattern, text, re.MULTILINE))

    def _split_on_quotes(self, text: str) -> list[str]:
        """Split text on quotation marks for dialogue detection"""
        # Split on quotes but keep the quotes
        parts = re.split(r'(["\'].*?["\'])', text)
        return [p for p in parts if p.strip()]

    def _extract_nonverbal(self, text: str) -> tuple[str, list[str]]:
        """Extract nonverbal cues from text"""
        nonverbal = []
        for tag in self.NONVERBAL_TAGS:
            if tag in text:
                nonverbal.append(tag)
                # Keep the tags in the text for Dia to process
        return text, nonverbal

    def _format_dia_input(
        self,
        dialogue_parts: list[dict[str, Any]],
        request: TTSRequest
    ) -> str:
        """
        Format input for Dia model.
        Dia expects specific formatting for multi-speaker dialogue.
        """
        formatted_parts = []

        for part in dialogue_parts:
            voice = part["voice"]
            text = part["text"]

            # Add nonverbal cues
            for cue in part.get('nonverbal', []):
                if cue not in text:
                    text += f" {cue}"

            # Preserve preformatted dialogue and custom speaker labels. The
            # tokenizer recognizes [S1] and [S2] as special speaker tokens.
            if text.startswith(("[S1]", "[S2]")):
                formatted_parts.append(text)
            elif voice.lower() in ("speaker1", "speaker2", "s1", "s2"):
                formatted_parts.append(f"[S{voice[-1]}] {text}")
            else:
                formatted_parts.append(f"[{voice}]: {text}")

        # Join all parts
        full_text = "\n".join(formatted_parts)

        # Add speed modifier if needed
        if request.speed != 1.0:
            full_text = f"<speed:{request.speed}>{full_text}</speed>"

        if request.voice_reference:
            extras = request.extra_params if isinstance(request.extra_params, dict) else {}
            transcript = extras.get("voice_reference_text") or extras.get("reference_text") or extras.get("ref_text")
            if isinstance(transcript, str) and transcript.strip():
                full_text = f"{transcript.strip()} {full_text}"

        return full_text

    def _build_generation_kwargs(self, request: TTSRequest) -> dict[str, Any]:
        """Validate and normalize Dia generation kwargs before stream acceptance."""
        extras = request.extra_params if isinstance(request.extra_params, dict) else {}
        raw_max = extras.get("max_new_tokens")
        if raw_max is None:
            max_new_tokens = 2000
        elif isinstance(raw_max, bool):
            raise TTSInvalidInputError("max_new_tokens must be a positive integer", provider=self.provider_name)
        else:
            try:
                max_new_tokens = int(raw_max)
            except (TypeError, ValueError) as exc:
                raise TTSInvalidInputError(
                    "max_new_tokens must be a positive integer", provider=self.provider_name
                ) from exc
        if max_new_tokens <= 0:
            raise TTSInvalidInputError("max_new_tokens must be a positive integer", provider=self.provider_name)

        raw_top_p = extras.get("top_p")
        if raw_top_p is None:
            top_p = 0.95
        elif isinstance(raw_top_p, bool):
            raise TTSInvalidInputError("top_p must be a float in (0, 1]", provider=self.provider_name)
        else:
            try:
                top_p = float(raw_top_p)
            except (TypeError, ValueError) as exc:
                raise TTSInvalidInputError("top_p must be a float in (0, 1]", provider=self.provider_name) from exc
        if not np.isfinite(top_p) or not (0.0 < top_p <= 1.0):
            raise TTSInvalidInputError("top_p must be a float in (0, 1]", provider=self.provider_name)

        gen_kwargs: dict[str, Any] = {
            "max_new_tokens": max_new_tokens,
            "do_sample": True,
            "top_p": top_p,
        }
        raw_temp = extras.get("temperature")
        if raw_temp is not None:
            if isinstance(raw_temp, bool):
                raise TTSInvalidInputError("temperature must be a positive float", provider=self.provider_name)
            try:
                temperature = float(raw_temp)
            except (TypeError, ValueError) as exc:
                raise TTSInvalidInputError("temperature must be a positive float", provider=self.provider_name) from exc
            if not np.isfinite(temperature) or temperature <= 0.0:
                raise TTSInvalidInputError("temperature must be a positive float", provider=self.provider_name)
            gen_kwargs["temperature"] = temperature

        raw_min = extras.get("min_new_tokens")
        if raw_min is not None:
            if isinstance(raw_min, bool):
                raise TTSInvalidInputError(
                    "min_new_tokens must be a non-negative integer", provider=self.provider_name
                )
            try:
                min_new_tokens = int(raw_min)
            except (TypeError, ValueError) as exc:
                raise TTSInvalidInputError(
                    "min_new_tokens must be a non-negative integer", provider=self.provider_name
                ) from exc
            if min_new_tokens < 0 or min_new_tokens > max_new_tokens:
                raise TTSInvalidInputError(
                    "min_new_tokens must be between 0 and max_new_tokens", provider=self.provider_name
                )
            gen_kwargs["min_new_tokens"] = min_new_tokens

        return gen_kwargs

    def _read_prompt(self, data: bytes, sample_rate: int) -> np.ndarray:
        """Decode a bounded mono or stereo prompt at the codec's native rate."""
        try:
            import soundfile as sf
        except ImportError as exc:
            raise TTSProviderNotConfiguredError(
                "Dia reference audio requires the soundfile package", provider=self.provider_name
            ) from exc

        try:
            with sf.SoundFile(io.BytesIO(data)) as source:
                rate = source.samplerate
                # Dia has about 35 seconds of context for prompt and generation.
                if source.channels not in (1, 2) or not 0 < rate <= 192000 or not 0 < len(source) <= rate * 30:
                    raise ValueError("Invalid Dia prompt dimensions")
                samples: np.ndarray = source.read(dtype="float32", always_2d=True).mean(axis=1)
            if not samples.size or not np.isfinite(samples).all():
                raise ValueError("Invalid Dia prompt samples")
        except (ValueError, RuntimeError, OSError) as exc:
            raise TTSInvalidVoiceReferenceError(
                "Dia requires readable mono or stereo reference audio up to 30 seconds", provider=self.provider_name
            ) from exc

        if rate != sample_rate:
            try:
                from scipy.signal import resample_poly
            except ImportError as exc:
                raise TTSProviderNotConfiguredError(
                    "Dia reference audio resampling requires scipy", provider=self.provider_name
                ) from exc

            samples = resample_poly(samples, sample_rate, rate)
        return samples

    def _synthesize(
        self, text: str, request: TTSRequest, model: Any, processor: Any, sample_rate: int
    ) -> np.ndarray:
        """Keep prompt processing, inference and waveform decoding off the event loop."""
        torch_mod = _get_torch(allow_import=True)
        if torch_mod is None:
            raise TTSProviderNotConfiguredError("Dia generation requires torch", provider=self.provider_name)

        gen_kwargs = self._build_generation_kwargs(request)

        prompt = {}
        if request.voice_reference is not None:
            prompt = {"audio": self._read_prompt(request.voice_reference, sample_rate), "sampling_rate": sample_rate}

        with torch_mod.no_grad():
            inputs = processor(text=text, return_tensors="pt", padding=True, **prompt).to(self.device)
            prompt_len = None
            if prompt:
                # A mask alone can report a valid length without conditioning the model.
                codes = inputs.get("decoder_input_ids")
                mask = inputs.get("decoder_attention_mask")
                shape = getattr(codes, "shape", ())
                if mask is not None and shape and all(shape):
                    prompt_len = processor.get_audio_prompt_len(mask)
                if not isinstance(prompt_len, int) or prompt_len <= 1:
                    raise TTSInvalidVoiceReferenceError("Dia failed to encode reference audio", provider=self.provider_name)
            if request.seed is not None:
                torch_mod.manual_seed(request.seed)
            outputs = model.generate(**inputs, **gen_kwargs)
            audio = self._decode_dia_output(processor, outputs, prompt_len)
            output_rate = self._output_sample_rate(request.format, sample_rate)
            if output_rate != sample_rate:
                try:
                    from scipy.signal import resample_poly
                except ImportError as exc:
                    raise TTSProviderNotConfiguredError(
                        "Dia Opus output resampling requires scipy", provider=self.provider_name
                    ) from exc
                audio = np.asarray(resample_poly(audio, output_rate, sample_rate), dtype=np.float32)
            return audio

    def _decode_dia_output(self, processor: Any, tokens: Any, prompt_len: int | None) -> np.ndarray:
        """Undo codebook delays and decode only newly generated audio."""
        kwargs = {"audio_prompt_len": prompt_len} if prompt_len is not None else {}
        decoded = processor.batch_decode(tokens, **kwargs)
        if not isinstance(decoded, (list, tuple)) or len(decoded) != 1:
            raise TTSAudioProcessingError("Expected one decoded Dia waveform", provider=self.provider_name)
        waveform = decoded[0]
        if hasattr(waveform, "detach"):
            waveform = waveform.detach().cpu().float().numpy()
        audio = np.asarray(waveform)
        if audio.ndim != 1 or not audio.size or audio.dtype.kind != "f" or not np.isfinite(audio).all():
            raise TTSAudioProcessingError("Invalid decoded Dia waveform", provider=self.provider_name)
        return audio.astype(np.float32, copy=False)

    def map_voice(self, voice_id: str) -> str:
        """Map generic voice ID to Dia speaker"""
        if voice_id in self.DEFAULT_SPEAKERS:
            return voice_id

        # Map common names to speakers
        voice_mappings = {
            "s1": "speaker1",
            "s2": "speaker2",
            "alice": "speaker1",
            "bob": "speaker2",
            "charlie": "speaker3",
            "narrator": "narrator",
            "main": "speaker1",
            "secondary": "speaker2"
        }

        return voice_mappings.get(voice_id.lower(), "speaker1")

    async def _cleanup_resources(self):
        """Clean up Dia model resources"""
        self.model = None
        self.processor = None

        # Clear GPU cache if CUDA is available
        torch_mod = _get_torch(allow_import=False)
        if _torch_cuda_available(allow_import=False) and torch_mod is not None:
            torch_mod.cuda.empty_cache()

#
# End of dia_adapter.py
#######################################################################################################################
