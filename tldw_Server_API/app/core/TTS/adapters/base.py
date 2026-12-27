# base.py
# Description: Base adapter classes and interfaces for TTS providers
#
# Imports
import asyncio
import inspect
import weakref
from abc import ABC, abstractmethod
from collections.abc import AsyncGenerator, Awaitable, Callable
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Optional, cast

#
# Third-party Imports
import numpy as np
from loguru import logger

#
# Local Imports
#
#######################################################################################################################
#
# Enums and Data Classes

_TTS_REQUEST_UNSET = object()

class AudioFormat(Enum):
    """Supported audio output formats"""
    MP3 = "mp3"
    WAV = "wav"
    OPUS = "opus"
    FLAC = "flac"
    AAC = "aac"
    PCM = "pcm"
    OGG = "ogg"
    WEBM = "webm"
    ULAW = "ulaw"  # μ-law encoding used by telephony systems

class ProviderStatus(Enum):
    """Provider availability status"""
    AVAILABLE = "available"
    INITIALIZING = "initializing"
    EVICTED = "evicted"
    ERROR = "error"
    DISABLED = "disabled"
    NOT_CONFIGURED = "not_configured"

@dataclass
class VoiceInfo:
    """Information about an available voice"""
    id: str
    name: str
    gender: Optional[str] = None
    language: str = "en"
    accent: Optional[str] = None
    age: Optional[str] = None
    description: Optional[str] = None
    preview_url: Optional[str] = None
    styles: list[str] = field(default_factory=list)
    use_case: list[str] = field(default_factory=list)

@dataclass
class TTSCapabilities:
    """Capabilities of a TTS provider"""
    provider_name: str
    supported_languages: set[str]
    supported_voices: list[VoiceInfo]
    supported_formats: set[AudioFormat]
    max_text_length: int
    supports_streaming: bool
    supports_voice_cloning: bool = False
    supports_emotion_control: bool = False
    supports_speech_rate: bool = True
    supports_pitch_control: bool = False
    supports_volume_control: bool = False
    supports_ssml: bool = False
    supports_phonemes: bool = False
    supports_multi_speaker: bool = False
    supports_background_audio: bool = False
    latency_ms: Optional[int] = None  # Average latency in milliseconds
    sample_rate: int = 24000
    default_format: AudioFormat = AudioFormat.MP3
    metadata: dict[str, Any] = field(default_factory=dict)

# Backward-compatibility for tests expecting VoiceSettings
@dataclass
class VoiceSettings:
    """Voice settings and metadata (adapter-agnostic).

    Supports both simple metadata (id/name) and provider-specific tuning
    such as ElevenLabs' voice settings.
    """
    # Optional metadata
    id: Optional[str] = None
    name: Optional[str] = None
    language: str = "en"
    gender: Optional[str] = None
    # Style can be numeric intensity for some providers
    style: Optional[float] = None
    # ElevenLabs tuning fields (optional)
    stability: Optional[float] = None
    similarity_boost: Optional[float] = None
    use_speaker_boost: Optional[bool] = None

@dataclass
class TTSRequest:
    """Unified TTS request format"""
    text: str
    voice: Optional[str] = cast(Optional[str], _TTS_REQUEST_UNSET)
    language: Optional[str] = cast(Optional[str], _TTS_REQUEST_UNSET)
    format: AudioFormat = cast(AudioFormat, _TTS_REQUEST_UNSET)
    target_sample_rate: Optional[int] = cast(Optional[int], _TTS_REQUEST_UNSET)
    speed: float = cast(float, _TTS_REQUEST_UNSET)
    pitch: float = 1.0
    volume: float = 1.0
    emotion: Optional[str] = None
    emotion_intensity: float = 1.0
    style: Optional[str] = None
    voice_reference: Optional[bytes] = None  # For voice cloning
    ssml: bool = False
    stream: bool = True
    # Optional provider/model hints for adapter selection
    provider: Optional[str] = None
    model: Optional[str] = None
    # Multi-speaker dialogue support
    speakers: Optional[dict[str, str]] = None  # Speaker ID to voice mapping

    # Advanced generation parameters (especially for VibeVoice)
    seed: Optional[int] = None  # For reproducible generation
    cfg_scale: Optional[float] = None  # 1.0-2.0, controls generation guidance
    diffusion_steps: Optional[int] = None  # 5-100, quality vs speed
    temperature: Optional[float] = None  # 0.1-2.0, sampling randomness
    top_p: Optional[float] = None  # 0.1-1.0, nucleus sampling
    attention_type: Optional[str] = None  # auto, sdpa, flash_attention_2, eager

    # Structured voice settings (e.g., ElevenLabs)
    voice_settings: Optional[VoiceSettings] = None
    # Additional provider-specific parameters
    extra_params: dict[str, Any] = cast(dict[str, Any], _TTS_REQUEST_UNSET)
    # Additive request aliases/state kept last to preserve positional compatibility.
    lang_code: Optional[str] = cast(Optional[str], _TTS_REQUEST_UNSET)
    supplied_fields: Optional[frozenset[str]] = None
    supplied_field_values: Optional[dict[str, Any]] = None
    backend: Optional[str] = None
    allow_fallback: bool = True

    def local_audio_extra(self, key: str) -> Any:
        """Use validated bytes only for the matching input. Keep wire extras unchanged."""
        value = (self.extra_params or {}).get(key)
        source = value.get("data_b64") if isinstance(value, dict) else value
        cached = self._decoded_audio_extras.get(key)
        if cached is not None and cached[0] is source:
            return cached[1]
        return value

    def __post_init__(self):
        # Request-local state, excluded from dataclass construction and serialization.
        self._decoded_audio_extras: dict[str, tuple[str, bytes]] = {}
        if self.supplied_fields is None:
            supplied_fields: set[str] = set()
            for name in (
                "voice",
                "speed",
                "language",
                "lang_code",
                "target_sample_rate",
                "format",
                "extra_params",
            ):
                if getattr(self, name) is not _TTS_REQUEST_UNSET:
                    supplied_fields.add(name)
        else:
            supplied_fields = set(self.supplied_fields)
        if self.voice is _TTS_REQUEST_UNSET:
            self.voice = None
        if self.speed is _TTS_REQUEST_UNSET:
            self.speed = 1.0
        if self.language is _TTS_REQUEST_UNSET:
            self.language = "en"
        if self.lang_code is _TTS_REQUEST_UNSET:
            self.lang_code = None
        if self.format is _TTS_REQUEST_UNSET:
            self.format = AudioFormat.MP3
        if self.target_sample_rate is _TTS_REQUEST_UNSET:
            self.target_sample_rate = None
        if self.extra_params is _TTS_REQUEST_UNSET:
            self.extra_params = {}
        self.supplied_fields = frozenset(supplied_fields)
        if self.supplied_field_values is None:
            self.supplied_field_values = {
                name: getattr(self, name)
                for name in (
                    "voice",
                    "speed",
                    "language",
                    "lang_code",
                    "target_sample_rate",
                    "format",
                    "extra_params",
                )
                if name in supplied_fields
            }
        else:
            self.supplied_field_values = {
                name: value
                for name, value in dict(self.supplied_field_values).items()
                if name in supplied_fields
            }

        # Clamp speed into a broadly accepted range
        try:
            self._original_speed = self.speed
            if self.speed is not None:
                # Project-wide contract (see tests): 0.25 <= speed <= 4.0
                if self.speed < 0.25:
                    self.speed = 0.25
                elif self.speed > 4.0:
                    self.speed = 4.0
        except Exception as speed_validation_error:
            logger.debug(
                "Voice settings speed normalization failed; exception_type={}",
                type(speed_validation_error).__name__,
            )
        try:
            self._original_pitch = self.pitch
        except Exception:
            self._original_pitch = None
        try:
            self._original_volume = self.volume
        except Exception:
            self._original_volume = None
        # Normalize provider routing hints while preserving exact model IDs.
        try:
            if isinstance(self.provider, str):
                self.provider = self.provider.lower()
        except Exception as casing_error:
            logger.debug(
                "TTS provider lowercase normalization failed; exception_type={}",
                type(casing_error).__name__,
            )
        # If voice_settings arrives as a plain dict (from round-trip), coerce to VoiceSettings
        try:
            if isinstance(self.voice_settings, dict):
                self.voice_settings = VoiceSettings(**self.voice_settings)
        except Exception as settings_coercion_error:
            # If coercion fails, leave as-is; validation layer may catch it later
            logger.debug(
                "Voice settings coercion from dict failed; exception_type={}",
                type(settings_coercion_error).__name__,
            )

    def dict(self) -> dict[str, Any]:
        """Return a dictionary representation (compat with tests)."""
        from dataclasses import asdict
        return asdict(self)

@dataclass
class TTSResponse:
    """Response from TTS generation"""
    # Support both legacy 'audio_data' and newer 'audio_content' naming.
    audio_data: Optional[bytes] = None
    audio_content: Optional[bytes] = None
    audio_stream: Optional[AsyncGenerator[bytes, None]] = None
    format: AudioFormat = AudioFormat.MP3
    sample_rate: int = 24000
    channels: int = 1
    # Support both 'duration' and 'duration_seconds' naming
    duration: Optional[float] = None
    duration_seconds: Optional[float] = None
    text_processed: Optional[str] = None
    voice_used: Optional[str] = None
    provider: Optional[str] = None
    model: Optional[str] = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self):
        # Keep audio_data and audio_content in sync for compatibility
        if self.audio_content is None and self.audio_data is not None:
            self.audio_content = self.audio_data
        elif self.audio_data is None and self.audio_content is not None:
            self.audio_data = self.audio_content
        # Keep duration aliases in sync
        if self.duration_seconds is None and self.duration is not None:
            self.duration_seconds = self.duration
        elif self.duration is None and self.duration_seconds is not None:
            self.duration = self.duration_seconds

    def dict(self) -> dict[str, Any]:
        from dataclasses import asdict
        return asdict(self)


class TTSAdapter(ABC):
    """
    Abstract base class for TTS provider adapters.
    All TTS providers must implement this interface.
    """
    # Adapters can opt out of service-level chunking if they handle it internally.
    handles_text_chunking: bool = False

    def __init__(self, config: Optional[dict[str, Any]] = None):
        """
        Initialize the adapter with configuration.

        Args:
            config: Provider-specific configuration dictionary
        """
        self.config = config or {}
        self._status = ProviderStatus.NOT_CONFIGURED
        self._capabilities: Optional[TTSCapabilities] = None
        self._initialized = False
        self._init_lock = asyncio.Lock()
        self._managed_model_registrations: dict[
            tuple[str, Optional[str]],
            tuple[Callable[[], Any], Optional[Callable[[], Any]], Optional[Callable[[], Any]]],
        ] = {}

    @property
    def status(self) -> ProviderStatus:
        """Get current provider status"""
        return self._status

    @property
    def capabilities(self) -> Optional[TTSCapabilities]:
        """Get provider capabilities"""
        return self._capabilities

    @property
    def provider_name(self) -> str:
        """Get provider name"""
        return self.__class__.__name__.replace('Adapter', '')

    @property
    def provider_key(self) -> str:
        """Get canonical provider key for config/metrics/validation."""
        provider_key = getattr(self, "PROVIDER_KEY", None)
        if isinstance(provider_key, str) and provider_key.strip():
            return provider_key.strip().lower()
        name = self.provider_name
        if isinstance(name, str) and name:
            return name.lower()
        return self.__class__.__name__.lower()

    @abstractmethod
    async def initialize(self) -> bool:
        """
        Initialize the TTS provider (load models, connect to API, etc).

        Returns:
            bool: True if initialization successful, False otherwise
        """
        pass

    @abstractmethod
    async def generate(self, request: TTSRequest) -> TTSResponse:
        """
        Generate speech from text.

        Args:
            request: TTSRequest object with generation parameters

        Returns:
            TTSResponse object with audio data or stream
        """
        pass

    @abstractmethod
    async def get_capabilities(self) -> TTSCapabilities:
        """
        Get the capabilities of this provider.

        Returns:
            TTSCapabilities object describing what this provider supports
        """
        pass

    async def validate_request(self, request: TTSRequest) -> tuple[bool, Optional[str]]:
        """
        Validate if the request can be handled by this provider.

        Args:
            request: TTSRequest to validate

        Returns:
            Tuple of (is_valid, error_message)
        """
        if not self._initialized:
            return False, f"{self.provider_name} not initialized"

        if not self._capabilities:
            return False, f"{self.provider_name} capabilities not available"

        # Check text length
        if len(request.text) > self._capabilities.max_text_length:
            return False, f"Text exceeds maximum length of {self._capabilities.max_text_length}"

        # Check format support
        if request.format not in self._capabilities.supported_formats:
            return False, f"Format {request.format.value} not supported"

        # Check language support
        if request.language and request.language not in self._capabilities.supported_languages:
            return False, f"Language {request.language} not supported"

        # Check streaming support
        if request.stream and not self._capabilities.supports_streaming:
            return False, "Streaming not supported"

        # Check voice cloning
        if request.voice_reference and not self._capabilities.supports_voice_cloning:
            return False, "Voice cloning not supported"

        # Check emotion control
        if request.emotion and not self._capabilities.supports_emotion_control:
            return False, "Emotion control not supported"

        return True, None

    async def ensure_initialized(self) -> bool:
        """
        Ensure the provider is initialized (thread-safe).

        Returns:
            bool: True if initialized successfully
        """
        if self._initialized:
            return True

        async with self._init_lock:
            if self._initialized:
                return True

            try:
                self._status = ProviderStatus.INITIALIZING
                success = await self.initialize()
                if success:
                    self._capabilities = await self.get_capabilities()
                    self._status = ProviderStatus.AVAILABLE
                    self._initialized = True
                elif self._status is not ProviderStatus.EVICTED:
                    self._status = ProviderStatus.ERROR
                return success
            except Exception as e:
                logger.error(
                    f"{self.provider_name} initialization failed; "
                    f"exception_type={type(e).__name__}"
                )
                self._status = ProviderStatus.ERROR
                return False

    async def convert_audio_format(
        self,
        audio_data: np.ndarray,
        target_format: AudioFormat,
        sample_rate: int = 24000
    ) -> bytes:
        """
        Convert audio between formats.

        Args:
            audio_data: Audio data as numpy array
            target_format: Target audio format
            sample_rate: Sample rate of the audio

        Returns:
            Converted audio as bytes
        """
        # This will use the existing StreamingAudioWriter
        from tldw_Server_API.app.core.TTS.streaming_audio_writer import AudioNormalizer, StreamingAudioWriter

        normalizer = AudioNormalizer()
        writer = StreamingAudioWriter(
            format=target_format.value,
            sample_rate=sample_rate,
            channels=1
        )

        try:
            # Normalize to int16 if needed
            if audio_data.dtype != np.int16:
                audio_data = normalizer.normalize(audio_data, target_dtype=np.int16)

            # Write and finalize
            chunk_bytes = writer.write_chunk(audio_data) or b""
            final_bytes = writer.write_chunk(finalize=True) or b""

            if target_format == AudioFormat.PCM:
                # PCM returns raw payload during the initial write
                return chunk_bytes

            return chunk_bytes + final_bytes
        finally:
            writer.close()

    @staticmethod
    def _weak_identity_token(obj: Any) -> Optional[Callable[[], Any]]:
        """Return a non-owning reference resolver for obj when Python supports weakrefs."""
        if obj is None:
            return None
        if inspect.ismethod(obj):
            return weakref.WeakMethod(obj)
        try:
            return weakref.ref(obj)
        except TypeError:
            return None

    async def _register_managed_model(
        self,
        resource_manager: Any,
        *,
        provider: str,
        model_instance: Any,
        cleanup_callback: Optional[Callable] = None,
        model_key: Optional[str] = None,
        metadata: Optional[dict[str, Any]] = None,
    ) -> None:
        """Register a loaded model with the resource manager and track it for release on close."""
        register_kwargs: dict[str, Any] = {
            "provider": provider,
            "model_instance": model_instance,
            "cleanup_callback": cleanup_callback,
            "model_key": model_key,
        }
        if metadata is not None:
            register_kwargs["metadata"] = metadata
        register_result = resource_manager.register_model(**register_kwargs)
        if asyncio.iscoroutine(register_result):
            await register_result
        rm_ref = self._weak_identity_token(resource_manager)
        if rm_ref is None:
            def rm_ref():
                return resource_manager
        self._managed_model_registrations[(provider, model_key)] = (
            rm_ref,
            self._weak_identity_token(model_instance),
            self._weak_identity_token(cleanup_callback),
        )

    async def _register_loaded_slot(self, manager: Any, slot: str, model_key: str) -> bool:
        """Register a single-engine adapter, rolling back interrupted publication."""
        engine = getattr(self, slot)
        provider = self.provider_name.lower()
        release = self._model_slot_cleanup(slot, self._release_evicted_model)
        registered = False
        try:
            await self._register_managed_model(
                manager, provider=provider, model_instance=engine,
                cleanup_callback=release, model_key=model_key,
            )
            registered = getattr(self, slot) is engine
            return registered
        finally:
            if not registered:
                # Eviction may already have detached this engine. The callback
                # checks identity before releasing its related resources.
                await release()
                await self._unregister_managed_model(provider, model_key, model_instance=engine)

    async def _unregister_managed_model(
        self,
        provider: str,
        model_key: Optional[str] = None,
        *,
        model_instance: Any = None,
    ) -> None:
        """Detach one tracked model registration from its resource manager without running eviction."""
        tracked = self._managed_model_registrations.pop((provider, model_key), None)
        resource_manager = tracked[0]() if tracked is not None else None
        if resource_manager is None:
            from ..tts_resource_manager import get_existing_resource_manager

            resource_manager = get_existing_resource_manager()
        if resource_manager is None:
            return
        model_obj = model_instance
        cb_obj = None
        if tracked is not None:
            _, model_ref, cb_ref = tracked
            if model_obj is None and model_ref is not None:
                model_obj = model_ref()
            if cb_ref is not None:
                cb_obj = cb_ref()
            if (
                model_instance is None
                and model_obj is None
                and cb_obj is None
                and (model_ref is not None or cb_ref is not None)
            ):
                return
        unregister_key = getattr(resource_manager, "unregister_model_key", None)
        if callable(unregister_key):
            result = unregister_key(
                provider,
                model_key,
                model_instance=model_obj,
                cleanup_callback=cb_obj,
                run_cleanup=False,
            )
            if inspect.isawaitable(result):
                await result

    async def _unregister_managed_models(self) -> None:
        """Detach all model cache entries owned by this adapter instance."""
        for provider, model_key in list(self._managed_model_registrations):
            await self._unregister_managed_model(provider, model_key)

    async def close(self):
        """Clean up resources"""
        try:
            # Perform adapter-specific cleanup
            await self._cleanup_resources()
            self._initialized = False
            self._status = ProviderStatus.DISABLED
            logger.info(f"{self.provider_name} adapter closed")
        except Exception as e:
            logger.error(
                f"Error closing {self.provider_name} adapter; "
                f"exception_type={type(e).__name__}"
            )
        finally:
            try:
                await self._unregister_managed_models()
            except Exception as e:
                logger.error(
                    f"Error unregistering {self.provider_name} models; "
                    f"exception_type={type(e).__name__}"
                )

    async def _release_evicted_model(self) -> None:
        """Release an evicted model's resources while keeping the adapter reloadable."""
        try:
            await self._cleanup_resources()
            self._initialized = False
            self._status = ProviderStatus.EVICTED
            logger.info(f"{self.provider_name} adapter model evicted")
        except Exception as e:
            self._initialized = False
            self._status = ProviderStatus.EVICTED
            logger.error(
                f"Error releasing evicted {self.provider_name} model; "
                f"exception_type={type(e).__name__}"
            )

    def _model_slot_cleanup(
        self, attribute: str, release_related: Optional[Callable] = None,
    ) -> Callable[[], Awaitable[None]]:
        """Release this registration only while the adapter still owns that exact model."""
        model = getattr(self, attribute)
        model_ref = self._weak_identity_token(model)
        model_strong = None if model_ref is not None else model
        del model

        async def release() -> None:
            expected = model_ref() if model_ref is not None else model_strong
            if expected is None or getattr(self, attribute) is not expected:
                return
            setattr(self, attribute, None)
            if release_related is not None:
                result = release_related()
                if inspect.isawaitable(result):
                    await result

        return release

    async def _cleanup_resources(self):  # noqa: B027
        """Override this method for adapter-specific cleanup"""
        pass

    def map_voice(self, voice_id: str) -> str:
        """
        Map a generic voice ID to provider-specific voice.

        Args:
            voice_id: Generic voice identifier

        Returns:
            Provider-specific voice identifier
        """
        # Default implementation returns the same ID
        # Subclasses can override for custom mapping
        return voice_id

    def preprocess_text(self, text: str, **kwargs) -> str:
        """
        Preprocess text before sending to TTS engine.

        Args:
            text: Input text
            **kwargs: Additional preprocessing options

        Returns:
            Preprocessed text
        """
        # Default implementation does minimal preprocessing
        # Subclasses can override for provider-specific needs
        return text.strip()

    def parse_dialogue(self, text: str) -> list[tuple[str, str]]:
        """
        Parse multi-speaker dialogue from text.

        Args:
            text: Text potentially containing speaker markers

        Returns:
            List of (speaker, text) tuples
        """
        # Simple implementation for dialogue parsing
        # Format: "Speaker1: Hello there! Speaker2: Hi!"
        import re

        pattern = r'([A-Za-z0-9]+):\s*([^:]+?)(?=(?:[A-Za-z0-9]+:|$))'
        matches = re.findall(pattern, text)
        # Strip whitespace from dialogue text
        matches = [(speaker, dialogue.strip()) for speaker, dialogue in matches]

        if matches:
            return matches
        else:
            return [("default", text)]

    async def stream_audio(
        self,
        audio_chunks: AsyncGenerator[bytes, None]
    ) -> AsyncGenerator[bytes, None]:
        """
        Stream audio chunks with any necessary processing.

        Args:
            audio_chunks: Async generator of audio chunks

        Yields:
            Processed audio chunks
        """
        async for chunk in audio_chunks:
            if chunk:
                yield chunk

#
# End of base.py
#######################################################################################################################
