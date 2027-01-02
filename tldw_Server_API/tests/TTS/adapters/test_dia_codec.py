"""Exercise the Dia processor boundary without downloading model weights."""

import io
import sys
import threading
import wave
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from tldw_Server_API.app.core.TTS.adapters import dia_adapter
from tldw_Server_API.app.core.TTS.adapters.base import AudioFormat, TTSRequest
from tldw_Server_API.app.core.TTS.tts_exceptions import (
    TTSAudioProcessingError,
    TTSInvalidInputError,
    TTSInvalidVoiceReferenceError,
    TTSModelLoadError,
    TTSProviderNotConfiguredError,
)

pytestmark = [pytest.mark.unit, pytest.mark.asyncio]


class Inputs(dict):
    """Minimal stand-in for a Transformers BatchFeature on CPU."""

    def to(self, device):
        return self


class Processor:
    """Preserve the batch dimension and make codec output depend on every token."""

    def __init__(self):
        self.audio_tokenizer = SimpleNamespace(
            config=SimpleNamespace(sampling_rate=44100), encode=Mock(), decode=Mock()
        )
        self.feature_extractor = SimpleNamespace(sampling_rate=44100)
        self.tokenizer = SimpleNamespace(eos_token_id=None)
        self.prompt_lengths = []
        self.prompt_rates = []
        self.output_shapes = []
        self.texts = []
        self.threads = []

    def __call__(self, *, text, return_tensors, padding, audio=None, sampling_rate=None):
        self.threads.append(threading.get_ident())
        self.texts.append(text)
        if audio is None:
            return Inputs(decoder_input_ids=None, decoder_attention_mask=[1])
        self.prompt_rates.append(sampling_rate)
        return Inputs(decoder_input_ids=audio.copy(), decoder_attention_mask=[1, 1, 1])

    def get_audio_prompt_len(self, decoder_attention_mask):
        return len(decoder_attention_mask)

    def batch_decode(self, outputs, audio_prompt_len=None):
        self.threads.append(threading.get_ident())
        self.prompt_lengths.append(audio_prompt_len)
        self.output_shapes.append(outputs.shape)
        return [np.repeat(outputs[0].flatten().astype(np.float32) / 8, 8000)]


@pytest.fixture
def runtime(monkeypatch):
    """Both model loaders exist so the old implementation reaches generation."""
    processor = Processor()
    model = Mock()
    model.to.return_value = model
    model.generate.return_value = np.array([[[1, 3], [2, 4]]])
    loader = Mock()
    loader.from_pretrained.return_value = model
    modules = SimpleNamespace(
        AutoProcessor=SimpleNamespace(from_pretrained=Mock(return_value=processor)),
        DiaForConditionalGeneration=loader,
        AutoModelForCausalLM=Mock(from_pretrained=Mock(return_value=model)),
    )
    monkeypatch.setitem(sys.modules, "transformers", modules)
    # Other suites can install torch.Tensor = object during collection. SciPy
    # then treats NumPy samples as tensors when resampling reference audio.
    torch_stub = SimpleNamespace(Tensor=type("Tensor", (), {}), no_grad=nullcontext, manual_seed=Mock())
    monkeypatch.setitem(sys.modules, "torch", torch_stub)
    monkeypatch.setattr(dia_adapter, "torch", torch_stub)
    adapter = dia_adapter.DiaAdapter({"dia_device": "cpu", "dia_auto_download": False, "dia_sample_rate": 24000})
    return adapter, processor, model, loader


async def initialized(runtime):
    """Load the fake processor and model through the adapter's real loader."""
    adapter, processor, model, _ = runtime
    await adapter._load_dia_model()
    adapter._initialized = True
    return adapter, processor, model


@pytest.mark.parametrize("stream", [True, False])
@pytest.mark.parametrize("format_", [AudioFormat.WAV, AudioFormat.PCM])
async def test_waveform_uses_the_generated_codebooks(runtime, stream, format_):
    adapter, processor, model = await initialized(runtime)
    for tokens in ([1, 3, 2, 4], [4, 2, 3, 1]):
        model.generate.return_value = np.array(tokens).reshape(1, 2, 2)
        request = TTSRequest(
            text="Speaker1: Hello! Speaker2: Hi!", voice="speaker1", format=format_, stream=stream, seed=7
        )
        response = await adapter.generate(request)
        if stream:
            chunks = [chunk async for chunk in response.audio_stream]
            if format_ == AudioFormat.PCM:
                # The half-second block of 22,050 samples crosses the 16,384-sample writer limit.
                assert [len(chunk) for chunk in chunks] == [32768, 11332, 19900]
            data = b"".join(chunks)
        else:
            data = response.audio_data
        if format_ == AudioFormat.WAV:
            with wave.open(io.BytesIO(data), "rb") as wav:
                assert wav.getframerate() == 44100
                data = wav.readframes(wav.getnframes())
        expected = np.repeat(np.array(tokens) / 8 * 32767, 8000).astype("<i2")
        np.testing.assert_array_equal(np.frombuffer(data, dtype="<i2"), expected)
        assert response.sample_rate == (await adapter.get_capabilities()).sample_rate == 44100
        assert response.metadata["dialogue_parts"] == 2
        assert response.voice_used == "speaker1"
        assert processor.texts[-1] == "[S1] Hello!\n[S2] Hi!"
        assert "seed" not in model.generate.call_args.kwargs
        assert "pad_token_id" not in model.generate.call_args.kwargs
    assert processor.output_shapes == [(1, 2, 2), (1, 2, 2)]
    assert processor.prompt_lengths == [None, None]
    assert threading.get_ident() not in processor.threads


@pytest.mark.parametrize("revision", [None, "pinned"])
async def test_load_uses_conditional_model_offline(runtime, revision):
    adapter, _, _, loader = runtime
    adapter.model_revision = revision
    await initialized(runtime)
    loader.from_pretrained.assert_called_once()
    assert loader.from_pretrained.call_args.args == ("nari-labs/Dia-1.6B-0626",)
    options = loader.from_pretrained.call_args.kwargs
    assert options["local_files_only"] is True
    if revision is None:
        assert "revision" not in options
    else:
        assert options["revision"] == revision


@pytest.mark.parametrize("missing", ["batch_decode", "decode", "sample_rate"])
async def test_missing_decoder_or_invalid_rate_prevents_loading(runtime, missing):
    adapter, processor, _, loader = runtime
    if missing == "batch_decode":
        processor.batch_decode = None
    elif missing == "decode":
        processor.audio_tokenizer.decode = None
    else:
        processor.audio_tokenizer.config.sampling_rate = 0
    with pytest.raises(TTSModelLoadError):
        await adapter._load_dia_model()
    loader.from_pretrained.assert_not_called()


@pytest.mark.parametrize("stream", [True, False])
async def test_decoder_loss_rejected_before_response(runtime, stream):
    adapter, processor, model = await initialized(runtime)
    processor.batch_decode = None
    with pytest.raises(TTSProviderNotConfiguredError):
        await adapter.generate(TTSRequest(text="Hello", stream=stream, format=AudioFormat.WAV))
    model.generate.assert_not_called()


@pytest.mark.parametrize("bad", [[], [np.array([])], [np.array([np.nan])], [np.ones((2, 3))], ["text"]])
async def test_non_waveform_results_are_failures(runtime, bad):
    adapter, processor, _ = await initialized(runtime)
    processor.batch_decode = Mock(return_value=bad)
    with pytest.raises(TTSAudioProcessingError):
        await adapter.generate(TTSRequest(text="Hello", stream=False, format=AudioFormat.WAV))


def reference(tone):
    """Encode two channels at half the codec rate."""
    data = io.BytesIO()
    with wave.open(data, "wb") as wav:
        wav.setparams((2, 2, 22050, 0, "NONE", "NONE"))
        left = np.sin(2 * np.pi * tone * np.arange(2205) / 22050)
        wav.writeframes((np.stack([left, np.zeros_like(left)], axis=1) * 16384).astype("<i2").tobytes())
    return data.getvalue()


async def test_reference_changes_generation_and_is_excluded_from_output(runtime):
    adapter, processor, model = await initialized(runtime)
    assert (await adapter.get_capabilities()).supports_voice_cloning
    for tone in (200, 400):
        await adapter.generate(
            TTSRequest(
                text="[S2] Hello",
                voice_reference=reference(tone),
                extra_params={"voice_reference_text": "[S1] Greetings."},
                format=AudioFormat.WAV,
                stream=False,
            )
        )
        audio = model.generate.call_args.kwargs["decoder_input_ids"]
        assert audio.shape == (4410,)
        expected = np.sin(2 * np.pi * tone * np.arange(4410) / 44100) / 4
        np.testing.assert_allclose(audio, expected, atol=0.005)
        assert processor.texts[-1] == "[S1] Greetings. [S2] Hello"
    assert processor.prompt_rates == [44100, 44100]
    assert processor.prompt_lengths == [3, 3]


@pytest.mark.parametrize("missing", ["encode", "prompt_len"])
async def test_unsupported_reference_is_explicit_but_plain_text_still_works(runtime, missing):
    adapter, processor, model = await initialized(runtime)
    if missing == "encode":
        processor.audio_tokenizer.encode = None
    else:
        processor.get_audio_prompt_len = None
    assert not (await adapter.get_capabilities()).supports_voice_cloning
    with pytest.raises(TTSInvalidVoiceReferenceError):
        await adapter.generate(TTSRequest(text="Hello", voice_reference=reference(200), format=AudioFormat.WAV))
    model.generate.assert_not_called()
    response = await adapter.generate(TTSRequest(text="Hello", format=AudioFormat.WAV, stream=False))
    assert response.audio_data
    assert processor.texts == ["[S1] Hello"]


@pytest.mark.parametrize("invalid", [b"", b"RIFFinvalid audio"])
async def test_bad_reference_never_falls_back_to_unconditioned_speech(runtime, invalid):
    adapter, _, model = await initialized(runtime)
    with pytest.raises(TTSInvalidVoiceReferenceError):
        await adapter.generate(TTSRequest(text="Hello", voice_reference=invalid, format=AudioFormat.WAV, stream=False))
    model.generate.assert_not_called()


async def test_nondefault_codec_rate_and_custom_speaker_label(runtime):
    adapter, processor, _, _ = runtime
    processor.audio_tokenizer.config.sampling_rate = 32000
    await initialized(runtime)
    response = await adapter.generate(
        TTSRequest(text="Alice: Hello", speakers={"Alice": "Narrator"}, format=AudioFormat.WAV, stream=False)
    )
    assert processor.texts == ["[Narrator]: Hello"]
    assert response.sample_rate == (await adapter.get_capabilities()).sample_rate == 32000
    with wave.open(io.BytesIO(response.audio_data), "rb") as wav:
        assert wav.getframerate() == 32000


async def test_missing_codec_metadata_gives_load_error(runtime):
    adapter, processor, _, _ = runtime
    del processor.audio_tokenizer.config
    with pytest.raises(TTSModelLoadError, match="sample rate"):
        await adapter._load_dia_model()


async def test_decode_only_processor_does_not_require_prompt_keywords(runtime):
    adapter, processor, _ = await initialized(runtime)
    processor.get_audio_prompt_len = None
    processor.batch_decode = lambda outputs: [np.ones(100, dtype=np.float32)]
    response = await adapter.generate(TTSRequest(text="Hello", format=AudioFormat.PCM, stream=False))
    assert len(response.audio_data) == 200


async def test_missing_encoded_prefix_cannot_return_the_prompt(runtime):
    adapter, processor, model = await initialized(runtime)
    processor.get_audio_prompt_len = Mock(return_value=None)
    with pytest.raises(TTSInvalidVoiceReferenceError, match="encode reference"):
        await adapter.generate(
            TTSRequest(text="Hello", voice_reference=reference(200), format=AudioFormat.WAV, stream=False)
        )
    model.generate.assert_not_called()


async def test_decode_uses_the_processor_that_encoded_the_request(runtime):
    """Releasing the adapter during generation must not swap out its decoder."""
    adapter, processor, model = await initialized(runtime)
    tokens = model.generate.return_value

    def release_during_generation(**kwargs):
        adapter.processor = None
        adapter.model = None
        return tokens

    model.generate.side_effect = release_during_generation
    request = TTSRequest(text="Speaker1: Hello!", voice="speaker1", format=AudioFormat.PCM, stream=False)
    response = await adapter.generate(request)
    audio = np.frombuffer(response.audio_data, dtype="<i2")
    assert audio.size == tokens.size * 8000
    assert processor.output_shapes == [tokens.shape]


@pytest.mark.parametrize("with_reference", [False, True])
async def test_native_speaker_tags_survive_quoted_text(runtime, with_reference):
    adapter, processor, _ = await initialized(runtime)
    text = """[S2] I'm here, aren't I? [S1] She said "yes"."""
    request = TTSRequest(
        text=text, voice_reference=reference(200) if with_reference else None, format=AudioFormat.PCM, stream=False
    )
    await adapter.generate(request)
    assert processor.texts == [text]


@pytest.mark.parametrize(
    "encoded",
    [
        Inputs(decoder_input_ids=None, decoder_attention_mask=[1, 1, 1]),
        Inputs(decoder_input_ids=np.empty((1, 0, 9)), decoder_attention_mask=[1, 1, 1]),
        Inputs(decoder_input_ids=np.ones((1, 3, 9))),
    ],
)
async def test_incomplete_conditioning_is_rejected_before_generation(runtime, monkeypatch, encoded):
    adapter, _, model = await initialized(runtime)
    monkeypatch.setattr(Processor, "__call__", lambda self, **kwargs: encoded)
    request = TTSRequest(text="[S1] Hello", voice_reference=reference(200), format=AudioFormat.PCM, stream=False)
    with pytest.raises(TTSInvalidVoiceReferenceError):
        await adapter.generate(request)
    model.generate.assert_not_called()


async def test_pending_stream_retains_original_codec_and_model(runtime):
    """Replacing the adapter before first read must not change a pending request."""
    adapter, processor, model = await initialized(runtime)
    request = TTSRequest(text="Hello!", format=AudioFormat.WAV, stream=True)
    result = await adapter.generate(request)
    replacement = Mock()
    replacement.generate.return_value = np.array([[[2, 2], [2, 2]]])
    adapter.processor, adapter.model = Processor(), replacement
    adapter.sample_rate = 24000
    data = b"".join([chunk async for chunk in result.audio_stream])
    with wave.open(io.BytesIO(data), "rb") as wav:
        assert wav.getframerate() == result.sample_rate == 44100
    model.generate.assert_called_once()
    replacement.generate.assert_not_called()
    assert processor.output_shapes == [(1, 2, 2)]
    assert adapter.processor.output_shapes == []
    assert processor.threads and threading.get_ident() not in processor.threads


@pytest.mark.parametrize(("fmt", "expected_rate"), [(AudioFormat.FLAC, 44100), (AudioFormat.OPUS, 48000)])
async def test_advertised_flac_and_opus_formats_pass_validation(runtime, fmt, expected_rate):
    adapter, _, _ = await initialized(runtime)
    capabilities = await adapter.get_capabilities()
    assert fmt in capabilities.supported_formats
    response = await adapter.generate(TTSRequest(text="Hello", format=fmt, stream=False))
    assert response.format == fmt
    assert response.sample_rate == expected_rate
    assert response.audio_data


@pytest.mark.parametrize(
    "extra_params",
    [
        {"max_new_tokens": "bad"},
        {"max_new_tokens": 0},
        {"max_new_tokens": True},
        {"top_p": 1.5},
        {"temperature": 0.0},
        {"min_new_tokens": -1},
        {"max_new_tokens": 10, "min_new_tokens": 11},
    ],
)
async def test_invalid_extra_params_rejected_before_streaming(runtime, extra_params):
    adapter, _, model = await initialized(runtime)
    with pytest.raises(TTSInvalidInputError):
        await adapter.generate(
            TTSRequest(text="Hello", format=AudioFormat.PCM, stream=True, extra_params=extra_params)
        )
    model.generate.assert_not_called()


async def test_null_max_new_tokens_uses_default_and_single_speaker_voice_maps(runtime):
    adapter, processor, model = await initialized(runtime)
    await adapter.generate(
        TTSRequest(
            text="Testing speaker2 voice",
            voice="speaker2",
            format=AudioFormat.PCM,
            stream=False,
            extra_params={"max_new_tokens": None, "top_p": None},
        )
    )
    assert processor.texts == ["[S2] Testing speaker2 voice"]
    assert model.generate.call_args.kwargs["max_new_tokens"] == 2000
    assert model.generate.call_args.kwargs["top_p"] == 0.95


async def test_missing_soundfile_raises_provider_not_configured_before_stream(runtime, monkeypatch):
    adapter, _, model = await initialized(runtime)
    monkeypatch.setitem(sys.modules, "soundfile", None)
    with pytest.raises(TTSProviderNotConfiguredError, match="soundfile"):
        await adapter.generate(
            TTSRequest(text="Hello", voice_reference=b"RIFF", format=AudioFormat.PCM, stream=True)
        )
    model.generate.assert_not_called()


async def test_processor_omits_revision_when_unset(runtime):
    adapter, _, _, _ = runtime
    await adapter._load_dia_model()
    auto_proc = sys.modules["transformers"].AutoProcessor.from_pretrained
    assert "revision" not in auto_proc.call_args.kwargs
