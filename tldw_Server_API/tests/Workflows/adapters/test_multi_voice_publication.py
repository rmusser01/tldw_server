"""Exercise the registered workflow's TTS service boundary and published WAV files."""

import asyncio
import io
import itertools
import shutil
import struct
import wave
from pathlib import Path
from unittest.mock import AsyncMock

import pytest

from tldw_Server_API.app.core.exceptions import AdapterError
from tldw_Server_API.app.core.TTS import tts_config, tts_service_v2
from tldw_Server_API.app.core.TTS.tts_exceptions import (
    TTSAuthenticationError,
    TTSInvalidInputError,
    TTSProviderUnavailableError,
)
from tldw_Server_API.app.core.Workflows.adapters.audio import multi_voice_tts


def _wav(mark):
    data = io.BytesIO()
    with wave.open(data, "wb") as audio:
        audio.setparams((1, 2, 24000, 0, "NONE", "not compressed"))
        audio.writeframes(struct.pack("<h", mark) * 480)
    return data.getvalue()


def _runs(path):
    with wave.open(str(path), "rb") as audio:
        assert (audio.getframerate(), audio.getnchannels(), audio.getsampwidth()) == (24000, 1, 2)
        samples = struct.iter_unpack("<h", audio.readframes(audio.getnframes()))
        return [(value[0], sum(1 for _ in group)) for value, group in itertools.groupby(samples)]


class Provider:
    def __init__(self):
        self.calls = []
        self.before_error = None
        self._stream_errors_as_audio = False

    async def generate_speech(self, request, provider=None, fallback=True, user_id=None):
        self.calls.append((provider, request.model, request.voice, request.input, fallback))
        if provider == "kokoro":
            if request.input == "marker samples":
                yield _wav(110)[:-8]
                yield b"ERROR: X"
                return
            if request.input == "authentication":
                raise TTSAuthenticationError("credential rejected")
            if request.input == "unexpected":
                raise RuntimeError("unexpected library failure")
            if request.input == "interrupt":
                raise asyncio.CancelledError
            if request.input in {"legacy error", "late legacy error"}:
                if request.input == "late legacy error":
                    yield _wav(100)
                yield b"ERROR: Unable to generate audio."
                return
            if request.input == "invalid":
                raise TTSInvalidInputError("invalid text")
            if request.input in {"outage", "partial"}:
                if self.before_error:
                    self.before_error()
                if request.input == "partial":
                    yield b"incomplete"
                raise TTSProviderUnavailableError("temporarily unavailable")
            if request.input == "empty":
                return
        if request.input == "resolved voice":
            request._tts_metadata = {"provider": provider, "voice": "served-voice", "model": "served-model"}
        yield _wav({"first": 110, "second": 220, "third": 330, "fourth": 440}.get(request.input, 550))


@pytest.fixture
def workflow(monkeypatch, tmp_path):
    provider = Provider()
    manager = tts_config.get_tts_config_manager()
    monkeypatch.setattr(manager, "get_provider_config", lambda key: None)
    monkeypatch.setattr(manager, "get_gateway_spec", lambda key: None)
    monkeypatch.setattr(tts_service_v2, "get_tts_service_v2", AsyncMock(return_value=provider))
    monkeypatch.setenv("WORKFLOWS_ARTIFACTS_DIR", str(tmp_path))
    artifacts = []
    context = {"step_run_id": "briefing", "add_artifact": lambda **record: artifacts.append(record)}
    spec = multi_voice_tts.registry.get_spec("multi_voice_tts")

    async def run(sections, **settings):
        config = spec.config_model.model_validate(
            {
                "sections": [{"voice": speaker, "text": text} for speaker, text in sections],
                "default_provider": "kokoro",
                "normalize": False,
                "response_format": "wav",
                "pause_duration_seconds": 0,
                **settings,
            }
        )
        return await spec.func(config.model_dump(), context)

    return run, artifacts, provider, context


ffmpeg = pytest.mark.skipif(not shutil.which("ffmpeg"), reason="FFmpeg is required for PCM readback")


@ffmpeg
@pytest.mark.parametrize(
    "items, expected",
    [
        (["outage", "first"], [(110, 480)]),
        (["first", "outage"], [(110, 480)]),
        (["first", "outage", "empty", "second"], [(110, 480), (0, 2400), (220, 480)]),
        (["first", "", "second"], [(110, 480), (0, 2400), (220, 480)]),
    ],
)
async def test_only_completed_speech_is_separated_by_one_pause(workflow, items, expected):
    run, artifacts, _, _ = workflow
    result = await run([("HOST", item) for item in items], pause_duration_seconds=0.1)
    assert _runs(result["audio_path"]) == expected
    assert result["sections_generated"] == sum(value != 0 for value, _ in expected)
    assert artifacts[-1]["metadata"]["sections_generated"] == result["sections_generated"]


@ffmpeg
async def test_speaker_and_full_recordings_keep_independent_bytes_and_ids(workflow):
    run, artifacts, _, _ = workflow
    sections = [
        ("Host-A", "first"),
        ("Host_A", "second"),
        ("Host-A", "third"),
        ("Host_A", "fourth"),
        ("Guest", "resolved voice"),
    ]
    result = await run(sections)
    speaker_a, speaker_b, guest, full = artifacts
    assert len({record["uri"] for record in artifacts}) == 4
    assert len({record["artifact_id"] for record in artifacts}) == 4
    for record, speaker_id, label, marks in (
        (speaker_a, "Host-A", "Host-A", [110, 330]),
        (speaker_b, "Host_A", "Host A", [220, 440]),
        (guest, "Guest", "Guest", [550]),
    ):
        path = Path(record["uri"].removeprefix("file://"))
        assert record["metadata"]["speaker_id"] == speaker_id
        assert record["metadata"]["label"] == label
        assert record["metadata"]["format"] == "wav"
        assert record["artifact_id"].startswith("mvtts_speaker_")
        assert path.stat().st_size == record["size_bytes"]
        assert _runs(path) == [(mark, 480) for mark in marks]
    assert full["artifact_id"] == result["artifact_id"]
    assert result["download_url"] == f"/api/v1/workflows/artifacts/{full['artifact_id']}/download"
    assert full["uri"] == result["audio_uri"]
    assert _runs(result["audio_path"]) == [(mark, 480) for mark in [110, 220, 330, 440, 550]]


@pytest.mark.parametrize("failure", ["no speech", "failed merge", "empty merge"])
async def test_failure_leaves_no_registered_full_or_per_speaker_record(workflow, monkeypatch, failure):
    run, artifacts, _, _ = workflow
    if failure == "no speech":
        sections = [("A", "outage"), ("B", "empty")]
        message = "no_sections_generated"
    else:

        async def merge(_files, output, _format):
            output.write_bytes(b"")
            return failure == "empty merge"

        monkeypatch.setattr(multi_voice_tts, "_concat_files", merge)
        sections = [("A", "first"), ("B", "second")]
        message = "concat_failed"
    with pytest.raises(AdapterError, match=message):
        await run(sections, pause_duration_seconds=0.1)
    assert artifacts == []


@pytest.mark.parametrize(
    "provider, model, expected",
    [
        ("openai", None, "tts-1"),
        ("elevenlabs", None, "eleven_monolingual_v1"),
        ("elevenlabs", "eleven_multilingual_v2", "eleven_multilingual_v2"),
    ],
)
async def test_typed_outage_runs_only_selected_fallback_and_reports_route(workflow, provider, model, expected):
    run, artifacts, backend, _ = workflow
    settings = {"fallback_provider": provider, "fallback_voice": "chosen"}
    if model:
        settings["fallback_model"] = model
    result = await run([("Host", "partial")], **settings)
    assert backend.calls == [
        ("kokoro", "kokoro", "af_heart", "partial", False),
        (provider, expected, "chosen", "partial", False),
    ]
    section = artifacts[0]["metadata"]["sections"][0]
    assert (section["provider"], section["model"], section["voice"]) == (provider, expected, "chosen")
    assert section["fallback"] is True
    assert _runs(result["audio_path"]) == [(550, 480)]


async def test_metadata_uses_route_and_voice_returned_by_tts_service(workflow):
    run, artifacts, _, _ = workflow
    await run([("Host", "resolved voice")])
    for info in (artifacts[0]["metadata"], artifacts[0]["metadata"]["sections"][0]):
        assert (info["provider"], info["model"], info["voice"]) == ("kokoro", "served-model", "served-voice")


@pytest.mark.parametrize(
    "scenario",
    [
        "invalid",
        "authentication",
        "unexpected",
        "disabled",
        "interrupt",
        "cancellation flag",
        "legacy error",
        "late legacy error",
    ],
)
async def test_noneligible_or_cancelled_sections_do_not_use_alternates(workflow, monkeypatch, scenario):
    run, artifacts, backend, context = workflow
    backend._stream_errors_as_audio = "legacy error" in scenario
    host = AsyncMock(return_value=0)
    monkeypatch.setattr(multi_voice_tts, "_synthesize_section_with_system_tts", host)
    text = {"disabled": "outage", "cancellation flag": "outage"}.get(scenario, scenario)
    settings = {} if scenario == "disabled" else {"fallback_provider": "openai", "allow_system_tts_fallback": True}
    if scenario == "unexpected":
        settings["allow_system_tts_fallback"] = False
    if scenario == "cancellation flag":
        backend.before_error = lambda: context.update(is_cancelled=lambda: True)
        assert await run([("Host", text)], **settings) == {"__status__": "cancelled"}
    else:
        with pytest.raises(asyncio.CancelledError if scenario == "interrupt" else AdapterError):
            await run([("Host", text)], **settings)
    assert backend.calls == [("kokoro", "kokoro", "af_heart", text, False)]
    host.assert_not_awaited()
    assert artifacts == []


async def test_binary_chunk_with_text_like_samples_is_preserved(workflow):
    run, _, _, _ = workflow
    result = await run([("HOST", "marker samples")])
    assert Path(result["audio_path"]).read_bytes() == _wav(110)[:-8] + b"ERROR: X"


@pytest.mark.parametrize("outcome", ["outage", "invalid", "gateway unavailable"])
async def test_native_dispatcher_preserves_typed_failures_and_closed_routes(workflow, monkeypatch, outcome):
    from tldw_Server_API.app.core.TTS.adapter_registry import TTSAdapterFactory, TTSAdapterRegistry, TTSProvider
    from tldw_Server_API.app.core.TTS.adapters.base import AudioFormat, TTSAdapter, TTSCapabilities, TTSResponse

    run, artifacts, _, _ = workflow
    calls = []

    class LocalProvider(TTSAdapter):
        async def initialize(self):
            return True

        async def get_capabilities(self):
            return TTSCapabilities(self.provider_key, {"en"}, [], {AudioFormat.WAV}, 500, True)

        async def generate(self, request):
            calls.append((self.provider_key, request.model, request.voice))
            if self.provider_key == "kokoro":
                if outcome == "invalid":
                    raise TTSInvalidInputError("invalid text")
                raise TTSProviderUnavailableError("temporarily unavailable")
            return TTSResponse(
                audio_data=_wav(123),
                format=AudioFormat.WAV,
                provider=self.provider_key,
                voice_used="voice-from-adapter",
                model="model-from-adapter",
            )

    class Primary(LocalProvider):
        PROVIDER_KEY = "kokoro"

    class Alternate(LocalProvider):
        PROVIDER_KEY = "openai"

    config = {"providers": {"kokoro": {"enabled": True}, "openai": {"enabled": True}}}
    factory = TTSAdapterFactory(config)
    factory.registry = TTSAdapterRegistry(config, include_defaults=False)
    factory.registry.register_adapter(TTSProvider.KOKORO, Primary)
    factory.registry.register_adapter(TTSProvider.OPENAI, Alternate)
    service = tts_service_v2.TTSServiceV2(factory=factory)
    monkeypatch.setattr(tts_service_v2, "get_tts_service_v2", AsyncMock(return_value=service))
    settings = {"fallback_provider": "openai", "fallback_voice": "nova"}
    if outcome == "gateway unavailable":
        settings.update(fallback_provider="unregistered-gateway", fallback_model="tts-1")
    if outcome == "outage":
        result = await run([("HOST", "turn")], **settings)
        assert _runs(result["audio_path"]) == [(123, 480)]
        assert calls == [("kokoro", "kokoro", "af_heart"), ("openai", "tts-1", "nova")]
        section = artifacts[0]["metadata"]["sections"][0]
        assert (section["provider"], section["voice"], section["model"]) == (
            "openai",
            "voice-from-adapter",
            "model-from-adapter",
        )
    else:
        with pytest.raises(AdapterError, match="no_sections_generated"):
            await run([("HOST", "turn")], **settings)
        assert calls == [("kokoro", "kokoro", "af_heart")]
        assert artifacts == []


@pytest.mark.parametrize("fallback, expected", [("eleven-labs", "elevenlabs"), ("studio-gateway", "studio-gateway")])
async def test_provider_alias_and_gateway_use_their_own_configured_model(workflow, monkeypatch, fallback, expected):
    from types import SimpleNamespace

    manager = tts_config.get_tts_config_manager()
    monkeypatch.setattr(manager, "get_provider_config", lambda key: SimpleNamespace(model="deployment-model"))
    monkeypatch.setattr(
        manager,
        "get_gateway_spec",
        lambda key: (
            SimpleNamespace(
                default_model="deployment-model",
                default_voice="deployment-voice",
            )
            if key == "studio-gateway"
            else None
        ),
    )
    run, _, backend, _ = workflow
    await run([("Host", "outage")], fallback_provider=fallback, fallback_voice="chosen")
    assert backend.calls[-1] == (expected, "deployment-model", "chosen", "outage", False)


async def test_legacy_error_closes_the_physical_provider_stream_before_returning(workflow, monkeypatch):
    run, artifacts, _, _ = workflow
    closed = []

    class Service:
        _stream_errors_as_audio = True

        async def generate_speech(self, request, provider=None, fallback=False, user_id=None):
            try:
                yield b"ERROR: Unable to generate audio."
            finally:
                closed.append(provider)

    monkeypatch.setattr(tts_service_v2, "get_tts_service_v2", AsyncMock(return_value=Service()))
    with pytest.raises(AdapterError, match="no_sections_generated"):
        await run([("Host", "turn")])
    assert artifacts == []
    assert closed == ["kokoro"]


@pytest.mark.parametrize("stage", ["normalize", "background"])
async def test_empty_optional_processing_keeps_generated_narration(workflow, monkeypatch, stage):
    run, _, _, _ = workflow

    async def empty_normalize(_source, output, _target):
        output.touch()
        return True

    async def empty_mix(*, output_path, **kwargs):
        output_path.touch()
        return True

    monkeypatch.setattr(multi_voice_tts, "_normalize_audio", empty_normalize)
    monkeypatch.setattr(multi_voice_tts, "_mix_background_track", empty_mix)
    settings = {"normalize": True} if stage == "normalize" else {"background_audio_uri": "file:///music.wav"}
    result = await run([("Host", "first")], **settings)
    assert _runs(result["audio_path"]) == [(110, 480)]
    assert result["normalized"] is False
    assert result["background_mixed"] is False


@ffmpeg
@pytest.mark.parametrize("pause", [0, 0.25])
@pytest.mark.parametrize(
    "primary, alternate",
    [
        ((24000, 1), (44100, 1)),
        ((44100, 1), (24000, 1)),
        ((24000, 1), (44100, 2)),
        ((44100, 2), (24000, 1)),
        ((44100, 2), (44100, 2)),
        ((24000, 1), (24000, 1)),
    ],
)
async def test_fallback_wavs_and_pauses_preserve_time_pitch_and_channels(
    workflow, monkeypatch, primary, alternate, pause
):
    import numpy as np

    run, artifacts, _, _ = workflow

    class LocalTones:
        async def generate_speech(self, request, provider=None, fallback=False, user_id=None):
            if request.input == "alternate" and provider == "kokoro":
                raise TTSProviderUnavailableError("temporarily unavailable")
            rate, channels = primary if provider == "kokoro" else alternate
            frequency = 320 if provider == "kokoro" else 600
            t = np.arange(rate) / rate
            tones = [np.sin(2 * np.pi * frequency * (index + 1) * t) for index in range(channels)]
            data = io.BytesIO()
            with wave.open(data, "wb") as output:
                output.setparams((channels, 2, rate, 0, "NONE", "not compressed"))
                output.writeframes((6000 * np.column_stack(tones)).astype("<i2").tobytes())
            yield data.getvalue()

    monkeypatch.setattr(tts_service_v2, "get_tts_service_v2", AsyncMock(return_value=LocalTones()))
    await run([("Host", "primary"), ("Host", "alternate")], fallback_provider="openai", pause_duration_seconds=pause)
    stem, final = artifacts
    for artifact, gap in [(stem, 0), (final, pause)]:
        with wave.open(artifact["uri"].removeprefix("file://"), "rb") as audio:
            rate, channels = audio.getframerate(), audio.getnchannels()
            assert audio.getnframes() == pytest.approx((2 + gap) * rate, abs=1)
            assert channels == max(primary[1], alternate[1])
            samples = np.frombuffer(audio.readframes(audio.getnframes()), dtype="<i2").reshape(-1, channels)
        if gap:
            assert not samples[round(1.05 * rate) : round((1 + gap - 0.05) * rate)].any()
        for offset, frequency, original_channels in [(0, 320, primary[1]), (1 + gap, 600, alternate[1])]:
            window = samples[round((offset + 0.25) * rate) : round((offset + 0.75) * rate)]
            for channel in range(channels):
                signal = window[:, channel]
                cycles = np.count_nonzero((signal[:-1] <= 0) & (signal[1:] > 0))
                observed = cycles * rate / len(signal)
                assert observed == pytest.approx(frequency * (1 + channel % original_channels), abs=3)


@ffmpeg
async def test_long_briefing_concatenates_in_bounded_batches_without_changing_pcm(workflow, monkeypatch):
    run, artifacts, _, _ = workflow
    decoder_counts = []
    run_command = multi_voice_tts.run_checked_async

    async def observe(argv, **options):
        if "-filter_complex" in argv:
            decoder_counts.append(argv.count("-i"))
        return await run_command(argv, **options)

    monkeypatch.setattr(multi_voice_tts, "run_checked_async", observe)
    sections = [("HOST", value) for value in ["first", "second"] * 17 + ["third"]]
    await run(sections)
    expected = [(value, 480) for value in [110, 220] * 17 + [330]]
    for record in artifacts:
        path = Path(record["uri"].removeprefix("file://"))
        assert _runs(path) == expected
        assert all(item.is_file() for item in path.parent.iterdir())
    assert len(decoder_counts) > 2
    assert max(decoder_counts) <= 32


@ffmpeg
async def test_ffprobe_recovers_dimensions_for_aac_and_encodes_the_full_briefing(workflow, monkeypatch, tmp_path):
    run, _, _, _ = workflow
    import soundfile

    # Exercise the documented FFmpeg-only codec path on all libsndfile builds.
    def cannot_read_adts(_path):
        raise RuntimeError("ADTS unsupported")

    monkeypatch.setattr(soundfile, "info", cannot_read_adts)
    source = tmp_path / "provider.aac"
    await multi_voice_tts.run_checked_async(
        [
            shutil.which("ffmpeg"),
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=300:duration=0.5",
            "-c:a",
            "aac",
            str(source),
        ],
        timeout=10,
        check=True,
    )

    class LocalAAC:
        async def generate_speech(self, request, provider=None, fallback=False, user_id=None):
            yield source.read_bytes()

    monkeypatch.setattr(tts_service_v2, "get_tts_service_v2", AsyncMock(return_value=LocalAAC()))
    result = await run([("Host", "first"), ("Host", "second")], response_format="aac")
    duration = await multi_voice_tts._probe_duration_seconds(Path(result["audio_path"]))
    assert duration == pytest.approx(1.0, abs=0.15)
    assert result["sections_generated"] == 2


@pytest.mark.asyncio
@pytest.mark.parametrize("valid", [True, False])
async def test_espeak_long_destination_requires_a_complete_wav(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, valid: bool
) -> None:
    """A zero exit can leave a truncated filename or a malformed intermediate WAV."""
    from types import SimpleNamespace

    destination = tmp_path / ("run-" + "x" * 196 if valid else "short") / "section.wav"
    monkeypatch.setattr(shutil, "which", lambda name: "/usr/bin/espeak-ng" if name == "espeak-ng" else None)

    async def emulate_espeak(
        cmd: list[str], *, timeout: float, check: bool, cwd: Path | None = None
    ) -> SimpleNamespace:
        """Model eSpeak's byte limit and a short write with a successful exit."""
        name = cmd[cmd.index("-w") + 1]
        raw = _wav(110)
        path = Path(cwd or ".") / name[:199]
        path.write_bytes(raw if valid else raw[:-8])
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(multi_voice_tts, "run_checked_async", emulate_espeak)
    size = await multi_voice_tts._synthesize_section_with_system_tts("Cedar Observatory", "wav", 1.0, destination)
    if valid:
        assert size == len(_wav(110))  # nosec B101
        assert _runs(destination) == [(110, 480)]  # nosec B101
        assert list(destination.parent.iterdir()) == [destination]  # nosec B101
    else:
        assert size == 0 and not destination.exists()  # nosec B101
