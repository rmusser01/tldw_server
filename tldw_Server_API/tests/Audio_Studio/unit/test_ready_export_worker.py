"""Bounds for Ready export's streaming PCM conversion and WAV assembly."""

from __future__ import annotations

import shutil
import wave
from pathlib import Path

import pytest

from tldw_Server_API.app.core.TTS.audio_converter import AudioConversionError, AudioConverter

pytestmark = pytest.mark.unit


def _write_mono_wav(path: Path, rate: int, frames: int) -> None:
    with wave.open(str(path), "wb") as writer:
        writer.setparams((1, 2, rate, frames, "NONE", "not compressed"))
        writer.writeframes(b"\x00\x10" * frames)


@pytest.mark.asyncio
@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="FFmpeg is required for PCM conversion")
@pytest.mark.parametrize(("rate", "frames", "output_frames"), [(24_000, 32, 64), (44_100, 53, 58)])
async def test_bounded_conversion_counts_real_short_and_odd_resamples(
    tmp_path: Path, rate: int, frames: int, output_frames: int,
) -> None:
    source = tmp_path / "take.wav"
    output = tmp_path / "take.pcm"
    _write_mono_wav(source, rate, frames)

    written = await AudioConverter.convert_to_bounded_pcm16(
        source, output, sample_rate=48_000, channels=2, max_output_bytes=output_frames * 4,
    )

    assert written == len(output.read_bytes()) == output_frames * 4


@pytest.mark.asyncio
@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="FFmpeg is required for PCM conversion")
async def test_bounded_conversion_caps_bytes_before_writing(tmp_path: Path) -> None:
    source = tmp_path / "take.wav"
    output = tmp_path / "take.pcm"
    _write_mono_wav(source, 24_000, 64)

    with pytest.raises(AudioConversionError, match="pcm_output_limit"):
        await AudioConverter.convert_to_bounded_pcm16(
            source, output, sample_rate=48_000, channels=2, max_output_bytes=4,
        )

    assert not output.exists() or output.stat().st_size <= 4


@pytest.mark.asyncio
@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="FFmpeg is required for PCM conversion")
async def test_bounded_conversion_rejects_successful_ffmpeg_exit_with_no_pcm(tmp_path: Path) -> None:
    source = tmp_path / "take.wav"
    _write_mono_wav(source, 24_000, 1)

    with pytest.raises(AudioConversionError, match="pcm_output_invalid"):
        await AudioConverter.convert_to_bounded_pcm16(
            source, tmp_path / "take.pcm", sample_rate=48_000, channels=2, max_output_bytes=8,
        )


def test_ready_wav_checks_riff_limit_before_file_allocation() -> None:
    from tldw_Server_API.app.core.Audio_Studio.ready_export_worker import _riff_size

    # 36 RIFF overhead bytes plus 4 bytes per sample frame fits once, then overflows.
    assert _riff_size(1_073_741_814) == 4_294_967_300
    with pytest.raises(ValueError, match="riff_limit"):
        _riff_size(1_073_741_815)


@pytest.mark.parametrize(("field", "invalid"), [
    ("audio_state_version", 0),
    ("audio_state_version", True),
    ("edit_id", ["invalid"]),
    ("provenance", "unknown"),
])
def test_worker_rejects_malformed_reviewed_provenance(field: str, invalid: object) -> None:
    from tldw_Server_API.app.core.Audio_Studio.ready_export_worker import _read_pins

    pin = {
        "section_id": "chapter", "title": "Opening", "artifact_id": "art_001", "artifact_type": "section_audio_mix",
        "source_revision_id": "rev_001", "content_hash": "f" * 64, "audio_state_version": 3,
        "edit_id": "rev_836016b6bee542a5a94f2d2cc224e636", "provenance": "current_mix",
    }
    with pytest.raises(ValueError, match="invalid_payload"):
        _read_pins({"sections": [{**pin, field: invalid}]})
