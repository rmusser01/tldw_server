"""Media-level regressions for FFmpeg-backed audiobook packaging and WAV conversion."""

import json
import shutil
import wave
from fractions import Fraction

import pytest

from tldw_Server_API.app.core.TTS.audio_converter import AudioConversionError, AudioConverter

pytestmark = pytest.mark.integration


@pytest.fixture
def pcm_source(tmp_path):
    if not shutil.which("ffmpeg") or not shutil.which("ffprobe"):
        pytest.skip("requires ffmpeg and ffprobe")
    path = tmp_path / "signal.wav"
    # A quarter second of stereo PCM with low bits that cannot be represented in 16 bits.
    with wave.open(str(path), "wb") as source:
        source.setparams((2, 3, 16000, 0, "NONE", ""))
        samples = [0x123456, -0x123456]
        source.writeframes(b"".join(samples[(i // 80) % 2].to_bytes(3, "little", signed=True) * 2 for i in range(4000)))
    return path


async def _probe(path):
    code, stdout, stderr = await AudioConverter._run_subprocess(
        ["ffprobe", "-v", "error", "-show_format", "-show_streams", "-show_chapters", "-of", "json", str(path)]
    )
    assert code == 0, stderr.decode()
    return json.loads(stdout)


def _chapter_milliseconds(chapter):
    # FFprobe can report the audio sample clock instead of a millisecond clock.
    # Compare exact rational positions so even a single extra tick is visible.
    tick_ms = 1000 * Fraction(chapter["time_base"])
    return chapter["tags"]["title"], chapter["start"] * tick_ms, chapter["end"] * tick_ms


@pytest.mark.parametrize(("rate", "ticks"), [(1000, 250), (16000, 4000)])
def test_chapter_timing_preserves_exact_tick_boundaries(rate, ticks):
    chapter = {"tags": {"title": "A"}, "time_base": f"1/{rate}", "start": ticks, "end": 2 * ticks}
    tick_ms = 1 if rate == 1000 else Fraction(1, 16)
    for extra_tick in (0, 1):
        chapter["end"] = 2 * ticks + extra_tick
        observed = _chapter_milliseconds(chapter)
        expected = ("A", 250, 500 + extra_tick * tick_ms)
        if observed != expected:
            pytest.fail(f"Chapter at {rate} Hz changed timing: {observed!r} != {expected!r}")


async def test_m4b_round_trips_metadata_and_chapter_ranges(tmp_path, pcm_source):
    metadata = {"title": "  Voyage #2; été=☀\\édition\r\nDeux  ", "artist": "語り手\nA\\B;#=\\"}
    titles = ["  Début\\ =;#\n続き\rSuite  ", "Fin\\"]
    output = tmp_path / "book.m4b"
    assert await AudioConverter.package_m4b_with_chapters([pcm_source] * 3, output, titles, metadata=metadata)

    probe = await _probe(output)
    assert {key: probe["format"]["tags"][key] for key in metadata} == metadata
    assert [_chapter_milliseconds(c) for c in probe["chapters"]] == [
        (titles[0], 0, 250),
        (titles[1], 250, 500),
        ("Chapter 3", 500, 750),
    ]


@pytest.mark.parametrize(
    ("options", "codec", "rate", "channels", "width"),
    [
        ({}, "pcm_s16le", 22050, 1, 2),
        ({"sample_rate": 16000, "channels": 2, "bit_depth": 24}, "pcm_s24le", 16000, 2, 3),
    ],
)
async def test_wav_round_trips_signal_at_requested_depth(tmp_path, pcm_source, options, codec, rate, channels, width):
    output = tmp_path / "converted.wav"
    assert await AudioConverter.convert_to_wav(pcm_source, output, **options)

    stream = (await _probe(output))["streams"][0]
    assert (stream["codec_name"], int(stream["sample_rate"]), stream["channels"], stream["bits_per_sample"]) == (
        codec,
        rate,
        channels,
        width * 8,
    )
    with wave.open(str(output), "rb") as result:
        result.setpos(round(rate * 0.0025))
        positive = int.from_bytes(result.readframes(1)[:width], "little", signed=True)
        result.setpos(round(rate * 0.0075))
        negative = int.from_bytes(result.readframes(1)[:width], "little", signed=True)
    if width == 3:
        assert (positive, negative) == (0x123456, -0x123456)
    else:
        assert (positive, negative) == pytest.approx((0x1234, -0x1234), abs=3)


async def test_wav_rejects_unsupported_depth(tmp_path):
    output = tmp_path / "converted.wav"
    with pytest.raises(AudioConversionError, match="Unsupported bit depth: 32"):
        await AudioConverter.convert_to_wav(tmp_path / "unused.wav", output, bit_depth=32)
    assert not output.exists()
