"""Test the on-disk PCM WAV contract for section audio."""

from __future__ import annotations

import hashlib
import struct
import wave
from pathlib import Path
from tempfile import TemporaryDirectory

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from tldw_Server_API.app.core.Audio_Studio.section_wav import (
    SectionAudioTooLarge,
    UnsupportedSectionWav,
    inspect_section_wav,
)

pytestmark = pytest.mark.unit


def _chunk(name: bytes, payload: bytes) -> bytes:
    return name + struct.pack("<I", len(payload)) + payload + (b"\0" if len(payload) % 2 else b"")


def _riff(*chunks: bytes) -> bytes:
    payload = b"WAVE" + b"".join(chunks)
    return b"RIFF" + struct.pack("<I", len(payload)) + payload


def _format(
    *,
    tag: int = 1,
    channels: int = 2,
    rate: int = 48_000,
    bits: int = 16,
    align: int = 4,
    byte_rate: int = 192_000,
) -> bytes:
    return struct.pack("<HHIIHH", tag, channels, rate, byte_rate, align, bits)


PCM_FORMAT = _chunk(b"fmt ", _format())
PCM_DATA = _chunk(b"data", b"\x00\x01\x02\x03")


def test_reads_a_standard_pcm_wav_and_hashes_the_full_file(tmp_path: Path) -> None:
    path = tmp_path / "take.wav"
    with wave.open(str(path), "wb") as audio:
        audio.setparams((2, 2, 44_100, 0, "NONE", "not compressed"))
        audio.writeframes(b"\x00\x01\x02\x03" * 137)
    data = path.read_bytes()

    info = inspect_section_wav(path)

    assert info.frames == 137
    assert info.sample_rate_hz == 44_100
    assert info.channels == 2
    assert info.sample_width_bytes == 2
    assert info.byte_length == 592
    assert info.sha256 == hashlib.sha256(data).hexdigest()


def test_reads_24_bit_pcm_with_odd_metadata_and_sample_chunks(tmp_path: Path) -> None:
    path = tmp_path / "take.wav"
    path.write_bytes(
        _riff(
            _chunk(b"JUNK", b"metadata!"),
            _chunk(b"fmt ", _format(channels=1, rate=96_000, bits=24, align=3, byte_rate=288_000)),
            _chunk(b"data", bytes(range(9))),
            _chunk(b"LIST", b"INFO"),
        )
    )

    info = inspect_section_wav(path)

    assert (info.frames, info.sample_rate_hz, info.channels, info.sample_width_bytes) == (3, 96_000, 1, 3)


def test_accepts_extensible_pcm_with_24_valid_bits(tmp_path: Path) -> None:
    path = tmp_path / "take.wav"
    pcm_subformat = bytes.fromhex("0100000000001000800000aa00389b71")
    extension = struct.pack("<HHI", 22, 24, 3) + pcm_subformat
    path.write_bytes(
        _riff(
            _chunk(b"fmt ", _format(tag=0xFFFE, bits=24, align=6, byte_rate=288_000) + extension),
            _chunk(b"data", bytes(range(12))),
        )
    )

    info = inspect_section_wav(path)

    assert (info.frames, info.channels, info.sample_width_bytes) == (2, 2, 3)


# Exercise file-backed parsing without a per-example wall-clock benchmark.
@settings(deadline=None)
@given(
    channels=st.sampled_from([1, 2]),
    width=st.sampled_from([2, 3]),
    rate=st.sampled_from([8_000, 44_100, 48_000, 96_000, 192_000]),
    frames=st.integers(min_value=1, max_value=512),
    metadata=st.binary(max_size=15),
)
def test_wav_chunks_preserve_frame_count(channels: int, width: int, rate: int, frames: int, metadata: bytes) -> None:
    align = channels * width
    fmt = _format(channels=channels, rate=rate, bits=width * 8, align=align, byte_rate=rate * align)
    with TemporaryDirectory() as directory:
        path = Path(directory) / "framed.wav"
        path.write_bytes(_riff(_chunk(b"fmt ", fmt), _chunk(b"JUNK", metadata), _chunk(b"data", bytes(frames * align))))

        assert inspect_section_wav(path).frames == frames


@pytest.mark.parametrize(
    "data",
    [
        b"RIFF",
        b"RIFX" + _riff(PCM_FORMAT, PCM_DATA)[4:],
        _riff(PCM_FORMAT, PCM_DATA)[:-1],
        _riff(PCM_FORMAT, PCM_DATA) + b"extra",
        _riff(PCM_DATA, PCM_FORMAT),
        _riff(PCM_FORMAT),
        _riff(PCM_FORMAT, PCM_DATA, PCM_DATA),
        _riff(PCM_FORMAT, PCM_FORMAT, PCM_DATA),
        _riff(PCM_FORMAT, _chunk(b"data", b"")),
        _riff(PCM_FORMAT, _chunk(b"data", b"\x00\x01\x02")),
        _riff(PCM_FORMAT, PCM_DATA, b"JUNK\x01\x00\x00\x00x"),
        _riff(PCM_FORMAT, PCM_DATA, b"JUNK\x00\x01\x00\x00x"),
    ],
    ids=[
        "short-header",
        "non-little-endian",
        "truncated",
        "undeclared-tail",
        "data-before-format",
        "missing-data",
        "duplicate-data",
        "duplicate-format",
        "empty-data",
        "partial-frame",
        "missing-padding",
        "chunk-overrun",
    ],
)
def test_rejects_malformed_wav(tmp_path: Path, data: bytes) -> None:
    path = tmp_path / "take.wav"
    path.write_bytes(data)

    with pytest.raises(UnsupportedSectionWav):
        inspect_section_wav(path)


@pytest.mark.parametrize(
    "fmt",
    [
        _format(tag=3, bits=32, align=8, byte_rate=384_000),
        _format(tag=6, bits=8, align=2, byte_rate=96_000),
        _format(channels=4, align=8, byte_rate=384_000),
        _format(bits=8, align=2, byte_rate=96_000),
        _format(rate=0, byte_rate=0),
        _format(align=2),
        _format(byte_rate=8),
        _format() + b"\x01",
        _format(tag=0xFFFE) + struct.pack("<HHI", 22, 16, 3) + bytes.fromhex("0300000000001000800000aa00389b71"),
    ],
    ids=[
        "float",
        "compressed",
        "four-channels",
        "8-bit",
        "zero-sample-rate",
        "bad-block-align",
        "bad-byte-rate",
        "partial-extension-size",
        "extensible-float",
    ],
)
def test_rejects_unsupported_audio_format(tmp_path: Path, fmt: bytes) -> None:
    path = tmp_path / "take.wav"
    path.write_bytes(_riff(_chunk(b"fmt ", fmt), PCM_DATA))

    with pytest.raises(UnsupportedSectionWav):
        inspect_section_wav(path)


def test_accepts_exactly_64_mib_and_rejects_extra_bytes(tmp_path: Path) -> None:
    path = tmp_path / "take.wav"
    byte_limit = 64 * 1024 * 1024
    with path.open("wb") as audio:
        audio.write(b"RIFF" + struct.pack("<I", byte_limit - 8) + b"WAVE" + PCM_FORMAT)
        audio.write(b"data" + struct.pack("<I", byte_limit - 44))
        audio.truncate(byte_limit)

    assert inspect_section_wav(path).frames == 16_777_205

    with path.open("ab") as audio:
        audio.write(b"\x00")

    with pytest.raises(SectionAudioTooLarge):
        inspect_section_wav(path)
