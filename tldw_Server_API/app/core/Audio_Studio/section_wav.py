"""Inspect uncompressed WAV files for the section editor and Ready export."""

from __future__ import annotations

import hashlib
import os
import struct
from pathlib import Path
from typing import BinaryIO

from tldw_Server_API.app.core.Audio_Studio.section_editor import MAX_SECTION_SOURCE_BYTES, WavInfo


class SectionAudioTooLarge(ValueError):
    """Section audio exceeds the upload limit."""


class UnsupportedSectionWav(ValueError):
    """The file is outside the section editor's PCM WAV contract."""


_PCM_SUBFORMAT = bytes.fromhex("0100000000001000800000aa00389b71")
_IEEE_FLOAT_SUBFORMAT = bytes.fromhex("0300000000001000800000aa00389b71")


def _read_format(audio: BinaryIO, size: int, *, ieee_float: bool) -> tuple[int, int, int]:
    """Return validated channel count, sample rate and sample width."""
    fmt = audio.read(min(size, 40))
    if len(fmt) < 16 or size == 17:
        raise UnsupportedSectionWav("Incomplete PCM format")

    tag, channels, rate, byte_rate, align, bits = struct.unpack_from("<HHIIHH", fmt)
    if tag == 0xFFFE:
        subformat = _IEEE_FLOAT_SUBFORMAT if ieee_float else _PCM_SUBFORMAT
        if len(fmt) < 40 or fmt[24:40] != subformat:
            raise UnsupportedSectionWav("Expected an extensible PCM format")
        extension_size, valid_bits = struct.unpack_from("<HH", fmt, 16)
        if not 22 <= extension_size <= size - 18 or not 0 < valid_bits <= bits:
            raise UnsupportedSectionWav("Invalid extensible PCM format")
        if ieee_float and valid_bits != bits:
            raise UnsupportedSectionWav("IEEE float samples must use the full sample width")
    elif tag != (3 if ieee_float else 1):
        raise UnsupportedSectionWav("Unexpected PCM format")

    if ieee_float:
        if not channels or bits not in (32, 64) or not rate:
            raise UnsupportedSectionWav("Expected 32- or 64-bit IEEE float PCM")
    elif channels not in (1, 2) or bits not in (16, 24) or not rate:
        raise UnsupportedSectionWav("Expected mono or stereo 16- or 24-bit PCM")

    width = bits // 8
    if align != channels * width or byte_rate != align * rate:
        raise UnsupportedSectionWav("Inconsistent PCM alignment or byte rate")
    return channels, rate, width


def _read_pcm_layout(audio: BinaryIO, byte_length: int, *, ieee_float: bool = False) -> tuple[int, int, int, int]:
    """Walk RIFF chunk headers and validate complete frames without reading sample data."""
    header = audio.read(12)
    if len(header) != 12 or header[:4] != b"RIFF" or header[8:] != b"WAVE":
        raise UnsupportedSectionWav("Expected a RIFF WAV file")
    if struct.unpack_from("<I", header, 4)[0] + 8 != byte_length:
        raise UnsupportedSectionWav("RIFF length differs from file length")

    pcm_format = None
    frames = None
    while audio.tell() < byte_length:
        header = audio.read(8)
        if len(header) != 8:
            raise UnsupportedSectionWav("Incomplete RIFF chunk header")

        name, size = struct.unpack("<4sI", header)
        chunk_end = audio.tell() + size + size % 2
        if chunk_end > byte_length:
            raise UnsupportedSectionWav("RIFF chunk exceeds the file length")

        if name == b"fmt ":
            if pcm_format is not None:
                raise UnsupportedSectionWav("Duplicate WAV format chunk")
            pcm_format = _read_format(audio, size, ieee_float=ieee_float)
        elif name == b"data":
            if pcm_format is None or frames is not None:
                raise UnsupportedSectionWav("Expected one data chunk after the WAV format")
            channels, _, width = pcm_format
            frames, remainder = divmod(size, channels * width)
            if remainder or not frames:
                raise UnsupportedSectionWav("Expected complete PCM frames")
        audio.seek(chunk_end)

    if pcm_format is None or frames is None:
        raise UnsupportedSectionWav("Missing WAV format or audio data")
    return (*pcm_format, frames)


def inspect_float_wav_frames(path: Path) -> tuple[int, int]:
    """Return sample rate and frames for a hash-verified generated IEEE float WAV."""
    with path.open("rb") as audio:
        _, rate, _, frames = _read_pcm_layout(audio, os.fstat(audio.fileno()).st_size, ieee_float=True)
    return rate, frames


def inspect_section_wav(path: Path) -> WavInfo:
    """Return metadata and SHA-256 for a complete WAV within the editor byte limit."""
    with path.open("rb") as audio:
        byte_length = os.fstat(audio.fileno()).st_size
        if byte_length > MAX_SECTION_SOURCE_BYTES:
            raise SectionAudioTooLarge("section_audio_byte_limit")
        channels, rate, width, frames = _read_pcm_layout(audio, byte_length)

        audio.seek(0)
        digest = hashlib.sha256()
        remaining = byte_length
        while remaining:
            block = audio.read(min(remaining, 1024 * 1024))
            if not block:
                raise UnsupportedSectionWav("WAV file length changed during inspection")
            digest.update(block)
            remaining -= len(block)
        if audio.read(1):
            raise UnsupportedSectionWav("WAV file length changed during inspection")

    return WavInfo(
        frames=frames,
        sample_rate_hz=rate,
        channels=channels,
        sample_width_bytes=width,
        byte_length=byte_length,
        sha256=digest.hexdigest(),
    )
