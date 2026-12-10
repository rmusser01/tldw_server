"""Read bounded, uncompressed WAV files for the section editor."""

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


def _read_format(audio: BinaryIO, size: int) -> tuple[int, int, int]:
    """Return validated channel count, sample rate and sample width."""
    fmt = audio.read(min(size, 40))
    if len(fmt) < 16 or size == 17:
        raise UnsupportedSectionWav("Incomplete PCM format")

    tag, channels, rate, byte_rate, align, bits = struct.unpack_from("<HHIIHH", fmt)
    if tag == 0xFFFE:
        if len(fmt) < 40 or fmt[24:40] != _PCM_SUBFORMAT:
            raise UnsupportedSectionWav("Expected an extensible PCM format")
        extension_size, valid_bits = struct.unpack_from("<HH", fmt, 16)
        if not 22 <= extension_size <= size - 18 or not 0 < valid_bits <= bits:
            raise UnsupportedSectionWav("Invalid extensible PCM format")
    elif tag != 1:
        raise UnsupportedSectionWav("Expected integer PCM samples")

    if channels not in (1, 2) or bits not in (16, 24) or rate == 0:
        raise UnsupportedSectionWav("Expected mono or stereo 16- or 24-bit PCM")

    width = bits // 8
    if align != channels * width or byte_rate != align * rate:
        raise UnsupportedSectionWav("Inconsistent PCM alignment or byte rate")
    return channels, rate, width


def inspect_section_wav(path: Path) -> WavInfo:
    """Return metadata and SHA-256 for a complete WAV within the editor byte limit."""
    with path.open("rb") as audio:
        byte_length = os.fstat(audio.fileno()).st_size
        if byte_length > MAX_SECTION_SOURCE_BYTES:
            raise SectionAudioTooLarge("section_audio_byte_limit")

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
                pcm_format = _read_format(audio, size)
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

    channels, rate, width = pcm_format
    return WavInfo(
        frames=frames,
        sample_rate_hz=rate,
        channels=channels,
        sample_width_bytes=width,
        byte_length=byte_length,
        sha256=digest.hexdigest(),
    )
