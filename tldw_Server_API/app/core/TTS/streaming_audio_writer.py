# streaming_audio_writer.py
# Description: Handles streaming audio format conversions for TTS
# Based on Kokoro-FastAPI implementation
#
import os
import struct
import tempfile
from collections.abc import Generator
from io import BytesIO
from typing import BinaryIO, Optional

# `av` (PyAV) is imported where it is used; at module scope it loaded in every
# process that registers the audio router.
import numpy as np
from loguru import logger

from .waveform_streamer import STREAM_CHUNK_BYTES


class _MuxSink:
    """Non-seekable output. Bytes already sent over HTTP cannot be rewritten."""

    def __init__(self) -> None:
        self._pending = bytearray()

    def write(self, data: bytes) -> int:
        self._pending.extend(data)
        return len(data)

    @property
    def pending_bytes(self) -> int:
        return len(self._pending)

    def drain(self) -> bytes:
        data = bytes(self._pending)
        self._pending.clear()
        return data

    def close(self) -> None:
        self._pending.clear()


def _safe_exception_label(exc: BaseException) -> str:
    """Return a non-sensitive exception identifier for logs."""
    return type(exc).__name__


class StreamingAudioWriter:
    """Handles streaming audio format conversions for TTS output.

    WAV output defers emission until finalize so headers include the correct length.
    When WAV data exceeds `max_in_memory_bytes`, raw PCM is spooled to a temp
    file to avoid unbounded RAM use; prefer mp3/opus for long/real-time streams.
    """

    def __init__(
        self,
        format: str,
        sample_rate: int,
        channels: int = 1,
        max_in_memory_bytes: int = 8 * 1024 * 1024,
    ):
        """
        Initialize the streaming audio writer.

        Args:
            format: Target audio format (wav, mp3, opus, flac, aac, pcm)
            sample_rate: Sample rate in Hz
            channels: Number of audio channels (1 for mono, 2 for stereo)
            max_in_memory_bytes: Soft limit before WAV buffering spills to a temp file
        """
        self.format = format.lower()
        self.sample_rate = sample_rate
        self.channels = channels
        self.bytes_written = 0
        self.pts = 0  # Presentation timestamp for audio frames
        self.max_in_memory_bytes = max(1024, int(max_in_memory_bytes or 0))
        self.output_buffer: BytesIO | _MuxSink | BinaryIO | None = None
        self._wav_file_path: Optional[str] = None
        self._wav_finalizing = False
        self._wav_chunk_size = STREAM_CHUNK_BYTES

        # Map formats to codecs
        codec_map = {
            "wav": "pcm_s16le",
            "mp3": "mp3",
            "opus": "libopus",
            "flac": "flac",
            "aac": "aac",
        }

        # Format-specific setup
        if self.format in ["wav", "flac", "mp3", "pcm", "aac", "opus"]:
            # WAV is handled via raw PCM buffering (with optional disk spill) so we
            # can emit a single header on finalize without holding unbounded memory.
            if self.format == "wav":
                self.output_buffer = BytesIO()
            elif self.format != "pcm":
                self.output_buffer = _MuxSink()
                container_options = {}

                # Disable Xing VBR header for MP3 to fix iOS timeline reading issues
                if self.format == "mp3":
                    container_options = {"write_xing": "0"}
                    logger.debug("Disabling Xing VBR header for MP3 encoding.")

                # Open the container for writing
                import av

                self.container = av.open(
                    self.output_buffer,
                    mode="w",
                    format=self.format if self.format != "aac" else "adts",
                    options=container_options,
                )

                # Add audio stream with appropriate codec
                self.stream = self.container.add_stream(
                    codec_map[self.format],
                    rate=self.sample_rate,
                    layout="mono" if self.channels == 1 else "stereo",
                )

                # Set bit rate for applicable codecs
                if self.format in ["mp3", "aac", "opus"]:
                    # Use reasonable default bitrates
                    if self.format == "mp3":
                        self.stream.bit_rate = 128000  # 128 kbps
                    elif self.format == "aac":
                        self.stream.bit_rate = 96000  # 96 kbps
                    elif self.format == "opus":
                        self.stream.bit_rate = 64000  # 64 kbps
        else:
            raise ValueError(f"Unsupported audio format: {self.format}")

    def write_chunk(self, audio_data: Optional[np.ndarray] = None, finalize: bool = False) -> bytes:
        """
        Write a chunk of audio data and return bytes in the target format.

        Args:
            audio_data: NumPy array of audio samples (int16). When `finalize` is
                True, this argument is ignored.
            finalize: If True, flush and finalize the stream. The expected call
                pattern is one or more `write_chunk(audio_data=...)` calls
                followed by a final `write_chunk(finalize=True)` call; do not
                combine `audio_data` and `finalize=True` in a single call.

        Returns:
            Bytes of encoded audio in the target format
        """
        if self.format == "wav":
            return self._write_chunk_wav(audio_data=audio_data, finalize=finalize)

        sink = self.output_buffer if isinstance(self.output_buffer, _MuxSink) else None
        if finalize:
            if self.format != "pcm":
                if sink is None:
                    raise ValueError("Audio writer is closed")
                # Flush stream encoder
                packets = self.stream.encode(None)
                for packet in packets:
                    self.container.mux(packet)

                # Close the container to write final data
                self.container.close()
                self.container = None

                data = sink.drain()
                self.bytes_written += len(data)
                sink.close()
                self.output_buffer = None
                return data
            else:
                logger.debug("StreamingAudioWriter finalize: PCM format, no trailer bytes")
                return b""

        if audio_data is None or len(audio_data) == 0:
            return b""

        if self.format == "pcm":
            # For PCM, just return raw bytes
            data = audio_data.tobytes()
            logger.debug(f"StreamingAudioWriter chunk: format=pcm, samples={len(audio_data)}, bytes={len(data)}")
            return data
        else:
            if sink is None:
                raise ValueError("Audio writer is closed")
            # Create audio frame from numpy array
            import av

            frame = av.AudioFrame.from_ndarray(
                audio_data.reshape(1, -1), format="s16", layout="mono" if self.channels == 1 else "stereo"
            )
            frame.sample_rate = self.sample_rate
            frame.pts = self.pts
            self.pts += frame.samples

            # Encode the frame
            packets = self.stream.encode(frame)
            for packet in packets:
                self.container.mux(packet)

            data = sink.drain()
            self.bytes_written += len(data)
            return data

    def finalize_chunks(self) -> Generator[bytes, None, None]:
        """Drain the trailer or deferred WAV in transport-sized chunks."""
        if self.format == "wav":
            yield from self._wav_chunks()
        else:
            data = self.write_chunk(finalize=True)
            for start in range(0, len(data), STREAM_CHUNK_BYTES):
                yield data[start : start + STREAM_CHUNK_BYTES]

    def close(self):
        """Clean up resources."""
        container = getattr(self, "container", None)
        if container is not None:
            try:
                # Some container implementations do not expose .closed; best-effort close.
                container.close()
                self.container = None
            except Exception as e:
                logger.error(f"Error closing container; exception_type={_safe_exception_label(e)}")

        buf = getattr(self, "output_buffer", None)
        if buf is not None:
            try:
                buf.close()
                self.output_buffer = None
            except Exception as e:
                logger.error(f"Error closing output buffer; exception_type={_safe_exception_label(e)}")

        wav_path = getattr(self, "_wav_file_path", None)
        if wav_path:
            try:
                os.remove(wav_path)
            except OSError as e:
                logger.debug(f"Error removing WAV temp file; exception_type={_safe_exception_label(e)}")
            finally:
                self._wav_file_path = None

    #
    # WAV-specific helpers
    #
    def _write_chunk_wav(self, audio_data: Optional[np.ndarray] = None, finalize: bool = False) -> bytes:
        """Specialized handling for WAV to allow deferred headers and disk spill."""
        if finalize:
            return self._finalize_wav()

        if audio_data is None or len(audio_data) == 0:
            return b""

        if self._wav_finalizing:
            raise ValueError("WAV output is already finalizing")
        data = memoryview(np.ascontiguousarray(audio_data)).cast("B")
        if not self._wav_file_path and self.bytes_written + len(data) > self.max_in_memory_bytes:
            self._spill_wav_buffer_to_file()
        if self._wav_file_path:
            with open(self._wav_file_path, "ab") as stream:
                stream.write(data)
        elif isinstance(self.output_buffer, BytesIO):
            self.output_buffer.write(data)
        else:
            raise ValueError("WAV writer is closed")
        self.bytes_written += len(data)
        return b""

    def _spill_wav_buffer_to_file(self) -> None:
        """Take ownership of the scratch file before writing anything to it."""
        if not isinstance(self.output_buffer, BytesIO):
            raise ValueError("WAV writer is closed")
        try:
            fd, self._wav_file_path = tempfile.mkstemp(prefix="tts_wav_pcm_", suffix=".pcm")
            try:
                stream = os.fdopen(fd, "wb")
            except Exception:
                os.close(fd)
                raise
            with stream:
                stream.write(self.output_buffer.getbuffer())
            self.output_buffer.close()
            self.output_buffer = None
            logger.warning(
                f"StreamingAudioWriter WAV buffer spilled to disk after exceeding {self.max_in_memory_bytes} bytes"
            )
        except Exception as exc:
            self.close()
            logger.error(f"Failed to spill WAV buffer to temp file; exception_type={_safe_exception_label(exc)}")
            raise

    def _wav_chunks(self) -> Generator[bytes, None, None]:
        """Emit a PCM16 RIFF header and stream the original spool directly."""
        path = self._wav_file_path
        if self._wav_finalizing or (path is None and self.output_buffer is None):
            return
        self._wav_finalizing = True
        try:
            source: BinaryIO
            if path:
                source = open(path, "rb")
                self.output_buffer = source
            elif isinstance(self.output_buffer, BytesIO):
                source = self.output_buffer
            else:
                raise ValueError("WAV writer is closed")
            size = source.seek(0, os.SEEK_END)
            source.seek(0)
            stride = self.channels * 2
            if size > 0xFFFFFFFF - 36 or size % stride:
                raise ValueError("Invalid PCM byte count for WAV")
            yield struct.pack(
                "<4sI4s4sIHHIIHH4sI",
                b"RIFF",
                36 + size,
                b"WAVE",
                b"fmt ",
                16,
                1,
                self.channels,
                self.sample_rate,
                self.sample_rate * stride,
                stride,
                16,
                b"data",
                size,
            )
            while chunk := source.read(self._wav_chunk_size):
                yield chunk
        finally:
            if self.output_buffer is not None:
                self.output_buffer.close()
                self.output_buffer = None
            if path and self._wav_file_path:
                try:
                    os.remove(path)
                except OSError as exc:
                    logger.debug("Error removing temp WAV file; exception_type={}", _safe_exception_label(exc))
                self._wav_file_path = None

    def _finalize_wav(self) -> bytes:
        """Explicit full-response convenience path."""
        return b"".join(self._wav_chunks())

    def _finalize_wav_from_file(self) -> bytes:
        """Retain the file-backed full-response entry point."""
        return self._finalize_wav()


class AudioNormalizer:
    """Normalizes audio data for consistent output"""

    def normalize(self, audio_data: np.ndarray, target_dtype=np.int16) -> np.ndarray:
        """
        Normalize audio data to target dtype with proper scaling.

        Args:
            audio_data: Input audio as numpy array (typically float32)
            target_dtype: Target data type (default int16)

        Returns:
            Normalized audio array
        """
        if audio_data.dtype == target_dtype:
            return audio_data

        # Handle float to int16 conversion
        if audio_data.dtype in [np.float32, np.float64]:
            # Clip to [-1, 1] range
            audio_data = np.clip(audio_data, -1.0, 1.0)

            if target_dtype == np.int16:
                # Scale to int16 range
                return (audio_data * 32767).astype(np.int16)
            elif target_dtype == np.int32:
                # Scale to int32 range
                return (audio_data * 2147483647).astype(np.int32)

        # Handle int to float conversion
        elif target_dtype in [np.float32, np.float64]:
            if audio_data.dtype == np.int16:
                return audio_data.astype(target_dtype) / 32767.0
            elif audio_data.dtype == np.int32:
                return audio_data.astype(target_dtype) / 2147483647.0

        # Default: just cast
        return audio_data.astype(target_dtype)


#
# End of streaming_audio_writer.py
#######################################################################################################################
