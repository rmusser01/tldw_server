"""Local keyword spotting and audio for the optional Persona Live companion."""

from __future__ import annotations

import argparse
import asyncio
import io
import json
import logging
import os
import tempfile
import time
from collections.abc import Iterable
from contextlib import contextmanager
from pathlib import Path

import aiohttp

from .persona import CompanionError, Detector, client, once, routes, server_origin

RATE = 16000
BLOCK = 4096
OUTPUT_GRACE_SECONDS = 3
log = logging.getLogger(__name__)


def spotter(model: Path, phrases: Iterable[str]) -> Detector:
    """Compile local English BPE keywords. Each new stream discards all old audio."""
    import numpy as np
    import sentencepiece as sp
    import sherpa_onnx

    files = {}
    for part in ("encoder", "decoder", "joiner"):
        matches = list(model.glob(f"{part}-*.int8.onnx"))
        if len(matches) != 1:
            raise ValueError(f"Expected exactly one {part} int8 model in {model}")
        files[part] = str(matches[0])

    tokenizer = sp.SentencePieceProcessor(model_file=str(model / "bpe.model"))
    labels = {}
    lines = []
    seen = set()
    for index, phrase in enumerate(phrases):
        ids = tuple(tokenizer.encode(phrase.upper()))
        if not ids or tokenizer.unk_id() in ids or ids in seen:
            raise ValueError(f"Ambiguous or unsupported keyword: {phrase}")
        seen.add(ids)
        label = f"route{index}"
        labels[label] = phrase
        lines.append(" ".join(tokenizer.id_to_piece(i) for i in ids) + f" @{label}")
    # The native constructor takes a file, not an in-memory keyword list.
    with tempfile.TemporaryDirectory() as directory:
        keywords = Path(directory) / "keywords.txt"
        keywords.write_text("\n".join(lines) + "\n", encoding="utf-8")
        engine = sherpa_onnx.KeywordSpotter(tokens=str(model / "tokens.txt"), keywords_file=str(keywords), **files)

    def new_stream():
        stream = engine.create_stream()

        def detect(block: bytes) -> str:
            samples = np.frombuffer(block, dtype="<i2").astype(np.float32) / 32768
            stream.accept_waveform(RATE, samples)
            while engine.is_ready(stream):
                engine.decode_stream(stream)
                label = engine.get_result(stream)
                if label:
                    return labels[label]
            return ""

        return detect

    return new_stream


def check_wav(detector: Detector, wav: Path) -> str:
    """Offline diagnostic: no server, microphone, or authentication."""
    import soundfile as sf

    detect = detector()
    with sf.SoundFile(wav) as source:
        if source.channels != 1 or source.samplerate != RATE:
            raise ValueError("Expected a 16 kHz mono recording")
        for samples in source.blocks(blocksize=BLOCK, dtype="int16"):
            match = detect(samples.astype("<i2", copy=False).tobytes())
            if match:
                return match
    return detect(bytes(RATE * 2))


@contextmanager
def microphone():
    """One bounded queue per stream; never reuse the detector's audio for a command."""
    import sounddevice as sd

    loop = asyncio.get_running_loop()
    queue = asyncio.Queue(maxsize=4)

    def offer(data: bytes) -> None:
        if queue.full():
            queue.get_nowait()
            data = b""
        queue.put_nowait(data)

    def callback(data, frames, timing, status):
        loop.call_soon_threadsafe(offer, b"" if status else bytes(data))

    async def read() -> bytes:
        data = await asyncio.wait_for(queue.get(), 2)
        if not data:
            raise CompanionError("Microphone overflow")
        return data

    try:
        with sd.RawInputStream(samplerate=RATE, blocksize=BLOCK, channels=1, dtype="int16", callback=callback):
            yield read
    except sd.PortAudioError as exc:
        raise CompanionError("Microphone unavailable") from exc


def _play(data, rate: int) -> None:
    import sounddevice as sd

    try:
        sd.play(data, samplerate=rate, blocking=False)
        stream = sd.get_stream()
        try:
            deadline = time.monotonic() + len(data) / rate + OUTPUT_GRACE_SECONDS
            while stream.active:
                if time.monotonic() >= deadline:
                    stream.abort()
                    raise CompanionError("Audio output timed out")
                time.sleep(0.02)
        finally:
            stream.close()
    except sd.PortAudioError as exc:
        raise CompanionError("Audio output unavailable") from exc


def cue() -> None:
    """Signal that server preparation and wake acceptance both completed."""
    import numpy as np

    t = np.arange(1920) / RATE
    _play((0.15 * np.sin(2 * np.pi * 740 * t) * np.hanning(t.size)).astype("float32"), RATE)


def play(data: bytes) -> None:
    import soundfile as sf

    try:
        with sf.SoundFile(io.BytesIO(data)) as source:
            if not (
                1 <= source.channels <= 2
                and 8000 <= source.samplerate <= 48000
                and 0 < source.frames <= source.samplerate * 120
            ):
                raise CompanionError("Invalid speech duration or format")
            samples = source.read(dtype="float32")
            # libsndfile estimates MP3 length for streams without a seek table.
            if not len(samples) or (source.format != "MP3" and len(samples) != source.frames):
                raise CompanionError("Truncated speech")
            rate = source.samplerate
    except sf.LibsndfileError as exc:
        raise CompanionError("Cannot decode the spoken reply") from exc
    _play(samples, rate)


async def run(origin, mapping, detector: Detector) -> None:
    async with client(os.getenv("TLDW_API_KEY", ""), os.getenv("TLDW_TOKEN", "")) as http:
        delay = 2
        while True:
            try:
                await once(http, origin, mapping, detector, microphone, play, cue)
                delay = 2
            except (CompanionError, aiohttp.ClientError, asyncio.TimeoutError) as exc:
                # Avoid logging request headers, transcripts, or server bodies.
                reason = str(exc) if isinstance(exc, CompanionError) else type(exc).__name__
                log.warning("Disarmed: %s. Checking again in %ds", reason, delay)
                await asyncio.sleep(delay)
                delay = min(delay * 2, 30)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path, help="JSON file with server, model_dir and routes")
    parser.add_argument("--check-wav", type=Path, help="Test a local recording without connecting")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    try:
        config = json.loads(args.config.read_text(encoding="utf-8"))
        mapping = routes(config["routes"])
        origin = server_origin(config["server"])
        model = args.config.parent / config["model_dir"]
        detector = spotter(model, mapping)
        if args.check_wav:
            key = check_wav(detector, args.check_wav)
            if not key:
                parser.error("No wake phrase detected")
            print(f"Matched {key}: {mapping[key].persona_id}")
            return
        asyncio.run(run(origin, mapping, detector))
    except KeyboardInterrupt:
        log.info("Stopped")
    except ImportError as exc:
        parser.error(f"Install tldw-voice-assistant[persona]: {exc}")
    except (KeyError, ValueError, OSError, RuntimeError, TypeError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
