"""Optional integration checks use the upstream model's bundled recordings."""

import os
from pathlib import Path

import pytest
from tldw_voice_assistant import persona_wake as wake


@pytest.mark.skipif(not os.getenv("TLDW_KWS_MODEL"), reason="needs GigaSpeech model and example WAVs")
def test_real_spotter():
    model = Path(os.environ["TLDW_KWS_MODEL"])
    detector = wake.spotter(model, ["light up", "lovely child"])
    for i, expected in enumerate(["light up", "lovely child"]):
        assert wake.check_wav(detector, model / f"test_wavs/{i}.wav") == expected


def test_playback_decodes_mono(monkeypatch):
    import io

    import numpy as np
    import soundfile as sf

    audio = io.BytesIO()
    sf.write(audio, np.full(1600, 0.5), 16000, format="WAV")
    output = []
    monkeypatch.setattr(wake, "_play", lambda data, rate: output.append((data.shape, rate)))
    wake.play(audio.getvalue())
    assert output == [((1600,), 16000)]


def test_mp3_frame_count_can_be_an_estimate(monkeypatch):
    from unittest.mock import MagicMock

    import numpy as np
    import soundfile as sf

    decoder = MagicMock(format="MP3", frames=38082, channels=1, samplerate=24000)
    decoder.read.return_value = np.zeros(38016, dtype="float32")
    decoder.__enter__.return_value = decoder
    monkeypatch.setattr(sf, "SoundFile", lambda data: decoder)
    output = []
    monkeypatch.setattr(wake, "_play", lambda data, rate: output.append(len(data)))
    wake.play(b"mp3")
    assert output == [38016]


def test_invalid_audio_rejected():
    with pytest.raises(wake.CompanionError):
        wake.play(b"broken")


def test_mic_is_closed_on_cancel(monkeypatch):
    import asyncio

    import sounddevice as sd

    closed = []

    class Stream:
        def __init__(self, **kwargs):
            self.callback = kwargs["callback"]

        def __enter__(self):
            self.callback(b"sample", 3, None, None)

        def __exit__(self, *exc):
            closed.append(True)

    monkeypatch.setattr(sd, "RawInputStream", Stream)

    async def listen():
        with wake.microphone() as read:
            assert await read() == b"sample"
            raise asyncio.CancelledError()

    with pytest.raises(asyncio.CancelledError):
        asyncio.run(listen())
    assert closed == [True]
