# tldw Voice Assistant SDK (Python)

Python SDK for connecting to tldw_server voice assistant with real-time audio streaming support.

## Installation

```bash
# Basic installation
pip install tldw-voice-assistant

# With audio support (sounddevice, numpy)
pip install tldw-voice-assistant[audio]

# With Porcupine wake word support
pip install tldw-voice-assistant[wakeword]

# With OpenWakeWord support (open source)
pip install tldw-voice-assistant[openwakeword]

# Voice Assistant audio and wake engines
pip install tldw-voice-assistant[audio,wakeword,openwakeword]
```

## Headless Persona Live

Run `tldw-persona-wake` on the computer with the microphone and speakers.
This opt-in foreground process uses Persona Live, not the Voice Assistant
endpoint below. It does not install a service or change browser wake settings.

1. In a virtual environment, run `python -m pip install "./sdks/python[persona]"`
   from the repo root. Use a platform with Sherpa-ONNX, SoundFile and PortAudio
   support (macOS, Windows or Linux). On Linux install the system PortAudio library
   if needed. Grant the terminal microphone access and select default input/output
   devices supporting 16 kHz mono capture and speaker playback.
2. Download and extract the [English GigaSpeech keyword model](https://github.com/k2-fsa/sherpa-onnx/releases/download/kws-models/sherpa-onnx-kws-zipformer-gigaspeech-3.3M-2024-01-01.tar.bz2).
   Keep the int8 models, `tokens.txt` and `bpe.model` together. No models are
   downloaded at runtime. See [Sherpa keyword spotting](https://k2-fsa.github.io/sherpa/onnx/kws/index.html).
3. Use [persona.example.json](persona.example.json) as your local configuration.
   Set `model_dir` relative to that file or use an absolute path. Set each route to
   a real profile ID and a phrase saved in that profile's Persona Garden trigger
   phrases. Add multiple routes for aliases. Punctuation and case do not distinguish
   phrases. The defaults are STT `base` and TTS `tldw` / `af_heart`; override `stt`
   and `tts` per route to match your working Persona Live setup. The server needs
   Persona enabled and a configured chat provider, STT and speech output.
4. Set **one** of `TLDW_API_KEY` or `TLDW_TOKEN` (bearer token) in the process
   environment, never in the JSON or URL. Use a bare server origin. Off loopback,
   HTTPS and WSS with verified certificates are required. Redirects are refused.
   HTTP is only for literal loopback addresses or `localhost` (pinned to 127.0.0.1).
5. Start `tldw-persona-wake persona.json`. Say one configured phrase, **wait for the
   short tone**, then say the command. The first preparation can take longer while
   the server loads models. Pause for server VAD. The microphone closes on commit
   or after ten seconds, when the client requests a manual commit. A server stop
   or stalled upload aborts capture without sending a manual commit. The reply
   plays once before local detection resumes. Press Ctrl+C to stop.

The client checks authenticated Live availability before listening and every five
seconds while idle (three-second request timeout). Failure closes the mic and starts
retries with a two to thirty second backoff. Temporary audio device failures also
trigger a retry. Stalled output is aborted three seconds after the expected end
of playback. Idle samples stay on device. A match
creates and focuses a new session, which can change the focused Buddy. Only after
voice preparation and server acceptance does a fresh microphone stream send PCM.
The server can process and retain commands under its existing policies. The client
does not confirm tools or save recordings. It requests session stop on exit from a
turn; after a network failure check Persona Live for an unclosed session.

To check recognition **without connecting or opening the mic**, run
`tldw-persona-wake persona.json --check-wav sample.wav` with 16 kHz mono audio.
For a reproducible check use the model's `test_wavs/0.wav` with phrase `Light Up`
and `test_wavs/1.wav` with `Lovely Child`. For the SDK suite install the `dev`
extra as well, set `TLDW_KWS_MODEL` to the extracted directory, and run
`python -m pytest -c sdks/python/pyproject.toml sdks/python/tests`.

## Quick Start

### Basic Text Commands

```python
import asyncio
from tldw_voice_assistant import VoiceAssistantClient, VoiceAssistantConfig

async def main():
    config = VoiceAssistantConfig(
        ws_url="ws://localhost:8000/api/v1/voice/assistant",
        token="your-api-key",
    )

    client = VoiceAssistantClient(config)

    @client.on_action_result
    def on_result(result):
        print(f"Response: {result.response_text}")

    async with client:
        await client.send_text("search for machine learning")
        await asyncio.sleep(3)  # Wait for response

asyncio.run(main())
```

### Audio Streaming

```python
import asyncio
from tldw_voice_assistant import VoiceAssistantClient, VoiceAssistantConfig
from tldw_voice_assistant.audio import AudioCapture, AudioPlayer

async def main():
    config = VoiceAssistantConfig(
        ws_url="ws://localhost:8000/api/v1/voice/assistant",
        token="your-api-key",
    )

    client = VoiceAssistantClient(config)
    capture = AudioCapture(sample_rate=16000)
    player = AudioPlayer()

    # Handle TTS playback
    @client.on_tts_chunk
    def on_tts(chunk):
        player.add_chunk(chunk.data, format=chunk.format)

    @client.on_action_result
    def on_result(result):
        print(f"Response: {result.response_text}")

    # Stream audio to server
    @capture.on_data
    def on_audio(audio):
        if client.is_connected:
            asyncio.create_task(client.send_audio(audio))

    async with client:
        capture.start()
        print("Speak now... (Ctrl+C to stop)")

        try:
            await asyncio.sleep(10)  # Record for 10 seconds
        finally:
            capture.stop()
            await client.commit()  # Signal end of speech
            await asyncio.sleep(3)  # Wait for response

asyncio.run(main())
```

### Wake Word Detection

```python
import asyncio
import numpy as np
import openwakeword
from openwakeword.model import Model

from tldw_voice_assistant import VoiceAssistantClient, VoiceAssistantConfig
from tldw_voice_assistant.audio import AudioCapture

async def main():
    # Initialize wake word model
    openwakeword.utils.download_models()
    oww_model = Model()

    config = VoiceAssistantConfig(
        ws_url="ws://localhost:8000/api/v1/voice/assistant",
        token="your-api-key",
    )

    client = VoiceAssistantClient(config)
    capture = AudioCapture(sample_rate=16000)

    is_listening = False

    @capture.on_data
    def on_audio(audio):
        nonlocal is_listening

        if not is_listening:
            # Check for wake word
            predictions = oww_model.predict(audio)
            for scores in predictions.values():
                if any(s > 0.5 for s in scores):
                    print("Wake word detected!")
                    is_listening = True
                    break
        else:
            # Stream to server
            asyncio.create_task(client.send_audio(audio))

    async with client:
        capture.start()
        print("Listening for wake word...")

        try:
            while True:
                await asyncio.sleep(1)
        finally:
            capture.stop()

asyncio.run(main())
```

## API Reference

### VoiceAssistantConfig

```python
@dataclass
class VoiceAssistantConfig:
    ws_url: str              # WebSocket URL
    token: str               # Auth token (JWT or API key)
    stt_model: str = "parakeet"      # STT model
    stt_language: str = None         # Language code
    tts_provider: str = "kokoro"     # TTS provider
    tts_voice: str = "af_heart"      # TTS voice
    tts_format: str = "mp3"          # Audio format
    sample_rate: int = 16000         # Sample rate
    session_id: str = None           # Resume session
    auto_reconnect: bool = True      # Auto-reconnect
    max_reconnect_attempts: int = 5  # Max retries
    reconnect_delay: float = 1.0     # Reconnect delay
    debug: bool = False              # Debug logging
```

### VoiceAssistantClient

#### Methods

| Method | Description |
|--------|-------------|
| `connect()` | Connect to the server |
| `disconnect()` | Disconnect from the server |
| `send_audio(data)` | Send audio data (bytes or numpy array) |
| `commit()` | Signal end of utterance |
| `cancel()` | Cancel current operation |
| `send_text(text)` | Send text command |
| `subscribe_to_workflow(run_id)` | Subscribe to workflow |
| `cancel_workflow(run_id)` | Cancel workflow |

#### Event Decorators

| Decorator | Callback Signature |
|-----------|-------------------|
| `@on_connected` | `() -> None` |
| `@on_disconnected` | `(reason: str) -> None` |
| `@on_transcription` | `(result: TranscriptionResult) -> None` |
| `@on_intent` | `(result: IntentResult) -> None` |
| `@on_action_result` | `(result: ActionResult) -> None` |
| `@on_tts_chunk` | `(chunk: TTSChunk) -> None` |
| `@on_tts_end` | `() -> None` |
| `@on_state_change` | `(state, previous) -> None` |
| `@on_error` | `(error: VoiceError) -> None` |
| `@on_workflow_progress` | `(progress: WorkflowProgress) -> None` |
| `@on_workflow_complete` | `(complete: WorkflowComplete) -> None` |

### AudioCapture

```python
capture = AudioCapture(
    sample_rate=16000,
    channels=1,
    blocksize=4096,
    device=None,  # Use default
)

@capture.on_data
def on_audio(audio: np.ndarray):
    # Float32 audio samples
    pass

@capture.on_level
def on_level(level: float):
    # Audio level (0.0 - 1.0)
    pass

capture.start()
# ... later
capture.stop()

# List available devices
devices = AudioCapture.list_devices()
```

### AudioPlayer

```python
player = AudioPlayer(
    sample_rate=22050,
    device=None,  # Use default
)

@player.on_start
def on_start():
    print("Started playing")

@player.on_end
def on_end():
    print("Finished playing")

# Add streaming chunks
player.add_chunk(audio_bytes, format="mp3")

# Or play complete audio
player.play(audio_bytes, format="mp3", blocking=True)

# Volume control
player.set_volume(0.8)

player.stop()
```

## Raspberry Pi Setup

For optimal performance on Raspberry Pi:

```bash
# Install system dependencies
sudo apt-get update
sudo apt-get install python3-pip portaudio19-dev

# Install SDK with audio support
pip3 install tldw-voice-assistant[audio,openwakeword]
```

### Example systemd service

Create `/etc/systemd/system/voice-assistant.service`:

```ini
[Unit]
Description=tldw Voice Assistant
After=network.target

[Service]
Type=simple
User=pi
WorkingDirectory=/home/pi
ExecStart=/usr/bin/python3 -m tldw_voice_assistant.examples.wake_word \
    --url ws://your-server:8000/api/v1/voice/assistant \
    --token YOUR_API_KEY \
    --engine openwakeword
Restart=always

[Install]
WantedBy=multi-user.target
```

```bash
sudo systemctl daemon-reload
sudo systemctl enable voice-assistant
sudo systemctl start voice-assistant
```

## Wake Word Options

### Porcupine (Proprietary, Free Tier Available)

- Better accuracy
- Multiple languages
- Requires access key from [Picovoice Console](https://console.picovoice.ai/)

```bash
pip install pvporcupine
```

### OpenWakeWord (Open Source)

- Free and open source
- Good accuracy
- English only (currently)

```bash
pip install openwakeword
```

## Requirements

- Python 3.9+
- websockets
- For audio: sounddevice, numpy
- For wake word: pvporcupine or openwakeword

## License

MIT
