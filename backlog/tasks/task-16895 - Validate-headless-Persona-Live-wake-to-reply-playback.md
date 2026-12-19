---
id: TASK-16895
title: Validate headless Persona Live wake-to-reply playback
status: Done
labels:
- persona
- live-voice
- wake
- validation
references:
- Docs/ADR/046-persona-live-conversation-and-voice-runtime.md
- https://github.com/rmusser01/tldw_server/issues/1510
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Validate the existing Persona Live protocol with a headless client against the latest remote dev. Establish the audio and session contract for the planned multi-persona local wake companion.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Verify the remote dev revision and exercise an authenticated owned session through voice configuration, preparation, and native wake acceptance.
- [x] #2 Submit post-wake audio without the trigger phrase and observe a correlated transcript and spoken response.
- [x] #3 Reassemble the server audio, exercise local playback, and record providers, substitutions and remaining coverage.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no for this validation. ADR path: Docs/ADR/046-persona-live-conversation-and-voice-runtime.md. This tests the existing authenticated Persona Live boundary; the production companion design will assess any new durable decisions separately.
Remote dev matched b57e7aa8d5ef66c5ff7fb846c03559a43d5d9fa0 at the start and near the end of the Dec 4 validation. Ran the full application at this revision on loopback using an isolated single-user SQLite database. The headless client sent X-API-KEY in HTTP and WebSocket headers. An unauthenticated WebSocket was rejected with HTTP 403.
Created an owned Persona Live session, sent voice_config, waited for VOICE_READY, then injected native_companion wake_activation frames. An unconfigured phrase was rejected and the saved phrase was accepted. Streamed 4.29 seconds of synthetic eSpeak audio as mono 16 kHz PCM16 in 4096-sample chunks. The post-wake fixture contained no wake phrase. Whisper base transcribed the command and server VAD committed it with commit_source=vad_auto. Ollama qwen2.5:0.5b replied 'A blue note book is ready.' Both events and the TTS headers matched the submitted turn ID. Session Stop returned HTTP 200.
Reassembled four ordered Kokoro ONNX MP3 chunks (af_heart, 25,388 bytes). ffprobe reported MP3, mono, 24 kHz and 1.584 seconds. ffmpeg decoded the file and measured a -7.2 dB peak. SHA-256 c43b8bda208a1a36f7c522b984d14377a6803eb513b35c05222ffb6acdff8dcc. afplay, ffplay with Core Audio, and afplay launched in the desktop user session each exceeded a 12-second timeout. Audible playback remains unverified. Both test services were stopped.
Focused verification: nine tests passed with python -m pytest -q tldw_Server_API/tests/Persona/test_persona_ws.py -k wake. The headless probe used real STT, Chat and TTS, with synthetic command input and an injected wake event. No production code changed. Bandit is not applicable to the Backlog-only commit. Real microphone detection, multiple-persona routing and remote TLS remain outside this probe.
Repeated the headless turn against dev f0dee67293eb6e5c272fb88b4578bfaed840bf57. The focused wake tests passed again (9 passed, 106 deselected). The saved reply matched the SHA-256 above. Both test services were stopped after the run.
Playback follow-up: afplay stalled in Core Audio device initialization even for a system sound. Restarting coreaudiod alone did not resolve it. On retry, powerd was running and system_profiler reported MacBook Pro Speakers as the default two-channel output at 48 kHz. afplay -v 0.40 played the saved 1.584-second reply and exited 0 after 2.87 seconds. This verifies local playback via the physical output device, not acoustic measurement or the cause of the earlier stall.
Renumbered from TASK-16027 because dev already uses that ID for the Evaluations execution ownership ADR. The validation scope and results are unchanged.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Verified the headless Persona Live turn from injected wake activation through server VAD, transcription, reply generation and local playback of the reassembled Kokoro MP3 on MacBook Pro speakers. This validates the protocol with synthetic post-wake input; live microphone wake detection, multi-persona routing and remote TLS remain outside scope.
<!-- SECTION:FINAL_SUMMARY:END -->

## Definition of Done
<!-- DOD:BEGIN -->
- [x] #1 Acceptance criteria completed
- [x] #2 Tests or verification recorded
- [x] #3 Documentation updated when relevant
- [x] #4 Bandit run for touched code when applicable or document non-code/environment skip
- [x] #5 Final summary added
- [x] #6 Known skips or blockers documented
<!-- DOD:END -->
