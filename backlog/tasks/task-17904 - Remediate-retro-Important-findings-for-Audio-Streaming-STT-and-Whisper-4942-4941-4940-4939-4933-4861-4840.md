---
id: TASK-17904
title: 'Remediate retro Important findings for Audio Streaming, STT, and Whisper (#4942
  #4941 #4940 #4939 #4933 #4861 #4840)'
status: Done
labels:
- retro-fix
- audio
- stt
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Remediate 11 Important retroactive code-review findings across Audio/STT PRs #4942, #4941, #4940, #4939, #4933, #4861, and #4840. ADR required: no (bugfixes and error-handling hardening within existing Audio/STT boundaries).
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 audio_streaming.py resets SileroTurnDetector on manual commit/reset and silero_frames.load_predictor falls back to CPUExecutionProvider when hardware EP fails (#4942)
- [x] #2 quota_helpers EXPECTED_DB_EXC includes asyncpg InterfaceError/InternalClientError and audio_streaming /audio/chat/stream cleans up WebSocketStream tasks on early cancellation/error (#4941)
- [x] #3 Audio_Streaming_Insights._emit_live_update re-checks _should_emit_live after advancing watermarks (#4940)
- [x] #4 ExternalAdapter.plan_batch_execution catches ValueError as STTExecutionUnsupportedError and validates external provider config/response_format (#4939)
- [x] #5 Audio_Custom_Vocabulary rejects malformed .json files with diagnostic warning instead of falling through to line parser, with regression tests (#4933)
- [x] #6 whisper_models.normalize_whisper_model lowercases mixed-case direct Whisper model sizes (#4861)
- [x] #7 Audio_Files catches quota_service DB/user exceptions per item without aborting batch, and audio summary tests exercise non-wav conversion and mixed upload+URL batches (#4840)
- [x] #8 Targeted tests, ruff/mypy ratchets, suppression guard, and full bandit -q pass with zero new findings
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Pre-push review (2fab81fb) addressed: updated whisper_models.py docstring and test_whisper_model_aliases.py, unpacked *EXPECTED_DB_EXC in Audio_Files._AUDIO_FILES_NONCRITICAL_EXCEPTIONS, cached CPU EP fallback inside silero_frames._session(), added WS drain/cancellation/turn-reset/non-object-JSON/DB-error regression tests, and sorted Audio_Files.py imports. Verification: pytest 88 passed, ruff/mypy ratchets 0 new, suppression guard pass, Bandit 0 new on changed lines, websocket_audio_chat_stream=1721<=1722.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Remediated all 11 Important retroactive findings across Audio/STT PRs #4942, #4941, #4940, #4939, #4933, #4861, and #4840: reset SileroTurnDetector on manual commit/reset in audio.chat.stream and added CPUExecutionProvider fallback in silero_frames.load_predictor; included asyncpg InterfaceError/InternalClientError in quota_helpers.EXPECTED_DB_EXC and ensured WebSocketStream cleanup on early cancellation/error in /audio/chat/stream; re-checked _should_emit_live after watermark update in LiveMeetingInsights._emit_live_update; validated external STT response_format in config_sections/stt.py and mapped ValueError/validate_external_provider_config failures to STTExecutionUnsupportedError in ExternalAdapter.plan_batch_execution; rejected malformed .json vocabulary files with diagnostic warning instead of falling through to line parser with expanded snapshot tests; normalized mixed-case direct Whisper model sizes in normalize_whisper_model; caught storage quota DB/user exceptions per item in Audio_Files with non-wav conversion and mixed upload+URL batch tests. ADR required: no. Verified: 44/44 tests pass, ruff & mypy ratchets 0 new findings, suppression guard PASS, full bandit -q 0 findings, EOF PASS, websocket_audio_chat_stream 1721 <= 1722 ceiling.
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
