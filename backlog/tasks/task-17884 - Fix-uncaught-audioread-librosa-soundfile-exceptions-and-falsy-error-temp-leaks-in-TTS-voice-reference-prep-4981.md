---
id: TASK-17884
title: Fix uncaught audioread/librosa/soundfile exceptions and falsy-error temp leaks
  in TTS voice reference prep (#4981)
status: Done
labels:
- backend
- tts
- retro-review
- critical
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Remediate Critical and Important retroactive code review findings from PR #4981: include optional audioread.exceptions.DecodeError, librosa.util.exceptions.LibrosaError, and soundfile.SoundFileError in TTS/audio_utils.py _AUDIO_PROCESS_EXCEPTIONS so decode/resample errors reach the FFmpeg fallback or fail closed instead of crashing with HTTP 500; ensure _process_voice_reference always returns a truthy error string (str(exc) or type(exc).__name__) and guard ChatterboxAdapter, HiggsAdapter, and VibeVoiceAdapter against processed_audio is None and temp-file write leaks. ADR required: no (bugfix and error-handling hardening inside existing TTS audio_utils and adapters).
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 TTS/audio_utils.py catches audioread DecodeError/NoBackendError, librosa LibrosaError, and soundfile SoundFileError so FFmpeg fallback and fail-closed validation work cleanly
- [x] #2 _process_voice_reference never returns (None, '') on empty-message exceptions, and Chatterbox/Higgs/VibeVoice guard processed_audio is None and unlink temp files on write failure
- [x] #3 Finiteness check runs before int16 cast, WAV format check is case-insensitive, compatible WAV skips redundant librosa decode, and regression tests + ruff/mypy/guard/Bandit pass
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Remediated Critical and Important retroactive code review findings from PR #4981. Added _audio_codec_exceptions() in TTS/audio_utils.py including optional audioread.exceptions.DecodeError (base of NoBackendError), librosa.util.exceptions.LibrosaError, and soundfile.SoundFileError across validation, conversion, segment extraction, resampling, and voice-reference preparation so codec errors reach the FFmpeg fallback or fail closed instead of escaping as HTTP 500. Ensured _process_voice_reference and validate_audio always return truthy error strings (str(exc) or type(exc).__name__) and hardened ChatterboxAdapter, HiggsAdapter, and VibeVoiceAdapter to check (error or processed_audio is None) and unlink temp files on write failure. Also checked finiteness before int16 cast, made WAV target_format check case-insensitive, bounded FFmpeg fallback max_output_bytes, and skipped redundant librosa decode for already-compatible WAVs. ADR required: no. Verification: 25/25 unit tests passed in test_voice_reference_processing.py, ruff diff-ratchet (5 files, 0 findings), mypy diff-ratchet (4 files, 0 new), suppression guard PASS, Bandit 0 findings.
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
