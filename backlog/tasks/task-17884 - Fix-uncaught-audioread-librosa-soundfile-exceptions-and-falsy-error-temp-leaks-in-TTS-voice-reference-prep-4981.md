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
Addressed pre-push review 84b91fa9: replaced eager importlib.import_module in _audio_codec_exceptions with sys.modules.get lookups, added EOFError/wave.Error, guarded requirements.get('max_duration', 30.0) fixing test_tts_audio_utils.py KeyError, ensured non-empty _validate_waveform error fallback, and added unit tests for temp-file write-failure cleanup, LibrosaError/SoundFileError handling, and uppercase WAV mono PCM FFmpeg args. Verified 76/76 pytest (test_tts_audio_utils.py + test_voice_reference_processing.py), ruff 0, mypy 0, guard PASS, bandit 0.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Remediated PR #4981 Critical & Important voice-reference processing defects and addressed all pre-push review findings: caught loaded audioread/librosa/soundfile codec exceptions via sys.modules.get without eager imports, added EOFError/wave.Error, guarded requirements.get('max_duration', 30.0), added temp-file write cleanup and None guards in higgs/vibevoice/chatterbox adapters, normalized target_format case for mono PCM WAV FFmpeg args, and added regression tests. Verified 76/76 pytest, ruff 0, mypy 0, guard PASS, bandit 0.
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
