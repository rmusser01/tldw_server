---
id: TASK-17905
title: 'Remediate retro Important findings for TTS, Voice Manager, and Audiobooks
  (#4983 #4982 #4980 #4954 #4926 #4925 #4924)'
status: Done
labels:
- retro-remediation
- tts
- audiobooks
- voice-manager
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Remediate live retroactive code-review Important findings across 7 TTS, Voice Manager, and Audiobooks PRs (#4983, #4982, #4980, #4954, #4926, #4925, #4924). Note: #4980 concrete adapter config=None calls across 16 adapters are tracked separately until open TTS adapter PRs #6027 and #6023 merge to avoid merge conflicts. ADR required: no (targeted bugfixes and regression tests preserving existing architecture).
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Audiobook subtitle cross-destination fallback never hard-deletes or 400/409s on corrupt fallback and handles concurrent KeyError/FileNotFoundError/DatabaseError (#4983)
- [x] #2 CollectionsDatabase skips oversized >2048B audiobook project_id during backfill and catches non-critical errors in _index_audiobook_settings (#4982)
- [x] #3 TTSInputValidator bounds text in validate_structure under default config and bounds/validates data-URI prefix in _decode_base64_payload (#4980)
- [x] #4 tts_history_cleanup_service opens MediaDatabase with existing_only=True so no empty SQLite files or thread-local FDs leak (#4954)
- [x] #5 AudioSpool handles short unbuffered writes, SpeechOutput preserves .ready on transient os.link OSError, and tts_jobs_worker skips write_failed history on tts_dispatch_lease_lost (#4926)
- [x] #6 VoiceManager validates pcm_s16le codec for wav in _matches_voice_target and rolls back storage/metadata/registry/files on post-registration error or cancellation (#4925)
- [x] #7 TTSServiceV2 catches VoiceProcessingError on Qwen3/Fish S2 metadata calls and VoiceManager._reconcile_recording handles persistence/validation errors cleanly (#4924)
- [x] #8 All targeted unit tests, ruff/mypy ratchets, suppression guard, Bandit, and pre-push code review pass
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Pre-push review (8ca1f02e) addressed: fixed _reconcile_recording fallback object-identity drop, wrapped upload_voice rollback in single atomic await_owned_worker with pre-await flags and SQLite/BackendDatabaseError suppression, caught UnicodeDecodeError and avoided in-place metadata mutation in audiobooks.py, allowed RFC 2397 empty mediatype in _DATA_URI_PREFIX_RE, replaced tautological #4926 test with real _handle_tts_job test, parametrized #4983 fallback over missing/escape/conflict/non-UTF-8, and added cold/warm persisted-previous + Qwen3 save-error tests.
Neon review fixes: converted both #4983 subtitle tests to use real CollectionsDatabase(7) with USER_DB_BASE_DIR (0 endpoint monkeypatches on audiobooks.py), fixed dead _jobs_manager patch to JobManager in tts_jobs_worker test, added exact_match missing-file prune KeyError + custom provider max_text_length + embedded comma + uppercase data-URI + pcm_s16le positive control coverage, made RFC 2397 data-URI prefix matching case-insensitive in tts_validation.py. Verified 18 passed, 0 endpoint patches, guard=0, ruff=0, TQT=None.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Remediated 14 Important retro findings across 7 TTS, Voice Manager, Audiobooks, and Collections DB PRs (#4983, #4982, #4980, #4954, #4926, #4925, #4924). Note: #4980 concrete adapter config=None calls across 16 adapters remain deferred until open TTS adapter PRs #6027/#6023 merge. ADR required: no. Verified: 68 pytest passed, ruff/mypy ratchets 0 new, suppression guard pass, Bandit 0 new on changed lines.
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
