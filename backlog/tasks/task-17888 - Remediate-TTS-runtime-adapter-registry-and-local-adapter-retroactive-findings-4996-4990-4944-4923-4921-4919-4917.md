---
id: TASK-17888
title: 'Remediate TTS runtime, adapter registry, and local adapter retroactive findings
  (#4996, #4990, #4944, #4923, #4921, #4919, #4917)'
status: Done
labels:
- bug
- tts
- retro-review
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Remediate live retroactive Important findings across 7 merged TTS PRs (#4996, #4990, #4944, #4923, #4921, #4919, #4917). ADR required: no (bugfixes within existing TTS adapter/registry/runtime boundaries).
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Fix supervise_cli cancellation/drain hang and cached_custom_voice dual-lease TTL expiry in pocket_tts_cpp_runtime.py (#4996)
- [x] #2 Fix EVICTED adapter health/initializing snapshot reporting (#4990) and disable verify_api_key_on_init probe on per-request override adapters (#4944) in adapter_registry.py
- [x] #3 Fix PocketTTS streaming voice_path premature unlink before deferred stream iteration in pocket_tts_adapter.py (#4923)
- [x] #4 Wrap inner encode() generator with contextlib.aclosing in echo_tts_adapter.py (#4921)
- [x] #5 Add claimed-run skipping, full-coverage exit, and effective-rule deduplication in phoneme_overrides.py (#4919)
- [x] #6 Offload VoiceStyleCache.clear() off the asyncio event loop in supertonic_adapter.py and supertonic2_adapter.py (#4917)
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Pre-push review 21d75648 fixes applied: set _initialized=False/_status before _cleanup_resources in base.py _release_evicted_model/close, guaranteed diagnostics cancel in supervise_cli finally, preserved TTSInvalidVoiceReferenceError in pocket_tts_adapter stream(), expanded regression tests.
PR #6027 review fixes: replaced assert with FileNotFoundError in Engine.stream (clearing tautology_suspect), replaced FakeCache/ContendedCache with SimpleNamespace + default-arg binding (clearing stub_injection and ruff B023), and added PocketTTS temp voice-ref unlink & TTSInvalidVoiceReferenceError preservation regression test.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Fixed 7 TTS adapter retroactive review issues (#4996, #4990, #4944, #4923, #4921, #4919, #4917): pocket_tts_cpp_runtime supervise_cli child-reap ordering + bounded drain timeout + dual-lease cache handling, adapter_registry verify_api_key_on_init default on credentials_resolved overrides + EVICTED/initializing snapshot status, pocket_tts_adapter streaming temp-voice lifecycle inside stream(), echo_tts_adapter contextlib.aclosing for encode() and stream_audio_chunks(), phoneme_overrides dedup + claimed-span skipping, and Supertonic/Supertonic2 off-loop style cache cleanup. ADR required: no (bug fixes preserving existing contracts). Verified: 97/97 pytest, ruff 9 files 0, guard PASS, bandit 0, mypy 7 files 0.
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
