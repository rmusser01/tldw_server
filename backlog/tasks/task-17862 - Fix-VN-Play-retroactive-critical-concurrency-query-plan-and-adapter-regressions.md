---
id: TASK-17862
title: Fix VN_Play retroactive critical concurrency, query-plan, and adapter regressions
status: Done
labels:
- bug
- vn-play
- retro-review
- backend
references:
- tldw_Server_API/app/core/VN_Play/service.py
- tldw_Server_API/app/core/VN_Play/adapters.py
- tldw_Server_API/app/core/DB_Management/VNPlay_DB.py
- tldw_Server_API/app/core/DB_Management/VNPolicy_DB.py
- tldw_Server_API/tests/VN_Play/test_vn_play_retro_regressions.py
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Remediate critical and important VN_Play regressions surfaced by retroactive code reviews (#5299 C1/I1/I2, #5305 SQLite index regressions, #5370 adapter context/quota/blank-setting handling). ADR required: no — bug fixes and index-use restoration within existing boundaries.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 All six VN_Play script-action callers honor _validate_restore_can_start replayed response without running unlocked duplicate mutations (#5299 C1)
- [x] #2 _validate_restore_can_start surfaces terminal failed/abandoned action errors after lock contention and restore_* methods derive previous_scene_version from locked client_scene_version (#5299 I1/I2)
- [x] #3 VNPlay_DB.list_events_for_branch_nodes and VNPolicy_DB.get_profile_snapshots restore SQLite index/PK seeks (#5305)
- [x] #4 VN_Play adapters propagate llm_call_context, preserve LLMQuotaExceededError, and fall back on blank provider/model settings (#5370)
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Verified: pytest tldw_Server_API/tests/VN_Play/ (280 existing + 4 new retro regressions = 284 passed), ruff diff-ratchet 0 new, mypy diff-ratchet 0 new, guard_python_suppressions_and_todos PASS, check_shard_coverage PASS, bandit 0 findings across touched files.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Fixed #5299 C1/I1/I2 (replay return in all 6 script-action callers, terminal action error reporting in _validate_restore_can_start, locked previous_scene_version in restore_*), #5305 SQLite index/PK seeks in VNPlay_DB and VNPolicy_DB, and #5370 adapter llm_call_context/LLMQuotaExceededError/blank-setting handling with regression tests. ADR required: no — bug fixes within existing VN_Play boundaries.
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
