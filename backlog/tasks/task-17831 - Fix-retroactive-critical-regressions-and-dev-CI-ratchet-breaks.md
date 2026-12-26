---
id: TASK-17831
title: Fix retroactive critical regressions and dev CI ratchet breaks
status: Done
labels:
- bug
- ci
- retro-review
- backend
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Remediate critical runtime bugs, test regressions, and CI layering/env-read ratchet breaks surfaced by retroactive code reviews on dev (#5542 VNPlay BGM checkpoint decode, VN_Scripts layering, hide_sprite blank slot; #5522 config->startup_logging layering and config_paths env reads; #5507 Prototype_Workspaces env reads; #5447 test_gateway_store_ownership SQLAlchemy Connection bind; #5412 test_skill_mcp_integration UserCommandBuckets fixture; #5408 test_buffered_audio_frames stub kwargs; #5500 test_conversation_enrichment_operation_lifecycle message_store calls). ADR required: no — bug fixes and ratchet compliance within existing architectural boundaries.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 VNPlayRepository.get_scene_checkpoint decodes current_bgm_json and preserves BGM across turns; blank hide_sprite slot_key clears sprites
- [x] #2 Layering violations core.config->core.startup_logging and core.VN_Scripts->services are eliminated
- [x] #3 Env-read ratchet violations in core/config_paths.py and core/Prototype_Workspaces/jobs.py are eliminated
- [x] #4 Broken tests from #5447, #5412, #5408, and #5500 pass deterministically on dev
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Verified: 99/99 targeted pytest tests (VNPlay, Skills MCP, TTS buffered frames, DB_Management enrichment) + new VNPlay BGM checkpoint/blank hide_sprite test + 11/11 test_gateway_store_ownership (with app provider init); ruff diff-ratchet 0 new; mypy diff-ratchet 0 new; bandit 0 findings; core.VN_Scripts->services and core.config->startup_logging layering violations eliminated; core/config_paths.py and core/Prototype_Workspaces/jobs.py env-read violations eliminated; TLDW_ENV_FILE and TLDW_ENV_FILE_EXCLUSIVE documented in Env_Vars.md.
Pre-push review fix: extracted VN_Scripts.audio._default_generated_files_repo and updated test_published_script_cues_survive_replay_and_restore (2/2 passed, ruff diff-ratchet 17 files 0 new).
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Remediated retroactive critical regressions and CI ratchet breaks from #5542, #5522, #5507, #5447, #5412, #5408, and #5500 across VNPlay, config/logging, Prototype_Workspaces, MCP_unified tests, Skills, TTS, and DB_Management tests, plus documented TLDW_ENV_FILE/TLDW_ENV_FILE_EXCLUSIVE in Env_Vars.md. ADR required: no — bug fixes and ratchet compliance within existing boundaries.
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
