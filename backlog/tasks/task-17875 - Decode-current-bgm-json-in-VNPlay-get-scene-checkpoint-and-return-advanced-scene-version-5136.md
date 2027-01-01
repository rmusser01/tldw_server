---
id: TASK-17875
title: Decode current_bgm_json in VNPlay get_scene_checkpoint and return advanced
  scene_version (#5136)
status: Done
labels:
- vn-play
- bugfix
- data-loss
- retro-review
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Remediate critical and important findings from retroactive review of PR #5136: decode and validate current_bgm_json in VNPlayRepository.get_scene_checkpoint (preventing silent BGM wipe on every incremental step and 100% session_restored checkpoint rejection), return advanced_state.scene_version at all 5 VNPlayService sites, validate scene_version int/non-bool and session.deleted=0, close cursor in find_parent_choice_event_id, and add full SceneState checkpoint round-trip tests.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 get_scene_checkpoint decodes and validates current_bgm_json and rejects undecoded *_json fields
- [x] #2 session_restored checkpoints are reused instead of falling back to full replay
- [x] #3 All 5 VNPlayService call sites return advanced_state.scene_version
- [x] #4 Regression tests cover full SceneState round-trip including current_bgm and static gates pass
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Fixed VNPlayRepository.get_scene_checkpoint to decode and validate current_bgm_json, reject undecoded *_json fields and boolean/non-int scene_version, filter session.deleted=0, close cursor in find_parent_choice_event_id, and return advanced_state.scene_version at all 5 VNPlayService call sites (#5136). Verified 15/15 test_vn_play_event_windows.py + 56/56 test_vn_play_api.py, 0 new ruff/mypy/guard/bandit findings. ADR required: no (bugfix within existing VNPlay checkpoint projection).
<!-- SECTION:FINAL_SUMMARY:END -->

## Definition of Done
<!-- DOD:BEGIN -->
- [ ] #1 Acceptance criteria completed
- [ ] #2 Tests or verification recorded
- [ ] #3 Documentation updated when relevant
- [ ] #4 Bandit run for touched code when applicable or document non-code/environment skip
- [ ] #5 Final summary added
- [ ] #6 Known skips or blockers documented
<!-- DOD:END -->
