---
id: TASK-17908
title: 'Remediate retro Important findings for Persona, VN Assets, Visuals, and Slides
  (#5365 #5341 #5323 #5214 #5213 #5202 #5200 #5044)'
status: Done
labels:
- retro-remediation
- persona
- vn
- slides
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Remediate 14 live Important code review findings across 8 retroactively reviewed Persona, VN Assets, Visuals, and Slides PRs (#5365, #5341, #5323, #5214, #5213, #5202, #5200, #5044). ADR required: no — localized bugfixes, input validation, DB lifecycle, and regression tests within existing architectures.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 #5365: Guard DB reads before unlink in visual_jobs_worker, unlink files in importer _cleanup_created_pack, fix legacy recovery stage==completed/preview==completed crash window, and add race/replace_draft tests.
- [x] #2 #5341: Avoid unauthenticated AuthNZ DB fan-out on /api/v1/vn/vn-capabilities, register route_map policy, and isolate get_db_pool in test_vn_capabilities_api.py.
- [x] #3 #5323: Make iter_target_packs conflict scanning keyset-stable and O(N) instead of mutable OFFSET pagination.
- [x] #4 #5214: Release PG ChaCha transaction before slow LLM slide generation and clamp client max_source_chars to SLIDES_MAX_SOURCE_CHARS.
- [x] #5 #5213: Add cold _starter_by_id and custom-fixture cache isolation tests in test_persona_visual_starter_loading.py.
- [x] #6 #5202: Run renderer_type/manifest_version/top-level validation before sprite-specific _check_animation_sequences in Persona/visuals.py.
- [x] #7 #5200: Guard malformed preferences_json in PG keyed live session query and wrap persona.py session activation with run_quiescent_operation.
- [x] #8 #5044: Reject bool/float slot counts in VN importer._create_slot and validate non-negative variant_count when item_limit is None in VNAssetPacks_DB.create_slot.
- [x] #9 Targeted pytest, ruff/mypy ratchets, suppression guard, Bandit, and pre-push code review pass.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Pre-push review (fdebe35b) fixed all 1 Critical + 5 Important + 3 Minor items: updated test_slides_api.py::test_slides_chat_history_empty_and_overflow for clamped server limits, added lock+generation guard and SQLite inode token to VNPolicyProfileStore cache, added ASCII-digit guard in VNPackImporter._create_slot, tested non-index-0 cold starter lookup, added #5365 concurrent publish race + file cleanup test, mutated last_modified between keyset pages in #5323 test, updated RG route_map pattern to /api/v1/vn/vn-capabilities*. 49/49 targeted + existing tests passed.
Neon review fixes: removed shadowed by_tag.vn-capabilities entry (passes rg_route_map_lint), removed list_persona_visual_pack_summaries_keyset delegation from CharactersRAGDB and probed db.persona_state_store directly in preview.py (passes surface & delegated_callers ratchets), hoisted single live_claims import in persona_state_store.py (0 new upward imports), extracted _fetch_visible_profile_summaries in VNPolicy_DB to avoid double initialize() on cache miss, replaced persona_ep endpoint monkeypatch with real cancellation-drain test and resolved YAML path via __file__. Verified pytest, 0 endpoint patches, guard=0, ruff=0, TQT=None.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Remediated all 14 Important findings across #5365, #5341, #5323, #5214, #5213, #5202, #5200, #5044. 137 passed / 0 failed (plus 3/3 manifest_assets), ruff/mypy ratchets 0 new, suppression guard passed, Bandit 0 changed-line hits.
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
