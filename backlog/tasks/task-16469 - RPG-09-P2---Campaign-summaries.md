---
id: TASK-16469
title: RPG 09 P2 - Campaign summaries
status: Done
labels:
- rpg
- P2
dependencies:
- TASK-16468
references:
- Docs/superpowers/plans/2026-12-15-rpg-gameplay.md
- Docs/Design/RPG-gameplay.md
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Preserve narrative memory through reviewable summaries of committed play.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Generate and edit a recap grounded in a defined range of session events.
- [x] #2 Carry accepted summaries into later context with provenance and bounded size.
- [x] #3 Test empty histories, regeneration, stale summaries and exclusion of pending changes.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
RPG gameplay roadmap step 9 of 12. Dependencies track the requested delivery order.
ADR assessment: No new architecture decision. Existing ADR-345 governs the event baseline, ADR-069 governs API types and ADR-325 the UI. Plan: Docs/superpowers/plans/2026-12-15-rpg-gameplay.md. Design: Docs/Design/RPG-gameplay.md.
ADR required: no. Uses the existing per-owner event log, ADR-345 replay boundary, ADR-069 API types and ADR-325 frontend checks. Verification: Nine reducer and recap tests, authenticated draft/accept test and six UI cases passed. Ruff and runtime Bandit clean. OpenAPI paths and fingerprint regenerated.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Local drafts summarize up to 100 committed events. The owner edits and accepts them. The four most recent ranges are available on continuation with source provenance.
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
