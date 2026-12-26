---
id: TASK-16507
title: RPG - Require an explicit events array for no-change GM outcomes in direct
  mode
status: Done
labels:
- rpg
- webui
- ai
dependencies:
- TASK-16505
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Both direct JSON replies in the TASK-16505 timing experiment omitted events. Clarify the model instructions and example while preserving strict parsing, rules and the check protocol.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Exercise examples for both initial and post-check outcomes and reject a missing events field.
- [x] #2 Verify the fixed prompt with real model output before replay.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Plan Docs/superpowers/plans/2026-12-16-rpg-gm-inference.md. ADR required: no. Preserve the response schema and acceptance boundary. Verify the example against the parser for an initial turn and after a recorded check.
Two tests failed when the last JSON example was only a proposal. The revised example passed both parser checks and both uncached model trials in 6.522 and 6.958 seconds, each with a valid empty events array. Strict parsing retained. All 273 frontend tests and scoped ESLint, Prettier and TypeScript checks passed. Bandit is Python-only. Evidence and plan results in Docs/superpowers/evidence/TASK-16506/README.md.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Made no-change outcomes explicit and confirmed the model produces complete, parseable conclusions in the replay.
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
