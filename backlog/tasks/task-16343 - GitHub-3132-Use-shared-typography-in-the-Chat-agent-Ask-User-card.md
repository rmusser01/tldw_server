---
id: TASK-16343
title: 'GitHub #3132: Use shared typography in the Chat agent Ask-User card'
status: Done
labels:
- frontend
- accessibility
- github-3132
references:
- https://github.com/rmusser01/tldw_server/issues/3132
- https://github.com/rmusser01/tldw_server/pull/4739
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Apply the N25 type and control scale to the Ask-User card in the composer. Keep long questions, choices, and explanations readable at narrow widths.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 The Ask-User card uses shared body and caption roles, tabular countdown text, and compact 32 px controls.
- [x] #2 Long questions, choices, and descriptions wrap in the narrow composer. The choice inputs and submit control show keyboard focus.
- [x] #3 Verify native choice controls, custom replies, and stale and expired states with synthetic prompts and a mock response handler.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. ADR-140 governs Ask-User attempt fencing and ADR-151 governs the adaptive Chat workbench. The presentation update follows those decisions. Base 7afe0a73fc93d020aaea2fb8e8a35a0a94ef4442.
The Ask-User card uses shared body and caption typography, tabular countdown text, and 32 px option rows and response controls. Long questions, choices, and descriptions wrap in the composer. Choice and response controls have visible keyboard focus.

The new Vitest assertions failed on the dev base, and Chrome reproduced clipped questions and choices at 320 px. All 20 focused tests and scoped ESLint passed after the update. Chrome fixture checks passed at 320 px and 760 px in both themes, with additional cases for multi-select, free text alone, stale and expired requests, and an empty decision slot. The checks used synthetic prompts and a mock response handler.

The UI type checker reports the same 32 diagnostic messages as the dev base. One existing diagnostic in the shared test file moved three lines. Bandit completed on the touched scope and reported zero Python lines. The shared test patches from PRs #4703 and #4714 apply cleanly. The requester waived the human change summary.
Renumbered before publication because PR #4711 already uses TASK-16341. Rebased the Ask-User branch on dev at a14e5fb3fcf1d27cea33869aa69a34192d15ed37.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
<!-- SECTION:FINAL_SUMMARY:END -->

## Definition of Done
<!-- DOD:BEGIN -->
- [x] #1 Acceptance criteria completed
- [x] #2 Tests or verification recorded
- [x] #3 Documentation updated when relevant
- [x] #4 Bandit run for touched code when applicable or document non-code/environment skip
- [ ] #5 Final summary added
- [x] #6 Known skips or blockers documented
<!-- DOD:END -->
