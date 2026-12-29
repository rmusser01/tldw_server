---
id: TASK-16384
title: Use plain Chat tool choice labels across both surfaces
status: Done
labels:
- frontend
- chat
- accessibility
references:
- https://github.com/rmusser01/tldw_server/issues/3132
- https://github.com/rmusser01/tldw_server/pull/4217
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Apply the #3132 glossary to Chat tool selection in the full-page composer and extension side panel.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Chat exposes the tools action and active settings with plain labels and explains the server tools in help text.
- [x] #2 Both surfaces display Auto, Always, and Off for the existing tool request choices.
- [x] #3 Visible labels, accessible names, and English extension locale messages agree.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. This applies the approved Chat glossary within the existing controls and translation namespaces. Plan: update focused control expectations, update displayed and accessible copy, and verify the request choice mapping and locale parity.
Verification: 156 focused Chat tests passed, including request choice values and keyboard dismissal. All 12 English mirror messages match their sources. Scoped ESLint matches the five existing dev warnings and shared UI typecheck matches the 12 existing diagnostics. Bandit found no Python in the touched scope.
Rebased #4217 onto 4fc7b4b34d. Renumbered from TASK-16007 because dev uses that ID for another task. New ID TASK-16384. Reviewed the shared tool choice labels, accessibility text, disabled states and extension controls. Kept the ACP owner messages through two locale conflicts and checked all 12 changed messages against their English sources. 51 tests and scoped ESLint passed. No Python code changed.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Aligned tool choice wording in the full Chat page and side panel. The selectors show Auto, Always, and Off. The toolbar, accessible names, and help identify the tools in plain language.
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
