---
id: TASK-16385
title: Use plain Notes excerpts in command palette results
status: Done
labels:
- frontend
- notes
- search
references:
- https://github.com/rmusser01/tldw_server/issues/3132
- https://github.com/rmusser01/tldw_server/pull/4218
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Apply the shared Markdown line formatter to the complete server-selected Notes excerpt in the command palette for #3132.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Plain Markdown styling around server match segments is removed from the displayed excerpt.
- [x] #2 The displayed excerpt keeps the server match text, using the original excerpt if formatting would remove a match.
- [x] #3 Search requests, navigation and tolerant handling of excerpt segments still pass their tests.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. The command palette reuses the existing plain preview formatter for the server-bounded, unhighlighted Notes excerpt. Plan: test markup across match segments and matches within link targets, then verify both the provider and the shared formatter.
Verification: 120 focused tests passed across the command palette, Notes search and shared formatter. Scoped ESLint reported zero findings. Shared typecheck matches the 12 existing dev diagnostics and Bandit found no Python in the touched scope.
Rebased #4218 onto fefbdfe348. Renumbered from TASK-16008 because dev uses that ID for another task. New ID TASK-16385. Verified the plain-text preview retains Markdown matches in command search. 5 tests and scoped ESLint passed. No Python code changed.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Formatted server-selected Notes excerpts with the shared Markdown line formatter. The command palette keeps the original excerpt whenever formatting would hide matched text.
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
