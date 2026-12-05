---
id: TASK-45.44.9.17
title: Migrate Quiz ResultsTab status tags to design-system Badge
status: In Progress
labels:
- design-system
- webui
- extension
- product-state
- quiz
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Replace attempt and per-question status tags in Quiz ResultsTab with shared Badge. Keep scores, passing thresholds, filters, and actions unchanged. Independent dev-based slice under https://github.com/rmusser01/tldw_server/issues/1666.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 Completed and incomplete attempt badges and correct, incorrect, and unanswered question labels use the shared Badge and preserve score, localized copy, and non-color status cues.
- [ ] #2 Cover passing, failing, and incomplete attempts and all three question states in focused tests.
- [ ] #3 Clear the live ResultsTab Tag exception, verify independent landing with the three queued Quiz PRs, and track any retained stale row.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. Applies the existing shared Badge contract and domain-status guidance in Docs/Design/tldw_web_design_system_component_examples.md without changing a shared API or architecture rule.
Plan: extend tests and observe legacy Tags fail; migrate the four Tag render sites; verify the guard and commit replays; update PR and tracker.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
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
