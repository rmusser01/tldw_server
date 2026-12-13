---
id: TASK-16397
title: 'GitHub #3132: Announce Chat model switches in the shared live region'
status: Done
labels:
- frontend
- accessibility
- github-3132
references:
- https://github.com/rmusser01/tldw_server/issues/3132
- https://github.com/rmusser01/tldw_server/pull/4590
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Complete the N24 model-switch slice of GitHub #3132. Send the existing translated confirmation for the one-click recovery switch to the persistent shared polite live region. Keep keyboard focus on the model selector once the switch control disappears.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 The one-click model switch sends one confirmation with the replacement model and provider to the shared polite region.
- [x] #2 Keyboard focus returns to the model selector after the switch and a repeat switch produces a fresh announcement.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
The picker uses the existing app-shell live region within the Chat composer boundary (Docs/ADR/151-webui-chat-workbench-consolidation-and-offline-shell.md). No new ADR is needed.

The keyboard regression failed before the migration. All 41 model-picker tests passed, including the real Playground recovery flow. The broader Chat run passed 181 of 188 tests. All seven failures reproduced with the original dev frontend in the Regenerate, slash command, note mention, thread search, and harness suites. Chromium verified repeat announcements and focus return at 360 px and 900 px. Scoped ESLint and whitespace checks passed. The shared UI type check reported the same 32 diagnostics as dev. Bandit found no Python files in scope.

The checks ran from base 6e2303f2e4. The newer dev base 99212859ba has the same frontend tree.
Rebased #4590 onto c2debac59f. Renumbered from TASK-16183 because dev uses that ID for another task. New ID TASK-16397. Verified selector focus, model switch announcements and app-shell live regions. All 7 tests and scoped ESLint passed with a single React instance. No Python code changed.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Returning focus to the model picker and announcing the selected model and provider lets keyboard and screen reader users confirm each switch. Repeat announcements use the existing shared polite region.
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
