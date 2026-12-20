---
id: TASK-16519
title: Cover Chat and Notes client entry points and nested styling props in color
  lint (#3132)
status: Done
labels:
- frontend
- ci
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
CC-12 must catch missing theme utilities in both clients, including static panel and icon classes and named colors with bracketed opacity. Retain the advisory design drift policy.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Check shared Chat and Notes and each client's own page and shell classes against the appropriate Tailwind configuration.
- [x] #2 Exercise static nested class props, bracketed opacity, unknown colors and false positives with automated tests.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. Extends the existing CC-12 utility check while retaining ADR-098's advisory drift policy. bunx vitest run --maxWorkers=1 chat-notes-color-classes.guard.test.ts drift- passed 194 tests. Both clients' Tailwind output checked and node scripts/verify-design-system-drift.mjs --output /private/tmp/colors519/report.json completed 4150/4150 files with advisory findings. python -m pytest -q tldw_Server_API/tests/CI/test_frontend_required_workflow.py -k chat_and_notes passed 2 tests. Shared UI lint, strict TS, strict ratchet, scoped TS, copy lint and five tests and diff checks passed. No Python or runtime UI changes.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Check each client's own pages and entry points along with shared Chat and Notes classes. Cover nested styling props, HTML classes, Ant Design slots and named colors with numeric bracketed opacity.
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
