---
id: TASK-16873
title: Check the shared type scale across both Chat and Notes clients (#3132)
status: Done
labels:
- frontend
- accessibility
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Only Knowledge currently rejects pixel font sizes in the dev guard. Reuse the existing Chat and Notes colour scan to check typography across the same source files, including WebUI and extension shells. Migrate the last two sidebar labels.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Surface offending font literals with file and line in the existing Chat and Notes guard without rescanning sources.
- [x] #2 Use named caption and uppercase label styles on the server chat state and Pinned heading and verify both clients.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. Extend the existing Chat and Notes Knowledge guard within the lightweight frontend checks of ADR-106. The repo-wide report in ADR-098 remains advisory. bunx vitest run --maxWorkers=2 drift-rules drift-cli drift-report Sidebar.server-only-history antd-theme.accessibility chat-notes-color-classes.guard.test.ts passed 290 tests. Before migration the same scan reported both Sidebar.tsx literals across 584 inputs. Playwright Chrome with a seeded pinned server chat and both clients' Tailwind output at 320/375/768/1024/1920 verified 12px status, 11px uppercase label, keyboard selection and no overflow. Shared UI lint, strict and scoped TypeScript, strict ratchet, copy lint and 5 tests, diff checks passed. No Python or documentation changes needed.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Check hardcoded pixel font sizes in every Chat and Notes colour scan without a second parser pass. Sidebar server states and Pinned use shared type tokens.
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
