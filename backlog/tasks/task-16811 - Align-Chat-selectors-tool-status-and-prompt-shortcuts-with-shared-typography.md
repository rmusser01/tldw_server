---
id: TASK-16811
title: Align Chat selectors, tool status and prompt shortcuts with shared typography
status: Done
labels:
- frontend
- accessibility
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Complete #3132 N25 for CharacterSelect, ModelSelect, McpToolSelector and prompt selectors. Improve long labels and keyboard actions.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Replace arbitrary text sizes with the existing heading, control and caption roles.
- [x] #2 Preserve keyboard controls and keep long tool and prompt labels readable in narrow panels.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. Apply existing Chat type roles and control sizes. Keep ADR-098 reporting advisory.
Four red assertions, then Vitest 193 passed in 12 suites. Shared UI lint, strict TS project and ratchet, scoped TypeScript and diff checks passed. Playwright in Chrome at 320, 390 and 1280 px verified long tool names, role sizes, Enter, Escape, Tab and Space, separate select and clear buttons and reset. Used real MCP selector and extracted character trigger with Ant Design. Bandit found no Python.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Adopted shared type roles in Chat selectors. Wrapped tool descriptions, source badges and prompt actions. Named the character picker independently of Clear and exposed menu state.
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
