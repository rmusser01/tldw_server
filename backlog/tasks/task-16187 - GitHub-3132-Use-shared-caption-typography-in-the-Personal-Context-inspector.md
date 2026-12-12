---
id: TASK-16187
title: 'GitHub #3132: Use shared caption typography in the Personal Context inspector'
status: Done
labels:
- frontend
- accessibility
- github-3132
references:
- https://github.com/rmusser01/tldw_server/issues/3132
- https://github.com/rmusser01/tldw_server/pull/4601
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Complete the N25 typography migration for the Chat inspector Personal Context and project instructions sections. Move metadata, proposal controls, and instruction excerpts onto the shared caption scale and keep long identifiers readable at narrow widths.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Personal Context and project instructions use the shared 12 px caption token for text and controls.
- [x] #2 Long scope identifiers and instruction names fit the inspector with the full text available.
- [x] #3 Runtime toggle and proposal review controls continue to work.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. This uses the existing caption scale inside the Chat workbench inspector governed by ADR-151 (Docs/ADR/151-webui-chat-workbench-consolidation-and-offline-shell.md). Use the theme's text-on-tint color on the enabled Runtime badge to keep its contrast at or above 4.5:1.

Based on remote dev at 6aa66903be. The caption regression failed before the change. All 33 focused tests passed across five suites. Chromium verified 12 px captions, at least 4.5:1 contrast on the tested text, long scope and file labels fitting, and keyboard runtime toggling and proposal editing at 320 px and 900 px in light and dark themes. Scoped ESLint and whitespace checks passed. TypeScript reported the same 32 diagnostics as dev. Bandit found no Python files in scope.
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
