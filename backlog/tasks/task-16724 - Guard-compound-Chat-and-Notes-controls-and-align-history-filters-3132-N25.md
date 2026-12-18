---
id: TASK-16724
title: Guard compound Chat and Notes controls and align history filters (#3132 N25)
status: Done
labels:
- frontend
- design-system
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
The scale guard misses Ant Radio.Button, Input.Password, Input.Search and Segmented, allowing Chat history filters to override the shared radius.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Cover named, aliased and namespace Ant controls without flagging multiline inputs, groups or shadowed symbols.
- [x] #2 Align Chat history filter corners with the shared control radius while retaining touch targets.
- [x] #3 Verify the scale and drift checks and rendered Chat history controls.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. Extends existing AST checks and applies the shared radius without changing tokens or behavior.
ADR required: no. The new fixture initially missed six violations. Extending the guard exposed ChatSidebar.tsx:851. Chrome Playwright using the extracted Radio.Group JSX and generated Tailwind measured 6px before and 8px plus 12px custom after at 320 and 1024px, 44 and 32px tall respectively, no label overflow and keyboard selection worked. Vitest run --maxWorkers=1 chat-notes-color-classes.guard.test.ts drift-rules.test.ts drift-report.test.ts drift-tokens.test.ts drift-cli.test.ts ChatSidebar.coordinator.test.tsx passed 234 tests. Final rerun of the first two suites passed 116 tests. Shared UI lint 7030 files, scoped and strict frontend tsc, strict ratchet 34 files, node --check and git diff --check passed. No Python changes for Bandit.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Use the shared radius for Chat history filters. Recognize Ant Design radio buttons, search and password fields and segmented controls in named and namespace imports without treating containers or multiline fields as single-line controls.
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
