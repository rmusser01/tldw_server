---
id: TASK-16702
title: Enforce theme-aware inline control radii in Chat and Notes (#3132 N25)
status: Done
labels:
- frontend
- design-system
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
The CI guard catches named and arbitrary rounded utilities but inline styles and CSS property utilities can bypass the user’s theme. Apply the same control policy to resolved declarations.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Report fixed inline and arbitrary-property corner radii on controls, including fixed 8px that ignores custom themes.
- [x] #2 Preserve token styles, joined flat edges, unrelated content, nested selectors and overridden props.
- [x] #3 Verify both client scans, drift reporting and frontend gates.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. Extends the existing design-system guard to resolved React and Tailwind declarations without changing the theme or the report format. Three new assertions failed before implementation. From apps/packages/ui, ./node_modules/.bin/vitest run --maxWorkers=1 chat-notes-color-classes.guard.test.ts drift-rules.test.ts drift-cli.test.ts drift-report.test.ts drift-tokens.test.ts passed 216/216. bunx vitest run chat-notes-color-classes.guard.test.ts passed 23/23. node --test scripts/check-chat-notes-copy.test.mjs passed 16/16 and full English copy lint passed. Both scripts passed node --check. Shared lint, strict tsc, TS ratchet and git diff --check passed. python -m pytest -q tldw_Server_API/tests/CI/test_frontend_required_workflow.py tldw_Server_API/tests/CI/test_path_classifier.py passed 139/140. Reproduced test_every_moved_endpoint_file_still_enables_e2e on exported origin/dev ad9ed9255e6 for seven backend Chat modules. No classifier changes. Verified each shared locale, Notes component, drift script and guard test path enables frontend CI. Lint only, no rendered surface changed. Runtime values, percentages and relative expressions beyond rem remain outside fixed length detection. No Python changes for Bandit.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Report fixed control corner declarations that override theme settings, including numeric React values and Tailwind property utilities. Preserve theme variables, flat joined corners and descendant styles.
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
