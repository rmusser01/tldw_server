---
id: TASK-16390
title: 'GitHub #3132: Align standard Ant Design control heights'
status: Done
labels:
- frontend
- design-system
- accessibility
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Bring shared Ant Design controls into the 28/32/40 px standard height scale for the WebUI and extension. Preserve the existing compact size preference.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Resolve small, medium, and large Ant Design controls to 28, 32, and 40 px in standard layouts.
- [x] #2 Preserve existing compact heights and cover the shared theme contract with a regression test.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
N25 sets the standard control heights. Both frontend shells consume buildAntdThemeConfig. Ant Design derives a 24 px small token from its 32 px base. Set the existing override for standard layouts and continue to use the library compact algorithm for compact layouts. No ADR is needed because the change applies the established control scale through the existing shared theme builder.
Issue: https://github.com/rmusser01/tldw_server/issues/3132. Verified 227 theme tests. Chromium measured real Ant Design Button, Input, and Select controls at 28/32/40 px in standard layouts, with compact dimensions identical to dev in light and dark modes. Scoped ESLint reported zero findings. Shared UI typecheck exactly matched the 12 pre-existing dev diagnostics. Bandit cannot scan TypeScript; this change contains no Python. The existing issue records the control scale.
Draft PR: https://github.com/rmusser01/tldw_server/pull/4229.
Rebased #4229 onto fefbdfe348. Renumbered from TASK-16013 because dev uses that ID for another task. New ID TASK-16390. Reviewed the Ant Design control height mapping and accessibility checks. 146 tests and scoped ESLint passed. No Python code changed.
Confirmed PR #4229 merged into dev at ebb322ac6c0. Checked the compact exception and default controlHeightSM. From apps/packages/ui, ./node_modules/.bin/vitest run antd-theme.accessibility passed 153 tests as part of the 485-test #3132 rerun. ADR required: no. Retains the existing theme density contract.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Shared Ant Design controls use a 28 px small token in default and comfortable layouts. Medium and large stay at 32 and 40 px. The compact layout continues to use the Ant Design compact algorithm.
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
