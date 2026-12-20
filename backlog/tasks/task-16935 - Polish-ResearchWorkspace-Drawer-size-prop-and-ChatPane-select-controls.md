---
id: TASK-16935
title: Polish ResearchWorkspace Drawer size prop and ChatPane select controls
status: Done
labels:
- ui
- research-workspace
- polish
dependencies:
- TASK-16066
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Use the supported Drawer size prop for EvidenceDrawer. Keep the native arrow on the ChatPane response style and answer length controls and remove the extra background chevron supplied by the forms plugin.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Replace deprecated Drawer width prop in ResearchWorkspace (EvidenceDrawer.tsx) with size or styles.wrapper.width without triggering AntD deprecation warnings
- [x] #2 Use appearance-auto and bg-none on both selects so each shows one native arrow with room for the label.
- [x] #3 Pass the UI regressions and backlog checks. Verify no new TypeScript or ESLint findings against dev.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Live visual UAT in Chromium/Electron webview revealed native <select> still renders its native arrow alongside @tailwindcss/forms' SVG background-image chevron even with appearance-none. Updated Response style and Answer length selects to appearance-auto bg-none pl-2.5 pr-2 py-1.5 so every browser renders exactly one native dropdown caret, updated ChatPane.stage3.test.tsx assertions, re-verified 2/2 Vitest files (55/55 tests) pass, and visually confirmed single clean caret in live browser screenshot.
Reviewed #5934 against dev at 6eb2c81b782. Both UI files passed all 55 tests. An isolated Chromium page using the shipped Tailwind configuration, exact class names and Ant Design drawer props showed a single native arrow for each select and a 480 px drawer without a deprecation warning. The full shared UI typecheck matched all 69 existing dev errors byte for byte. The four changed files matched all 14 ESLint warnings. The requester approved these unchanged findings. Bandit does not apply to the UI and task-only diff. No new ADR is needed under ADR-145. Corrected the prior unrelated dependency to TASK-16066.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Use size={480} on the evidence drawer. Both ChatPane selects retain the native arrow with appearance-auto and drop the forms plugin background with bg-none. Tests cover drawer warnings, anchored highlights and select styling.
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
