---
id: TASK-15859
title: Open Model Playground configuration from narrow viewports
status: Done
labels:
- webui
- accessibility
- model-playground
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
TASK-15723.8 documented an active configuration toggle with a permanently hidden panel below 1024 px. The current web and extension component still has the same desktop-only panel. Preserve the saved desktop sidebar, and give mobile and tablet users an explicit, keyboard-accessible way to edit the same parameters.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 At 390 and 640 pixels keyboard users can open the labeled configuration controls, edit a parameter, close, and resume from the trigger.
- [x] #2 At 1280 pixels the persisted desktop choice works; resizing does not duplicate the controls or open a modal on first mobile visit. Both themes retain visible keyboard focus.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
The input controls and preference already exist. Reuse the shared configuration panel and Ant Design drawer below the existing desktop breakpoint. This change follows the current responsive shell design and adds no architecture rule.
At dev c5549047dd, Chromium activated the toggle twice at 390 px, returned to its expanded state and still found Configuration hidden. On the corrected shared panel, three real Chromium workflows passed at 390, 640 and 1280 px. Light and dark emulation covered keyboard editing of Temperature, Escape, trigger focus, reopening and retention. Desktop reload and resizing preserved the stored preference. An additional focus trace confirmed correct return when dismissing during and after the opening animation. The browser used the WebUI test session and no model invocation. All 31 Model Playground component tests, full WebUI TypeScript, scoped ESLint and git diff --check passed. Bandit scanned zero Python lines in the TypeScript scope.
Published against dev in https://github.com/rmusser01/tldw_server/pull/3825. Product commit 7fc0878855.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Phones and tablets can open the same model parameters as desktop in a named, keyboard-accessible drawer. The existing desktop preference stays independent. Native browser verification covers both responsive paths, a real parameter edit and focus after dismissal.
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
