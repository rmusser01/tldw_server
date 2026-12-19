---
id: TASK-16803
title: 'GitHub #3132: Use shared typography in Chat rail section headings'
status: Done
labels:
- frontend
- accessibility
- github-3132
references:
- https://github.com/rmusser01/tldw_server/issues/3132
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Apply the N25 type scale to shared Chat rail headings. Let long section titles wrap and keep the disclosure chevrons visible at narrow rail widths.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 The shared rail heading uses the body typography role. Disclosure buttons keep their 44 px minimum height.
- [x] #2 Long section titles wrap inside the rail and leave space for the chevron.
- [x] #3 Verify expanded and collapsed sections, keyboard focus, and keyboard activation at narrow rail widths.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. ADR-151 governs the adaptive Chat workbench. The heading and disclosure layout follow that decision. Base ceffbe2d16aed63babbd3f5bd8c44cc54cae9904.
The shared rail heading uses the body typography role, including the Request preview heading. Collapsible section titles wrap in narrow rails, the chevrons stay full size, and the disclosure buttons keep their 44 px minimum height. The work follows the existing adaptive layout decision. [ADR-151](../../Docs/ADR/151-webui-chat-workbench-consolidation-and-offline-shell.md).

The focused Vitest assertion and the narrow Chrome fixture reproduced the original typography and overflow before the change. All 87 focused tests and scoped ESLint passed. Chrome checks passed at 208 px and 320 px rail widths in both themes, covering expanded and collapsed sections, contrast, keyboard focus, and Space and Enter activation.

Final dev base d5ddd5f5141e3284b3705bf098819bc877946c61 after fast-forwarding during validation. The final UI type check reports the same 32 diagnostics as dev. Bandit completed on the touched scope and reported zero Python lines. The Context rail test patches from PRs #4729 and #4821 apply cleanly. The requester waived the human change summary.
Restored from 8b3d554f1c onto the #3132 follow-up branch based on 7950d0180fe. Renumbered because dev uses TASK-16361 for Kokoro. Verified 89 tests with vitest run PlaygroundContextRail.first-slice PlaygroundCompositionPreview PlaygroundRuntimeInspector.first-slice CharacterChatSessionsPanel tailwind-semantic-tokens.guard. Scoped ESLint passed. Bandit found zero Python lines. Rebuilt the fixture and current WebUI CSS and verified Chrome keyboard activation, contrast, chevron sizing and wrapping at 208 and 320 px in light and dark themes.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Shared Chat rail headings use the body scale. Long titles wrap without shrinking the disclosure chevron or reducing the 44px minimum button height.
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
