---
id: TASK-15773
title: Share cancelable narration between document selections and reader controls
status: Done
labels:
- webui
- document-workspace
- audio
references:
- TASK-15723.214
- apps/packages/ui/src/components/DocumentWorkspace/DocumentViewer/DocumentNarration.tsx
- apps/packages/ui/src/components/DocumentWorkspace/DocumentViewer/__tests__/document-narration.test.tsx
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
The configured speech client and late unmount protection from TASK-15723.214 are present on dev. Selecting Listen still starts work with neither selection Stop nor toolbar Stop available, since the two controls own different playback instances.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 The real selected passage and toolbar share one current document player. Both can stop pending or active speech and remain operable by keyboard. Only the latest request may play.
- [x] #2 Switching documents or leaving releases the pending request and allocated audio. Retain voice, speed, volume, replay and download. Verify configured origin and API key or JWT with the public speech client.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
The mounted original controls on dev 99bb66c1ae returned false for both selectionCanStop and panelCanStop during a held synthesis request. Reuse the current document-owned synthesis hook. No backend API or cross-workspace state is needed.
Origin/dev 99bb66c1ae already routes speech through the configured scoped client (81602c2358), retires replaced/unmounted requests and enables the panel Stop for its own synthesis (f31df6bac0). A real mounted selection could not stop or replace a pending request, and the toolbar owned a separate idle player. Three new tests failed on dev while switch and unmount controls passed. The existing English Stop listening localization is reused. No new ADR or API contract: playback belongs to the existing document viewer lifetime.
Seven permanent mounted narration tests cover both keyboard stops, replacement, switching and unmounting while pending and playing, scoped speech, configured preferences, replay, download, and URL release. Frozen Vitest 4.0.18/jsdom 28.1 ran 285/285 across 37 document workspace and configured-transport suites. An additional 4/4 real-client transport matrix covers API key and JWT for quickstart-relative and configured separate-server requests. Headless Chromium opened a real SQLite-backed PDF and stopped two delayed authenticated requests with Enter, first in the selection and then in the toolbar; zero late audio URLs. Scoped TypeScript passed. ESLint reported only the same three pre-existing warnings. Bandit found no Python in the TypeScript scope. No user-facing documentation or backend update is required.
Submitted to dev in PR #3781 (https://github.com/rmusser01/tldw_server/pull/3781). This is the narration follow-up to TASK-15723.214.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Text selection and Read aloud share one playback owner per open document. Both can stop pending speech, later passages take precedence, and document exit releases the active request and audio clip. Existing synthesis settings, replay and download are preserved.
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
