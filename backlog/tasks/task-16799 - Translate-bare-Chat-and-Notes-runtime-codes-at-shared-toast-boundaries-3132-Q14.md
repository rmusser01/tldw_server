---
id: TASK-16799
title: Translate bare Chat and Notes runtime codes at shared toast boundaries (#3132
  Q14)
status: Done
labels:
- frontend
- accessibility
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
The shared toast fallback handles only a scope change. Reuse existing recovery copy for known Chat history, retry and Notes save failures when an error code reaches a message or notification directly.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Known bare codes show localized guidance in errors and live announcements.
- [x] #2 Preserve rich content, normal text, non-error messages and action-specific recovery.
- [x] #3 Verify both toast APIs and the WebUI browser behavior, lint and type checks.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. Reuse existing recovery translations at display time without changing the API error model or retry decisions.
Reproduced raw history_selection_changed, server_chat_not_found and rate_limited before the fix. From apps/packages/ui, node_modules/.bin/vitest run --maxWorkers=1 LiveAnnouncer.test chat-export-action.test useAntdMessage.test antd-notification-compat.test server-error-message.test useAntdNotification.test passed 91. In an isolated 390px Chromium component check with real Ant Design, Playwright verified that the visible message and assertive region both read Revisa la pregunta guardada. The notification used Revisa el historial. and English source-history fallback without displaying the codes. The Spanish test resources were injected for the check. Copy tests passed 24 and the copy guard passed. Type and color guard passed 26. Shared lint, strict project and ratchet, extension compile and WebUI typecheck passed. No Python changes for Bandit. The broader packaged trial exposed a separate drawer focus failure after Stay on this note, tracked separately. Native speech untested.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Resolve bare history, retry, settings and Notes errors using shared recovery guidance before showing or announcing them. Preserve rich actions and non-error messages. Avoid inferring a Trash action from a generic sync code.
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
