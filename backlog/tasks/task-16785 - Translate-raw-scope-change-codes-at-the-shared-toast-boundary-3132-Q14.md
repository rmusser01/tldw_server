---
id: TASK-16785
title: Translate raw scope change codes at the shared toast boundary (#3132 Q14)
status: Done
labels:
- frontend
- accessibility
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Legacy error callers can forward a raw server code to visible and spoken feedback. Reuse the existing recovery copy without replacing tailored messages or actions.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Render and announce plain recovery text for raw scope codes through error and open.
- [x] #2 Preserve explicit speech overrides, rich actions, normal copy and non-error outcomes.
- [x] #3 Verify notification behavior and shared frontend gates.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. Reuse the existing localized scope recovery copy for raw error strings in shared Ant feedback.
Three new tests failed on raw text before the fix. In apps/packages/ui, vitest run LiveAnnouncer.test.tsx chat-export-action useAntdMessage.test.tsx useAntdNotification.test.tsx antd-notification-compat.test.ts server-error-message.test.ts passed 88 tests across six files. Playwright Chromium with real Ant App, hooks and LiveAnnouncer plus a French fixture verified two translated messages, one assertive announcement, one translated notification and no visible raw code. Copy lint 21 tests and origin/dev comparison passed, shared lint 7036 files, strict tsc and ratchet 38 files, full WebUI typecheck and imports passed. No Python changes for Bandit. This handles standalone scope codes only, leaves tailored recovery copy intact and does not replace native screen reader listening.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Shared Ant messages and notifications now localize bare request_config_scope_changed errors before displaying or announcing them. Rich actions, explicit speech overrides and non-error notices keep their original behavior.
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
