---
id: TASK-16784
title: Verify saved Notes and Chat history in the packaged workspace (#3132 S6)
status: Done
labels:
- frontend
- accessibility
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
The extension routes by hash and assigns document titles separately from Next. Verify the workspace trials across direct links, keyboard selection, reload and both history directions in packaged Chromium.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Use deterministic saved Notes and server Chat fixtures and exercise the extension through its visible lists.
- [x] #2 Verify that title, address and content match after switching, reloading, Back and Forward, fixing any drift.
- [x] #3 Verify WebUI parity and document the packaged checks.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. Exercise existing packaged workspace hash routes and titles without changing the navigation model.
Initial missing content and unavailable Notes list exposed missing account and OpenAPI responses in the fixture. After correction, Playwright --workers=1 --retries=0 -g 'keeps saved item' passed 2/2 in tests/e2e/sidepanel-chat-reading.spec.ts on packaged Chromium and 2/2 in e2e/smoke/workspace-trials.spec.ts --project=chromium. Shared lint 7035 files, strict tsc and ratchet 37 files, WebUI ESLint and full typecheck passed. Strict helper compile passed. Extension diagnostics unchanged at 7 compared to HEAD. No Python changes for Bandit. Native speech and participant feedback remain pending.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Both clients now exercise saved Notes and Chat history with the same account, content and keyboard actions. Client-specific addresses and titles matched on every transition. No runtime or rollout changes.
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
