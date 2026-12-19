---
id: TASK-16678
title: Explain server-only Character Chat retry branch failures (#3132 Q14)
status: Done
labels:
- frontend
- accessibility
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Character regeneration can leave a saved branch even when copying or opening it fails. Use the shared branch notification and distinguish rejected requests from unconfirmed writes.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Show translated request guidance for source and creation rejections without exposing raw errors.
- [x] #2 Direct users to History when creation or subsequent copying cannot be confirmed.
- [x] #3 Keep stale operations silent and preserve the source on failure.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. Reuses shared request and branch recovery copy and the existing ownership checks. Five initial red cases reproduced the generic notice. In apps/packages/ui, bunx vitest run --maxWorkers=2 useChatActions.character.integration messageHandlers.branch-controller chat-action-utils server-error-message.test.ts useAntdNotification useChatActions.saved-normal.integration useChatActions.temporary-fork-ownership useCompareMode PlaygroundCompareCluster passed 366 tests in 12 files, including request timeout and stale completion cases. Playwright Chromium verified ten isolated Ant Design notifications at 320 and 1440 px using the real helper, English catalog and useAntdNotification with synthetic failures. Each produced one alert, preserved focus and fit without raw errors. Shared hooks, scoped and strict TypeScript, strict ratchet, copy lint and diff checks passed. No native screen reader session. No Python changes for Bandit.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Character Retry explains denied source requests and rate limits. If the server might have saved a branch, the notice points to History before another attempt. Kept stale operations silent. Extracted image normalization and tightened the Chat hook size ceilings.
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
