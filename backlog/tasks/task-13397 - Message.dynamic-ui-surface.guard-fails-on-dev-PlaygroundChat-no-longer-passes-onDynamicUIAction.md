---
id: TASK-13397
title: 'Message.dynamic-ui-surface.guard fails on dev: PlaygroundChat no longer passes
  onDynamicUIAction'
status: Done
assignee: []
created_date: 2026-09-30 01:47
labels:
- bug
- chat
- webui
- testing
dependencies: []
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
apps/packages/ui/src/components/Common/Playground/__tests__/Message.dynamic-ui-surface.guard.test.ts > 'keeps compare cluster messages in the main /chat dynamic UI surface' fails on origin/dev (seen 2026-09-29 while verifying TASK-13389): PlaygroundChat.tsx no longer contains 'onDynamicUIAction={onDynamicUIAction}'. Not caught by the frontend ratchet (head-vs-base only). Last PlaygroundChat.tsx change: da0f1cd3a3.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Root cause identified (stale source guard vs dropped dynamic UI action wiring) and the case passes
<!-- AC:END -->

## Definition of Done
<!-- DOD:BEGIN -->
- [x] #1 Acceptance criteria completed
- [x] #2 Tests or verification recorded
- [x] #3 Documentation updated when relevant
- [x] #4 Bandit run for touched code when applicable or document non-code/environment skip
- [x] #5 Final summary added
- [x] #6 Known skips or blockers documented
<!-- DOD:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
The original source guard expected PlaygroundChat to pass the caller callback verbatim. Commit 879931633b in PR #3229 updated the guard to the resolved callback, which uses the caller callback when supplied and the default OpenUI bridge otherwise. The compare cluster receives the resolved callback and web-chat surface. On dev at 5dddf221ab05 all 20 tests passed across the original guard, dynamic action wiring, compare contract, and mounted row behavior. No product edit or additional ADR was required. Bandit is inapplicable to this Markdown-only closeout.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Verified the original failing case on dev: the guard follows the resolved handler through PlaygroundChat and its compare cluster. The default bridge and caller-supplied handler remain covered. [Merged guard correction](https://github.com/rmusser01/tldw_server/pull/3229).
<!-- SECTION:FINAL_SUMMARY:END -->
