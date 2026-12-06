---
id: TASK-15863
title: Remove the unused comparison reply and split implementation
status: Done
labels:
- webui
- chat
- maintenance
references:
- TASK-15723.414
- https://github.com/rmusser01/tldw_server/pull/3732
- https://github.com/rmusser01/tldw_server/pull/3824
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
TASK-15723.414 found a second unreferenced implementation of comparison replies and branching. Trace the current private UI entry points, remove superseded code and keep the shipping sender and fork semantics covered.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 The private WebUI and extension callers share the current comparison sender and branch handler with no unused alternative implementation.
- [x] #2 Mounted compare controls and actual branch tests cover raw and provider-qualified model identity, individual and silent splits, and preservation of the selected history and attachments.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR assessment: retain the current selected-history and fork contracts. This cleanup removes unreachable UI code, changes no storage, API, deployment or durable architecture rule, and needs no new ADR. Stages: verify imports and owner overlap; exercise canonical compare and fork coverage; remove the unused path, verify and publish.
Existing ownership and independent attachment rules are governed by Docs/ADR/049-chat-history-selection-ownership.md and Docs/ADR/050-native-chat-fork-storage-lifecycle.md. Published changes already replaced the orphan’s unsafe branch body with a throwing stub; the obsolete reply sender still exists without imports. Preserve the real useChatActions selected model and boundary contracts.
Receiving dev c5549047dd contained no references to the 313-line private useCompareSubmit hook outside its own file. The earlier branch implementation had already become a throwing stub. Confirmed the shared WebUI/extension entry and the published PR file inventory before editing. The current sender retains the full chosen model identity for reply ancestry and hands provider resolution to the normal model adapter. Removed the orphan and its unused alternative parent/history/title selectors. Added mounted coverage of raw and qualified replies with an image, an uploaded file and a different sibling answer; followed the bulk split button through its silent requests, and the real fork handler through selected child rows and unchanged parent. Normal open-fork and independent file ownership are covered by the existing complete suites. The three initial new behavior controls passed against unmodified implementation; the structural no-orphan check failed before and passed after cleanup. All 632 tests across nine affected suites passed with Vitest 4.0.18. Scoped TypeScript and ESLint, git diff --check and duplicate Backlog ID check passed. Bandit is inapplicable to the TypeScript-only changes. No API, storage or migration changes.
Review is open in PR #3824 against dev; the implementation and all 632 affected tests were verified at 6d439690e0c9a15800d4a534ae2b02e597701acf.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Deleted the unused comparison submission hook and superseded private filtering and split-title helpers. Existing WebUI and extension actions own all sends and forks. Regression coverage now exercises the mounted sender, normal model adapter, open and silent branches, and attachments.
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
