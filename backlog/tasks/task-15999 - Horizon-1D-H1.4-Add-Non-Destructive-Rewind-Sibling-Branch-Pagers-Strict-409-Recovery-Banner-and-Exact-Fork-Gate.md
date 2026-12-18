---
id: TASK-15999
title: 'Horizon 1D (H1.4): Add Non-Destructive Rewind, Sibling Branch Pagers, Strict
  409 Recovery Banner, and Exact Fork Gate'
status: Done
labels:
- webui
- chat
- ux
dependencies:
- TASK-15996
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Implement Horizon 1 Slice H1.4 (B01-B06, D7 P1): linear transcript sibling pagers on branched turns with quiet non-latest branch-origin pill in Zone 2B; non-destructive Rewind to here action on user turns restoring full unsent draft + attachment refs into Composer; inline Zone 3 strict 409 latest-branch conflict banner retaining exact draft with Load latest messages and one-shot Branch here CTAs; and explicit readiness gate on native server Fork UI until ADR-050 H2 asset lifecycle readiness is verified.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 User turns expose non-destructive Rewind to here restoring draft into Composer while keeping downstream turns reachable, and branched turns render sibling pagers
- [ ] #2 409 version conflicts render an inline non-auto-sending recovery banner with Load latest messages and Branch here actions, and native Fork UI respects ADR-050 readiness gating
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Implemented Slice H1.4: added latestDescendantLeafId and isViewingNonLatestHistoryTip in utils/history-selection.ts; expanded formatSelectedHistory in db/dexie/helpers.ts to emit sibling variants on both user (including root) and assistant turns; added sibling branch pager + Rewind to here action on PlaygroundUserMessageBubble with upgraded tldw:set-composer-message restoring text/images/documents in PlaygroundForm; added Zone 2B non-latest branch-origin pill with Return to latest in Playground.tsx; added one-click Load latest messages recovery in EditMessageForm on 409/changed conflicts; gated public native server Fork on native_fork_context.supported across PlaygroundChat and PlaygroundCompareCluster; 3 Vitest suites (25/25 tests) passing.
<!-- SECTION:FINAL_SUMMARY:END -->

## Definition of Done
<!-- DOD:BEGIN -->
- [ ] #1 Acceptance criteria completed
- [ ] #2 Tests or verification recorded
- [ ] #3 Documentation updated when relevant
- [ ] #4 Bandit run for touched code when applicable or document non-code/environment skip
- [ ] #5 Final summary added
- [ ] #6 Known skips or blockers documented
<!-- DOD:END -->
