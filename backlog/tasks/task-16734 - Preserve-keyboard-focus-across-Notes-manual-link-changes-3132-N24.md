---
id: TASK-16734
title: Preserve keyboard focus across Notes manual link changes (#3132 N24)
status: Done
labels:
- frontend
- accessibility
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Connections replaces its controls during graph refresh. Keep keyboard users in the section, preserve newer focus, and scope success and recovery announcements to the active selection.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Adding and removing links returns keyboard focus to the stable Connections toggle only when the active control disappears.
- [x] #2 Cancellation and errors leave the original action available, and focus moved elsewhere stays there.
- [x] #3 Discard confirmations and feedback for stale selections and verify the shared announcement path.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. Reuse CollapsibleSection, useConfirmDanger, the existing selection guard and useAntdMessage. Keep all API contracts unchanged.
Red tests reproduced lost focus, stale confirmation and delete dispatch after unmount during version lookup. Link endpoints use the standard Notes transport with an editor-registered abort signal because the service prompt transport excludes graph links. From apps/packages/ui, ./node_modules/.bin/vitest run --maxWorkers=1 --hookTimeout=120000 --testTimeout=60000 NotesManagerPage.stage6.manual-links.test.tsx NotesManagerPage.stage5.graph-panels.test.tsx confirm-danger.test.tsx useAntdMessage.test.tsx NotesGraphRelationshipsView.accessibility.test.tsx glossary-terms.test.ts passed 39/39. node /private/tmp/verify734.cjs passed at 360px in headless Chrome using actual controls, mutation handlers, Ant dialog and shared announcer with synthetic persistence. Verified keyboard add, cancel and immediate removal, expected focus after each and exactly two announcement calls. Both copy scans and English catalog comparison passed. Shared UI lint passed 7033 files after reducing two stale suppression counts by five total, strict tsc, strict ratchet, scoped tsc and git diff --check passed. No Python changes for Bandit or separate documentation needed. Live backend and native screen reader listening untested.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Keep the Connections disclosure focused across successful manual link refreshes when the action still owns focus. Preserve focus on retry and cancellation. Skip stale confirmations and feedback, and stop deletion after a cancelled version lookup.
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
