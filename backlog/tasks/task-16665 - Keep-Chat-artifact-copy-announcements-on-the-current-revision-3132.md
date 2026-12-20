---
id: TASK-16665
title: Keep Chat artifact copy announcements on the current revision (#3132)
status: Done
labels:
- frontend
- accessibility
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Pending clipboard writes can report success or failure after the artifact changes or closes. Reuse the shared copy feedback guard and existing live announcer.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Ignore late writes after revision changes or panel closure.
- [x] #2 Only the latest concurrent attempt may update feedback, including a retry after failure.
- [x] #3 Keep the Copy control accessible and focused and announce the actual current write outcome once.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. Reuses the shared copy feedback lifecycle and existing message wrapper. Revision change, panel close and superseding retry all reproduced stale announcements before the fix. bunx vitest run --maxWorkers=2 ArtifactsPanel useCopyFeedback useAntdMessage LiveAnnouncer CodeBlockToolbar CanvasRevisionsAndAnnotations QACopyButton passed 31 tests in 7 files. Chromium exercised the artifact panel with the real store, live regions and table revisions at 390 and 1280px. Verified focus, source, late success, current failure, keyboard retry and late rejection after close. Shared UI lint, scoped and strict TypeScript, strict ratchet, copy lint and diff checks passed. Chromium used a simulated clipboard. No native screen reader session. No Python changes for Bandit.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Discard obsolete artifact clipboard feedback after revision changes, closure or retry and keep the Copy control name stable.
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
