---
id: TASK-16726
title: Keep restored Chat reply variants silent after cancelled regeneration (#3132
  N23)
status: Done
labels:
- frontend
- accessibility
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
The chat pipeline can restore an older answer with the same reply ID after a cancelled regeneration. Distinguish its variant from the one being generated before announcing completion.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 No completion cue when a previous variant returns before or as streaming stops.
- [x] #2 Preserve successful regenerations and continuations, including the next attempt after cancellation.
- [x] #3 Verify the shared announcer and Workspace Chat wiring with regression tests and a browser check.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. Use existing reply identity and active variant metadata to distinguish a restored answer from a completed one.
Reproduced two false completion cues and a missing Workspace variant prop. Vitest run --maxWorkers=1 Message.error-recovery.integration.test.tsx WorkspaceChatPanel.test.tsx ChatReplyAnnouncer.test.tsx chatModePipeline.abort-lifecycle.test.ts passed 292. Playground.transcript-log.integration.test.tsx and body.message-memo.test.tsx passed 24. Chrome Playwright fixture with the real completion hook, provider and LiveAnnouncer observed zero additions for both restoration orders and one Response complete for the successful retry. Updated manual smoke steps, VoiceOver and NVDA listening still untested. Scoped UI tsc, shared hooks lint (7030 files), strict frontend tsc and strict ratchet (34 files) passed. No Python changes for Bandit.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Bind the completion cue to the original reply ID and variant. Workspace Chat now forwards the variant index, so restoring an earlier answer stays silent.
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
