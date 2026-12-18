---
id: TASK-16004
title: 'Horizon 2.2: Repair /chat-workflows Continue-to-Chat handoff and add branch-fenced
  Compaction preview & inline boundaries'
status: Done
labels:
- webui
- chat
- backend
- compaction
dependencies:
- TASK-16002
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Implement H2.2 (F09, X10, B07, X02-X03, D2): backend chat_workflows continue-chat idempotently materializes real ChaChaNotes conversation + projected transcript messages; frontend ChatWorkflowsPage navigates to /chat?chat=<id> and Watchlist handoff preserves existing draft; add CompactionPreviewModal + branch-fenced CompactionBoundaryRule inline in VirtualChatTimeline without hiding transcript turns, with D2 fork clearing classified in native_fork_projection.py and chat-settings.ts.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 POST /api/v1/chat-workflows/runs/{run_id}/continue-chat creates a real ChaChaNotes conversation + messages idempotently and ChatWorkflowsPage navigates to /chat?chat=<id>
- [ ] #2 CompactionPreviewModal and inline CompactionBoundaryRule persist branch-fenced compaction summaries that feed next-send history and clear cleanly on fork (D2)
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Completed H2.2: Repaired /chat-workflows continue-chat to materialize real ChaChaNotes conversations idempotently and navigate via /chat?chat=<id>, preserved composer draft on Watchlist handoff, and implemented non-destructive CompactionPreviewModal + CompactionBoundaryRule with D2 fork clearing across backend and frontend. Verified with pytest (9/9), bandit (0 issues), and Vitest (10/10).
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
