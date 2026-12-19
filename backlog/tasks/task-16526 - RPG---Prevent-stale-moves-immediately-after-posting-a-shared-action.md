---
id: TASK-16526
title: RPG - Prevent stale moves immediately after posting a shared action
status: Done
labels:
- rpg
- bug
- frontend
dependencies:
- TASK-16523
references:
- Docs/superpowers/plans/2026-12-15-rpg-post-move-postgres.md
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Keep the shared tabletop and message cursor synchronized through a successful post. Preserve real competing edits and lost-access handling.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Reproduce a rapid post and move before the next poll and cover the fix with a regression test.
- [x] #2 Use the committed cursor without duplicate writes or hidden competing changes.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. The client keeps the existing shared projection and cursor contract in Docs/ADR/347-rpg-explicit-party-projection.md.
The red test sent a move using 17 instead of acknowledged 18, and sent while a post was unresolved. SharedCampaign now hands TabletopScene the specific action receipt. The board waits for confirmation and discards a queued move on rejection, leave or account switch. All 109 UI tests, scoped TypeScript, Prettier and ESLint passed. Bandit applies to the backend task only. A real PostgreSQL playthrough returned 200 for event 17 followed immediately by 200 for event 18. No duplicate or retry after reconnect.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
The player can post and immediately move without awaiting the next shared read. Unrelated edits still require a fresh decision.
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
