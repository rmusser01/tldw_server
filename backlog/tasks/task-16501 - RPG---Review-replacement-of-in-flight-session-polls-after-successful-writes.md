---
id: TASK-16501
title: RPG - Review replacement of in-flight session polls after successful writes
status: Done
labels:
- rpg
- webui
- performance
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
During TASK-16500, Chrome canceled a shared-session poll after a player action and an owner-session poll after GM receipt recovery. Both were immediately replaced with successful fresh reads. Assess whether any redundant work can be avoided while keeping post-write freshness. These mutable reads are separate from the fixed journal windows covered by TASK-16499.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Cover both polling races with tests that exercise a server read started before the write.
- [x] #2 Confirm the post-write state is shown promptly, preserve scope and revocation handling and document which cancellations are intentional.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
See Docs/superpowers/evidence/TASK-16500/README.md. Player GET was aborted at 1438 ms and the replacement returned HTTP 200 in 2195 ms. Owner GET was aborted at 600 ms and the replacement returned HTTP 200 in 2699 ms. No lost user action or duplicate completion.
Plan Docs/superpowers/plans/2026-12-16-rpg-session-poll-refresh.md. Workspace invalidation defaults to cancelRefetch=true on an in-flight cached read. Preserve immediate refresh of idle reads, avoid losing post-write refreshes and retain cancellation at the scope boundary. ADR required: no. This is a local React Query scheduling fix within the existing account, session and party projection boundaries (proposed ADR-346 and ADR-347).
Red on 3ac7a1a4388 for all five controlled races. Both owner and player had an aborted signal before the poll completed. Green after deferring only already fetching session and shared reads. Two same-poll GM refreshes join one follow-up, an old result or network error still leads to a fresh read, revoked access stays hidden, and leaving intentionally aborts with no follow-up.
Five red/green regression cases. The full run during cold compilation had six existing workspace test failures, including timeouts. All 142 tests passed on a serial rerun with unchanged deadlines. Scoped TypeScript, ESLint and Prettier passed. Bandit skipped all three TSX files as non-Python. The player action overlapped a 1080 ms poll returning 200. Refresh workspace during active owner and shared GETs produced two HTTP 200 responses per path. Scope changes, leaving and access checks can still stop reads. Evidence and plan results in Docs/superpowers/evidence/TASK-16502/README.md.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Let each active poll settle before refreshing the same observed session. Concurrent requests for the same follow-up coalesce. Failed polls can refresh, leaving cancels, and a revoked projection stays hidden.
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
