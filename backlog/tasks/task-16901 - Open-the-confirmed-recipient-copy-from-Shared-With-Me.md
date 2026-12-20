---
id: TASK-16901
title: Open the confirmed recipient copy from Shared With Me
status: Done
labels:
- workspace
- sharing
- webui
dependencies:
- TASK-12020.50
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Follow up TASK-12020.49 and TASK-12020.50: open the actual recipient workspace from successful and partial clone receipts through the canonical route, without changing the original share action.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Only a confirmed copy on an authorized row offers Open copy.
- [x] #2 Navigate to the exact recipient target; shared Open still navigates to the original.
- [x] #3 Verify recovery states, accessibility and real browser handoff with the backend.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Plan: first test authorized complete and partial copy links plus rejection states, then use existing canonical route, then check Vitest, lint and live CDP. ADR assessment: no new durable rule; preserve existing scoped workspace activation. Correct the historical TASK-12020.49 Open copy discrepancy without changing queued PR #3020.
Red/green and review: 184 Vitest tests in seven files passed including accessible names, partial results, missing or mismatched receipts and cached refetch errors. Pinned UI ESLint and diff check passed. Existing route test emits a react-i18next warning. No Python touched: Bandit not applicable. Live FastAPI multi-user SQLite + standalone Jobs + Next + Chrome CDP with synthetic accounts: receipt UUID opened and persisted on reload, selected source, Studio, scoped FTS citation and denial verified. See Docs/Development/shared-workspace-clone-live-acceptance-2026-09-13.md and /tmp/task16901. No provider call or Postgres browser claim. Misleading idle vector progress tracked in TASK-12020.45.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Added the separate Open copy action for published recipient copies using the canonical owned workspace route. Kept original Open, clone recovery and account boundaries unchanged. Verified the real button and reload against the backend.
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
