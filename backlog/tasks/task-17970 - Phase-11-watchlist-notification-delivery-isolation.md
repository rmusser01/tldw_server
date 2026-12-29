---
id: TASK-17970
title: Phase 11 watchlist notification delivery isolation
status: Done
labels:
- security
- watchlists
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Close repository checks for the Phase 10 watchlist alert entry, constrain destination changes and unauthorized content, and record deployment checks.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Trace alert ownership, delivery settings, queues, files and authorized readers
- [x] #2 Regress confirmed gaps and preserve intended operator access
- [x] #3 Record test results and production-only checks
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. Enforce existing scoped access and monitoring delivery rules. ADR-362 is proposed Watchlists context only. Plan: IMPLEMENTATION_PLAN_phase11_notifications.md.
Manual origin/dev and open-PR check returned 16937, below allocated ID 16942. Preserve account-scoped Watchlist evidence and shared operational monitoring. Test owner reconciliation, metadata minimization, JSONL history and delayed delivery.
Confirmed with synthetic negative tests that private fields reached shared JSONL and webhook payloads, old digests survived settings changes, and retries used the replacement URL. Added file handling and historical read checks. 76 targeted monitoring, permissions and Guardian tests passed, including explicit null output and normal batched delivery.
Reloaded the item from the account store, checked job or source membership and rejected inconsistent job, run or source links. All 49 Watchlists storage and pipeline cases plus a PostgreSQL isolation test passed. The 4 full API cases are rerunning separately after application-wide OpenAPI generation exceeded the default test timeout.
140 distinct cases passed, including isolated API rerun with longer startup timeout, shared PostgreSQL and all register checks. Compilation, whitespace and Bandit excluding test assertions passed. No new Ruff findings (21 existing). Focused suites only. See Docs/Operations/Phase_11_access_review.md and Docs/Operations/phase11_table_review.csv. ADR required: no.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Closed the final repository entry. Restricted watchlist evidence to account storage and hardened JSONL, historical reads, queued webhooks and digests. Deployment operators must verify permissions, destination, digest trigger and historical retention. No deployment, historical deletion or rotation performed.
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
