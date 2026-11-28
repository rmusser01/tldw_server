---
id: TASK-15554
title: Cancel Quick Ingest uploads before the job acknowledgement
status: Done
labels:
- quick-ingest
- media-ingestion
- cancellation
references:
- https://github.com/rmusser01/tldw_server/pull/3488
updated_date: 2026-11-17 01:07
documentation:
- Docs/ADR/003-jobs-vs-scheduler-default.md
- Docs/ADR/058-jobs-completion-row-identity.md
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Preserve owner-scoped Cancel All for native uploads whose job was created before the multipart response reached the browser. Keep the existing Jobs and upload contracts. ADR assessment: reuse the existing media Jobs lifecycle and request scoping. No new ADR is required for the acknowledgement race.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Cancel All cancels the job while the native multipart response is pending.
- [x] #2 Cancellation before creation prevents publication and existing single-user and multi-user deployments retain their Jobs behavior.
- [x] #3 Record hosted staging Chrome verification and open the public PR against dev.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Public dev uses the existing SQLite and PostgreSQL Jobs stores for owner-scoped cancellation. Hosted staging Chrome withheld the HTTP 200 from a 44-page, 12,696,025-byte PDF. The same job was cancelled and the UI showed Cancelled in 1.241 seconds. Search found zero saved copies. Public verification covered 466 frontend tests, a 155-test backend slice, and a real PostgreSQL 18 concurrency and owner-isolation test. Scoped Bandit found no new runtime issues. OpenAPI fingerprint and path checks passed. Public PDF extraction, analysis, and save-phase cancellation is tracked in PR #3477.
ADR assessment: ADR-003 and ADR-058 govern the existing Jobs lifecycle and owner-bound row checks. This uses those existing boundaries without a new ADR.
Port the owner-scoped nonce and publication lock onto the one-screen modal, reconcile mixed accepted/pending outcomes, and reuse guarded staged-source cleanup and the PDF save barrier.
Ported to the one-screen modal. Reconciles all accepted and pending cancellations, validates the original UUID-bound upload against copied payloads, and preserves archived terminal results. A live PostgreSQL 18 repeatable-read cancel returned a stale empty result before the new read-committed transaction. Verified red/green on publication locking, SQLite archive, copied metadata and mixed frontend cancellation. Green: 94 endpoint, worker and ratchet tests, 3 live PostgreSQL checks, 82 UI service tests and a Chromium delayed-multipart cancellation. OpenAPI fingerprint and path checks passed. Bandit produced only pre-existing B608 in Jobs listing and B106 in a test credential.
Cumulative metadata replay: an original keyed job remains queued if a fresh nonce receives a zero-job cancellation receipt. Its staged bytes and original collection item continue to completion; discarded submission staging is removed. New red/green regressions cover replay after admission and repeated submission after the fresh nonce was stopped. The UI marks that receipt unconfirmed unless it matched the keyed job.
Final integration with PDF progress/save barrier and guarded staging: 109 endpoint, worker, PDF parser and function-size tests; 4 PostgreSQL 18 save, cleanup, locking/RLS tests; 88 service tests; 154 modal tests; 2 Chromium workflows (withheld multipart acknowledgement and mixed refused stop). OpenAPI fingerprint/path union and scope predicate check passed; scoped Bandit findings are unchanged from the parent.
Cross-checking the aggregate cancellation receipt if an older backend has switched one native upload to the persistent-add fallback while another job was accepted.
A 429 concurrent-job limit can switch a native file to /media/add while an earlier job is still tracked. The aggregate Stop now reports unconfirmed for that fallback upload while preserving the accepted job’s own cancellation. Regression failed before the fix (ok=true) and passed after; 243 service and modal tests passed. The follow-up changes TypeScript only; server Bandit evidence above still applies.
Independent review found an unsent keyed collection retry was marked cancelled by Stop All even if an original job existed. Cover both file and URL rows and retain their last durable status until the server confirms it.
Both file and URL durable-retry regressions failed before the fix because skipped rows were reported cancelled; both now preserve the previous row and no collection PATCH is sent. A successful stop for another source leaves the aggregate and skipped source unconfirmed. Red/green verified in 245 service and modal cases. This review refinement is TypeScript only.
The plain and plan-qualified cancellation tests now wait at the real multipart writer in its owning core module. Both retain their staging and publication barriers and continue to exercise the ASGI routes, Jobs transaction, and cleanup. This removes both endpoint patch sites introduced by #3488. The ratchet counted 11 -> 9 patches to media/ingest_jobs.py (3,045 -> 3,043 overall on this branch), with 513 other patch sites unchanged. All 81 endpoint and plan-dispatch tests passed, including six focused cases before and after publication. Changed-scope Bandit found no added findings and git diff --check passed.
After replaying the collection recovery dependency update, the pre-ack cancellation test reproduced a TypeError instead of the normal HTTP 409. The cancellation handler now supplies the Jobs manager already authorized for the multipart request while reconciling an earlier attempt. All 81 Jobs endpoint and collection dispatch cases passed, including preserving the originally published Job. Ruff, whitespace checks and production Bandit passed.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Cancel All identifies a native upload before its submission response reaches the browser. Jobs publication and cancellation are serialized per owner in the existing Jobs database. The browser confirms cancellation before updating the affected result.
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
