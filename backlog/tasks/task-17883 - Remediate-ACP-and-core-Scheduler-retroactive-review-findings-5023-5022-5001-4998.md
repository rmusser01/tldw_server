---
id: TASK-17883
title: 'Remediate ACP and core Scheduler retroactive review findings (#5023, #5022,
  #5001, #4998)'
status: Done
labels:
- backend
- acp
- scheduler
- retro-review
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Remediate Important retroactive code review findings across ACP sessions/webhooks and core Scheduler: lock _hot_cache in ACPAuditDB.purge_old_events/get_hot_cache and prevent _finish_cancelled close_session errors from masking CancelledError (#5023), handle SQLite IntegrityError/OperationalError in ACP webhook claim/finish and remove redundant write_buffer.flush()/unscoped idempotency lookup (#5022), mark SafeWriteBuffer abandoned & wake waiters on exhausted close() fallback (#5001), and shield SQLiteBackend.disconnect() cleanup loop against repeated cancellation (#4998). ADR required: no (bugfixes and concurrency/error-handling hardening inside existing ACP and Scheduler modules).
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 ACPAuditDB._hot_cache reads/purges hold _buffer_lock and ACPSessionStore._finish_cancelled preserves CancelledError on close_session failure
- [x] #2 ACP webhook delivery handles concurrent trigger delete FK IntegrityError as trigger_not_found, guards sqlite3.Error in claim/finally, and removes redundant write_buffer.flush()
- [x] #3 SafeWriteBuffer.close() abandons buffer and wakes pending_flush() waiters after exhausted retries so wait_for_task never hangs
- [x] #4 SQLiteBackend.disconnect() shields cleanup across repeated cancellations and connect() drains residual connections before reopening
- [x] #5 All ACP and Scheduler tests, ruff, mypy, suppression guard, and Bandit pass
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Pre-push review (3526ec98) fixes: made SafeWriteBuffer._abandoned idempotent across repeated close()/flush() and performed backup+clear+signal under self.lock; updated test_buffered_task_wait to cancel waiter and call scheduler.stop() in finally; updated triggers.py docstring, added end-to-end missing/locked claim webhook tests, barrier-synchronized audit hot-cache test + close_session assertion/db.close(), and handled sqlite_pool_size=None in SQLiteBackend.
PR #6022 review fixes: exercised real store.register_session cancellation path in test_finish_cancelled_preserves_cancelled_error_when_close_session_fails (clearing tautology_suspect) and split webhook admission concurrency/sqlite tests into 3 focused tests with <=3 patches each (clearing mock_density). Verified pytest + TQT clean.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Remediated Important retroactive code review findings from PRs #5023, #5022, #5001, and #4998. Locked ACPAuditDB._hot_cache in get_hot_cache and purge_old_events under _buffer_lock; guarded ACPSessionStore._finish_cancelled close_session against masking asyncio.CancelledError and switched metadata-only callers (update_session_budget, admin_acp_session_usage, admin_close_acp_session) off full transcript loads; handled concurrent trigger delete FK IntegrityError in ACP_Sessions_DB.claim_webhook_delivery as WebhookAdmission('missing') -> trigger_not_found, guarded sqlite3.Error in claim/finally finish_webhook_delivery, stripped whitespace on X-GitHub-Delivery, moved admission ahead of prompt rendering, and removed redundant write_buffer.flush()/unscoped lookup in _submit_acp_run; added terminal _abandoned state to SafeWriteBuffer.close() to wake pending_flush() waiters and added started/backend guard to Scheduler.wait_for_task; shielded SQLiteBackend.disconnect() cleanup across repeated cancellations, added defense-in-depth drain in connect(), and clamped sqlite_pool_size >= 0. ADR required: no. Verification: 40/40 targeted ACP & Scheduler tests passed (5 PG-skipped), ruff diff-ratchet (12 files, 0 new), mypy diff-ratchet (8 files, 0 new), suppression guard PASS, Bandit 0 new findings.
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
