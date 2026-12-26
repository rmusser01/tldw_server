---
id: TASK-17912
title: 'Remediate retro Important findings for Startup Preflight, Storage Probes,
  Resource Governance, Queues, Notifications, and State Directory (#5251 #5193 #5190
  #5084 #5082 #5036 #5032 #4950)'
status: Done
labels:
- retro-review
- bug
- startup
- resource-governance
- queues
- monitoring
- setup
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Domain-batched remediation of live Important findings from retroactive /requesting-code-review across PRs #5251, #5193, #5190, #5084, #5082, #5036, #5032, and #4950. ADR required: no — targeted read-only probe safety, tenant-scoped governance alignment, bounded concurrency/queue reporting, and fail-closed TLS/Redis error handling within existing module architectures.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 PR #5251: probe_user_db_storage uses read-only resolve_user_db_base_dir and unbuffered temp write cleanup with missing-dir and StoragePathValidationError test coverage
- [x] #2 PR #5193: Resource Governance aligns tenant-scoped single-charge/usage/token buckets, resolves relative RG_POLICY_PATH consistently, and consumes context.charged on first use
- [x] #3 PR #5190: startup_heavy_init worker ceiling aligns with daemon pool capacity and request_queue.get_queue_status reports accurate running/worker state
- [x] #4 PR #5084: startup_preflight rejects non-PG remote/typo DATABASE_URL in multi_user mode without mkdir or credential logging
- [x] #5 PR #5082: evaluations CLI --parallel bounds concurrency to avoid overflowing 32-slot SYNC_ADAPTER_CALL_POOL
- [x] #6 PR #5036: Monitoring notification_service treats empty/whitespace MONITORING_NOTIFY_SMTP_STARTTLS as default True (fail-closed TLS)
- [x] #7 PR #5032: governor_redis receipt-read error handling routes RuntimeError and malformed receipt decode errors through configured Redis fail modes
- [x] #8 PR #4950: Setup/state_directory unbuffered write probe explicitly unlinks temp file on write/flush/close failure
- [x] #9 Targeted pytest, ruff/mypy ratchets, suppression guard, Bandit, and pre-push code review pass
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Verified 103 passed / 1 skipped (PG) / 0 failed across test_startup_preflight, test_setup_state_directory, test_chat_live_policy, test_notification_service, test_request_queue_scheduling, test_evals_cli_batch, and test_startup_rg_queues_retro_fixes; ruff diff-ratchet 17 files 0 new; mypy diff-ratchet 15 files 0 new; static_lint_suite 117/117; suppression guard passed; Bandit 0 findings; 0 hits in function_size and endpoint_monkeypatch ratchets.
Pre-push review (2e5fbe53) 4 Important + 2 Minor findings addressed & re-verified (resource_governor/middleware_simple relative RG_POLICY_PATH & snapshot path resolution, startup_preflight local file: URI support, CircuitBreaker.call DaemonCapacityError exemption, db_path_utils single-close fd handling, fail-open entity preservation, expanded regression tests).
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Remediated all live Important retro-review findings across PRs #5251, #5193, #5190, #5084, #5082, #5036, #5032, and #4950 with regression tests and full static/security gate verification.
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
