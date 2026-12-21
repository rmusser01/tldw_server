# Phase 10 storage isolation review

TASK-16941 continues the [Phase 9 review](Phase_9_access_review.md). The [register](phase10_table_review.csv) accounts for all 55 names marked Follow-up in the [previous register](phase9_table_review.csv). Each entry identifies a writer, a representative caller under `tldw_Server_API/app/`, and the boundary reviewed. Line numbers are navigation hints.

| Decision | Entries | What the evidence covers |
| --- | ---: | --- |
| Changed | 12 | A writer or its caller changed. Several entries share a worker fix. |
| Scoped | 40 | The inspected operation binds the account or resolves an accessible parent. |
| Internal | 2 | Profile initialization and score consolidation take their identity from an enclosing operation. |
| Follow-up | 1 | The permitted recipients of a deployment’s monitoring data need confirmation. |

The counts describe the named paths. They do not certify every operation, stored row or deployment.

## Changes

- [Invitation redemption](../../tldw_Server_API/app/services/org_invite_service.py) rechecks capacity, expiry, active status, account and prior redemption when claiming a seat. A domain-restricted address must match the verified account address. The existing missing-email policy still applies. Recording the claim and provisioning a new organization membership share one transaction. Existing members retain their role. Optional team enrollment keeps its best-effort behavior.
- [Password reset](../../tldw_Server_API/app/services/auth_service.py) claims a matching, unused, unexpired token before updating an active account. A lost claim returns 400. User changes, administrator replacements and token resets check configured password history. Registration and password writes propagate history failures to their transaction. Older omitted history is unavailable.
- [Sync storage](../../tldw_Server_API/app/core/DB_Management/Sync_DB.py) rejects changes to scope or workspace during re-enrollment. Recovery writes and rotation recheck the dataset and any referenced device under the transaction. Personal datasets require their owner. Workspace access remains intentional through the service membership check. This review did not simulate concurrent membership removal across independent databases.
- [Worker identity](../../tldw_Server_API/app/core/Jobs/worker_owner.py) comes from the queue. Reminder, reading digest and companion jobs may fall back to the configured single-user account. File exports require a queue owner in all modes. A supplied payload account must agree. Companion jobs retain support for logical string IDs.
- [Collections](../../tldw_Server_API/app/core/DB_Management/Collections_DB.py) rejects highlights on inaccessible items. The API returns 404 for both missing and foreign items. A foreign reminder cannot reserve its owner's run slot. A deleted task can still produce a skipped run.
- [Research sessions](../../tldw_Server_API/app/core/DB_Management/ResearchSessionsDB.py) check the parent account before recording run events and chat handoffs. Handoff reads exclude mismatched historical rows.

## Cross-store checks

- **Media collection items.** On SQLite and PostgreSQL, a resumed plan can retain an external identifier, including a placeholder. The account still cannot use the reference to retrieve another owner’s article or update their collection item. The [worker](../../tldw_Server_API/app/services/media_ingest_jobs_worker.py) opens storage for the queue owner.
- **Visual novel pack import journal.** The [cancellation test](../../tldw_Server_API/tests/VN_Assets/test_portability_import.py) interrupts a save after one file was registered. A different owner cannot resume the journal. A failed retry cleans up its own new registration only. This test uses a fake file saver and a real temporary journal. It does not establish automatic reclamation of pre-interruption files or simulate a machine crash.

## What remains

**Watchlist content alerts** are the one open register entry. The [notification service](../../tldw_Server_API/app/core/Monitoring/notification_service.py) groups digests by recipient. The server can also write a shared monitoring file and forward sanitized payloads to a configured webhook. The [monitoring settings API](../../tldw_Server_API/app/api/v1/endpoints/monitoring.py) now masks configured webhook URLs in both GET and PUT responses. Posting the returned mask leaves the destination unchanged. An explicit empty string clears it. This entry remains open because the actual destination and audience are deployment-specific.

1. Inspect the server’s `MONITORING_NOTIFY_ENABLED`, `MONITORING_NOTIFY_FILE` and `MONITORING_NOTIFY_WEBHOOK_URL` settings, including any runtime overrides in the admin UI. Do not copy a webhook URL into an issue or log.
2. Limit the file and any log forwarding destination to authorized operators. The default file is `Databases/monitoring_notifications.log`. Confirm that the receiving channel is authorized to receive alerts across accounts. Clear the webhook if it is not.
3. If a credential-bearing destination was configured before this fix, review who had `SYSTEM_LOGS`. If the URL may have reached unintended readers, rotate it at the provider and update the deployment configuration.

## Deployment checks

Review the `ORG_INVITE_ALLOW_MISSING_EMAIL` setting and verify affected account email addresses. Inspect queued jobs for missing or conflicting owner fields before a rolling upgrade. Recreate invalid jobs from their original authorized requests. Do not infer an owner from the payload. Review existing invitation counts and orphaned references separately. After interrupted imports, compare the journal and generated file registry before cleaning up any orphan files. No data cleanup, provider changes or history reconstruction took place.

## Verification

688 distinct targeted tests passed across multiple runs. The counts exclude repeat runs. Initial fixture skips were rerun with the repository PostgreSQL fixtures, and failing cases were rerun after fixes. This was a focused review, not a full repository test run.

| Test area | Passed |
| --- | ---: |
| Invitation claims, account administration, password history and reset | 127 |
| Sync enrollment, keys, blobs and activation | 122 |
| Workers, research, highlights, reminders and notification transactions | 156 |
| File export and job processing | 36 |
| Cross-store access, personalization, media ingestion, interrupted imports and plan replay | 74 |
| Kanban transactions, visual novel actions and imports, explainer jobs and export | 114 |
| Alert delivery, monitoring settings and permissions | 50 |
| Phase 3 through Phase 10 register checks | 9 |

The cross-store group includes 48 repository and worker tests, 10 additional personalization and plan checks, 13 media ingestion tests and three new interruption and reference tests. The [register test](../../tldw_Server_API/tests/CI/test_phase10_access_review.py) checks names, families, decisions, caller paths and writer functions. Compilation and whitespace checks passed. Against `345f4275016`, the touched Python scope had no new Ruff or non-assert Bandit findings. The comparison retained 83 existing Bandit findings excluding B101 and 15 existing Ruff findings.

## Architecture

No new ADR is required. This work preserves [active scoped access](../ADR/017-scoped-org-team-rbac-core-semantics.md), [sync expiry checks](../ADR/048-sync-blob-upload-expiry-as-a-read-time-predicate.md) and [membership transaction ownership](../ADR/085-authnz-membership-writer-transaction-and-version-ownership.md).
