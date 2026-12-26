# Phase 7 storage isolation review

TASK-16938 continues from the [Phase 6 register](phase6_table_review.csv). The [Phase 7 register](phase7_table_review.csv) covers all 200 remaining names, including 73 with one or more write statements that lacked a recognized literal filter.

## What changed

| Table | Enforcement and compatibility |
| --- | --- |
| generated_files | [Storage routes](../../tldw_Server_API/app/api/v1/endpoints/storage_user_files.py) pass only verified IDs to folder moves. [Repository](../../tldw_Server_API/app/core/AuthNZ/repos/generated_files_repo.py) metadata and folder writes require the authenticated user in SQL. Direct integrations must supply the new keyword argument `user_id`. |
| kanban_cards | [Bulk label operations](../../tldw_Server_API/app/core/DB_Management/Kanban_DB.py) verify every card against a live board owned by the caller. All submitted cards must share a board. A mixed batch fails before any label or activity write. |
| sync_device_authorizations | [Approval](../../tldw_Server_API/app/core/DB_Management/Sync_DB.py) matches authorization ID, owner and dataset through the write and readback. A valid repeat returns the receipt without changing the device. |
| sync_devices | The same approval transaction rejects revoked devices and rolls back when activation loses a race with revocation. The original flagged compatibility migration remains intentional. |
| embedding_abtests | The [job worker](../../tldw_Server_API/app/core/Evaluations/embeddings_abtest_jobs_worker.py) uses the queue owner for both runs and cleanup. Multi-user jobs missing an owner fail before selecting a database. Inline configuration requires an owned test before opening media. The [runner](../../tldw_Server_API/app/core/Evaluations/embeddings_abtest_service.py) checks ownership and scopes status updates and immediate cleanup. |

The ten MCP configuration entries retain platform-wide administration. [MCP Hub management](../../tldw_Server_API/app/api/v1/endpoints/mcp_hub_management.py) requires the admin role, SYSTEM_CONFIGURE or wildcard permission for configuration mutations. The readiness and permission preview endpoints are queries. User approval decisions have their own actor check. Review who holds these permissions in a deployed system.

## Review coverage

The write review grouped 326 SQL candidates by enclosing operation across 73 names. The register records the sampled ownership boundary, administrative purpose or follow-up. The counts describe table names, which may span several stores.

| Disposition | Names |
| --- | ---: |
| Changed and tested | 5 |
| Parent, owner or transaction check | 24 |
| Scoped by predicate, identity or database selection | 13 |
| Privileged configuration | 12 |
| Migration, retention, maintenance or guard pattern | 14 |
| More write paths to trace | 5 |

The static pass used 2,325 candidate SQL references for 195 names across the full set. It compared the enclosing Python functions for identity fields and calls to validation, scope and lookup helpers. Five additional names had only insert, declaration or dynamic evidence from the previous inventory. The register preserves original Phase 6 source locations relative to the app directory. Line numbers can shift with edits. Operation names and identity terms are leads for review. They cannot prove reachability or correct authorization.

## Remaining verification

132 names need more work. Start with these five write families, then the 127 static entries.

* **users** spans account administration, authentication, MFA, counters and migrations. Test actor and target separately for each mutation.
* **api_keys** needs coverage of legacy rotation, hash replacement and usage bookkeeping outside the owner-bound rotation transaction.
* **sessions** spans AuthNZ and ACP. Check revocation, refresh and lifecycle operations in each store, including administrative paths.
* **prototype_workspaces** needs a reviewer and owner matrix for preview grants, archive and retention.
* **tasks** needs a caller trace for queue clearing, lease ownership, acknowledgments and direct updates on SQLite and PostgreSQL.

## Rollout and evidence

Deploy API and workers together. Check active Sync devices against earlier revocations. Review queued A/B jobs for missing owners and use the original authenticated request to recreate legitimate jobs. Check historical card-label links for board mismatches. Existing data has not been rewritten.

293 distinct focused tests passed. The runs covered 127 MCP cases, 70 storage cases, 74 Kanban and Sync cases, two additional PostgreSQL Sync cases, 18 A/B cases and two register checks. Repeat runs are counted once. Bandit reported the same two non-assert findings as the baseline. Ruff reported nine findings compared with eleven before the changes. Neither check introduced a new finding.

Tests cover generated-file writes and Sync approval retries on SQLite and fixture-provisioned PostgreSQL, Kanban bulk actions, MCP Hub APIs, A/B jobs and register reconciliation. The full repository suite and deployment were outside this verification.

ADR assessment retains [ADR-048](../ADR/048-sync-blob-upload-expiry-as-a-read-time-predicate.md) and [ADR-120](../ADR/120-backend-aware-evaluations-persistence.md). The changes enforce existing ownership and lifecycle decisions. No new ADR is required.
