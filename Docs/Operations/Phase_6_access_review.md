# Phase 6 storage isolation review

TASK-17967 covers the 230 names left by the [Phase 5 register](phase5_table_review.csv) at `d875df233b9`. The [Phase 6 register](phase6_table_review.csv) includes 173 application table entries and 57 SQLite source entries. Names can occur in different stores. The register tracks the scope of each check.

## Caller review

All 30 names without a recognized literal filter received a caller or maintenance-path review. The register lists the boundary examined and the next check for each name.

| Decision | Names | Interpretation |
| --- | ---: | --- |
| Changed | 7 | Four evaluation tables, moderation review items, MCP decisions and legacy feedback |
| Tested | 2 | Dataset access and claims notification delivery have existing controls |
| Parent check | 6 | Access follows a session, key, ticket, item, household or watchlist source |
| Privileged | 5 | Administration, migration or retention deliberately spans users |
| Scoped | 10 | Dynamic filters, user-selected stores or identity checks explain the sampled path |

### What changed

* [Evaluation storage](../../tldw_Server_API/app/core/DB_Management/Evaluations_DB.py) checks definition ownership on the first result insert and stored ownership on updates. Scoped reads apply to both identifiers and each fallback. A migrated creator is used when the result lacks a user ID. Trusted global reads still support `None`. The dataset API already passes the creator and rejects empty filters. Preset names belong to their owner, so two accounts can use the same name and a write never touches the other account's configuration.
* [Moderation review](../../tldw_Server_API/app/core/DB_Management/Moderation_Review_DB.py) rejects duplicate receipts for a different subject, including mismatches with a missing subject. Reviewer permissions still allow cross-user queues. Normal service-generated keys already incorporate the subject.
* [MCP approvals](../../tldw_Server_API/app/core/AuthNZ/repos/mcp_hub_repo.py) match an exact policy or the absence of one for lookup and consumption. Creation reads back the inserted row. Deletion expires outstanding grants before the database clears their policy references. The [approval service](../../tldw_Server_API/app/services/mcp_hub_approval_service.py) denies requests referencing unavailable or inactive policies.
* [Legacy feedback](../../tldw_Server_API/app/core/RAG/rag_service/feedback_system.py) binds reads, submissions, scores and statistics to one identity and file. Pipeline hooks skip missing identities and ignore user IDs in feedback metadata. Direct callers of FeedbackSystem, FeedbackStore and get_feedback_system now supply the keyword argument `user_id`. The active feedback endpoint uses a separate UserFeedbackStore.

## Static review and remaining work

The source scan examined Python string literals under `tldw_Server_API/app` excluding tests. It identified 2,559 candidate read, join, update or delete references across 225 names. Five others were traced through inserts, runtime table substitution or schema declarations. Evidence paths are relative to the app directory at the Phase 5 revision. Counts can include repeated paths, migrations and fragments of dynamic SQL.

For the other 200 names, `possible_call` records one candidate from matching method names and domain words across modules when available. `scope_keywords` lists explicit identity or parent arguments there. A name match can resolve to an unrelated class. Positional arguments, file selection, policy enforcement and dynamically appended conditions require manual tracing.

| Static result | Names | Next action |
| --- | ---: | --- |
| Write review | 73 | Inspect the selected update or delete with no recognized literal filter. Start with MCP configuration mutations, generated files, sync authorizations and Kanban bulk writes. |
| Scope signal | 121 | Verify who supplied the apparent scope and exercise a second tenant. |
| Parent signal | 1 | Validate access to the parent before child lookup. |
| Insert sample, dynamic or declaration | 5 | Locate runtime readers, dispatch paths and alternate backends. |

No missing-filter count establishes that an operation is unauthorized. This review does not certify every caller, database policy or deployment.

## Verification and rollout

The [register test](../../tldw_Server_API/tests/CI/test_phase6_access_review.py) checks set equality, uniqueness and priority coverage. The evaluation and MCP repository tests use both SQLite and fixture-provisioned PostgreSQL. Negative tests cover foreign writes and reads, mixed ownership on retries, policy deletion, one-time approvals and shared feedback files.

Deploy API and worker changes together. Check direct legacy feedback integrations first. For existing MCP installations, compare outstanding approvals without a policy ID against the approval audit history. A prior deletion may have detached a grant. Expire ambiguous grants using the deployment's administrative process and require fresh approval. Do not infer prior ownership from a missing ID. Historical preset or result changes require independent backups or audit records to reconcile.

ADR assessment follows [ADR-013](../ADR/013-evaluations-deletion-lifecycle.md) and [ADR-120](../ADR/120-backend-aware-evaluations-persistence.md). Existing lifecycle and backend decisions remain in force. No new ADR is required.
