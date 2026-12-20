# Phase 5 storage isolation review

TASK-16936 covers the 252 names left in the [Phase 4 register](phase4_table_review.csv) at `163650f7fbf`. The [Phase 5 register](phase5_table_review.csv) records source paths relative to `tldw_Server_API/app`, representative operations, ownership evidence and a next check for each name. Counts describe logical names across schemas. They do not count physical databases or incidents.

## Credentials and workers

All four credential entries and 18 worker entries received a caller review.

| Decision | Names | Evidence |
| --- | ---: | --- |
| Changed | 6 | Three credential boundaries, workflow schedules, research wait links and recurring task runs |
| Tested | 10 | External OAuth state, two chat workflow guards, five scheduled-task repositories, saved workflow definitions and workflow runs |
| Parent check | 4 | Artifact, event, step and attempt handlers authorize the parent run. Check internal maintenance and export paths separately. |
| Privileged | 2 | Sandbox usage reporting requires admin. Listing the webhook dead-letter queue across tenants requires admin and workflow run-control permission. |

### What changed

* [MCP scope checks](../../tldw_Server_API/app/services/mcp_credential_scope.py) verify the persisted server and managed reference against the profile or assignment. A team must belong to the specified organization. User targets require current membership to inherit organization or team resources. Same-scope grants must match the owner ID. Global servers remain shareable. A disabled or unavailable grant cannot silently use configured slot material. The [broker](../../tldw_Server_API/app/services/mcp_credential_broker_service.py) checks again during material selection. The local encrypted backend refuses references registered to another backend. These checks assume trusted policy sources and authenticated callers. They do not turn reference IDs into authorizations or add database-wide row policies.
* [Workflow and ACP schedules](../../tldw_Server_API/app/services/workflows_scheduler.py) use the request tenant, with the existing default for absent or blank claims. Admin permission can override the owner check within the tenant. Cron registration includes the tenant and dispatch checks the owner. The database checks tenant and user on scoped edits, deletions and delayed status writes. Internal calls without a request still depend on trusted lookup of the schedule. Legacy owner fallback remains for private per-user stores. Malformed owners cannot select an account in shared PostgreSQL or explicitly shared scheduler files.
* [Research checkpoint resume](../../tldw_Server_API/app/core/Workflows/research_wait_bridge.py) carries the approving principal and tenant into the database. Both selection and claim require a matching workflow run. The worker rechecks the parent before resuming. Two users can have matching research and checkpoint identifiers without advancing one another's workflows.
* [Recurring questions](../../tldw_Server_API/app/services/scheduled_task_recurring_question_worker.py) use the persisted queue owner. The worker rejects a missing or invalid owner, a conflicting payload owner and a run belonging to a different definition before it can execute or cancel the run. The normal producer already writes the owner.

## Remaining verification

The other 230 names comprise 173 open entries and 57 SQLite declarations. This pass inspected Python SQL literals under the application tree, excluding tests. The scan found 2,769 references across 184 files for 247 of the 252 names. It counted literal FROM, JOIN, UPDATE and DELETE FROM matches, including repeated references and migration code. It looked for selected identity and object fields following WHERE. The register includes representative locations and combines fields across matches. Field detection does not establish which table an alias belongs to, what a dynamic fragment adds, or whether a trusted principal supplied the value.

| Static evidence | Names | Next check |
| --- | ---: | --- |
| Scope signal | 184 | Trace mutations without direct user or tenant fields to a verified parent, database file or service identity. |
| Parent signal | 11 | Confirm the caller checks the parent before using the object or writer ID. |
| Caller review | 30 | Start with evaluation datasets and updates, approval decisions, moderation records, feedback and monitoring alerts. Check the selected user file and actual role. |
| Insert sample | 3 | Prior register located insertions into two audit logs and registration-code usage. Check readers and retention jobs. |
| Dynamic | 1 | Trace memory retrieval and the dynamic user purge for `episodic_memories`. |
| Declaration | 1 | Confirm whether `media_collection_runs` is populated on any supported deployment. |

Application-level fixes leave the PostgreSQL RLS baseline unchanged. The 28 dynamically named declarations reported by the separate CI guard may overlap these names. The register is a snapshot. The [inventory test](../../tldw_Server_API/tests/CI/test_phase5_access_review.py) checks historical membership and evidence paths.

## Deployment checks

1. Review existing profile and assignment grants and memberships in staging. Confirm that a legitimate inherited credential works, then remove the membership and confirm access stops. Recreate stale bindings only after verifying the intended owner.
2. Check shared schedules and queued jobs for missing or inconsistent owners. Earlier ACP schedules were stored under the default tenant. Compare affected rows with authoritative tenant records and recreate them in the correct tenant if necessary. Quarantine ambiguous jobs instead of filling in a default identity.
3. Drain older workers before rolling out the API and workers together. No schema migration or automatic reassignment is included. Verify a delayed schedule, a recurring question and a research checkpoint with two different accounts. Check that the second account's history and wait status remain unchanged.

No new ADR is required. This work enforces existing ownership boundaries. [ADR-086](../ADR/086-authoritative-provider-credential-scope.md) is related proposed guidance for a different MCP credential path.
