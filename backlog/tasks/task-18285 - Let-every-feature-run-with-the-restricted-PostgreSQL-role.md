---
id: TASK-18285
title: Let every feature run with the restricted PostgreSQL role
status: To Do
labels:
- security
- postgres
- watchlists
- evaluations
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Several stores run CREATE TABLE each time a process first uses them. PostgreSQL refuses that for a serving role without the CREATE right, even when the table already exists. Found in the reviews of PR 6035 and confirmed with the restricted role on a real server; older than that PR.

Accounts database:
- MCP Hub: repos/mcp_hub_repo.py
- SSO account links, also used to take back a locked account: repos/federated_identity_repo.py, account_lock.py
- Backup schedules, including backup_schedule_run_state: repos/backup_schedules_repo.py
- Maintenance rotation runs: repos/maintenance_rotation_runs_repo.py
- Reuse of already ingested videos: repos/media_ingest_dedupe_repo.py
- Privilege trends: PrivilegeMaps/trends.py
- Connectors: Connectors_DB.py (works once an owner has created the tables)
- Audio quota tiers: Usage/audio_quota.py (works once an owner has created the tables; a refusal is swallowed today)
- VN policy profiles: VNPolicy_DB.py
- Resource policies: Resource_Governance_Policy_Admin.py

Content database:
- Watchlists: Watchlists_DB.py
- Evaluations: Evaluations_DB.py
- RAG feedback analytics: RAG/rag_service/analytics_db.py

Other: the sandbox cluster store (Sandbox/store.py) and Jobs on PostgreSQL unless JOBS_PG_SKIP_SCHEMA_INIT is set (Jobs/manager.py). These two were found by reading the code only.

Create the tables in the owner commands and let the serving role only check them, as ManagedSecretRefsRepo does with repository_readiness.py.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 Every feature in the description works with a NOSUPERUSER NOBYPASSRLS role that has no CREATE right, after an owner has prepared the schema
- [ ] #2 The restricted role gets a clear error and changes nothing when the schema is missing or outdated
- [ ] #3 Docs/Operations/Phase_4_access_review.md lists the owner step and no longer names this limit
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
<!-- SECTION:FINAL_SUMMARY:END -->

## Definition of Done
<!-- DOD:BEGIN -->
- [ ] #1 Acceptance criteria completed
- [ ] #2 Tests or verification recorded
- [ ] #3 Documentation updated when relevant
- [ ] #4 Bandit run for touched code when applicable or document non-code/environment skip
- [ ] #5 Final summary added
- [ ] #6 Known skips or blockers documented
<!-- DOD:END -->
