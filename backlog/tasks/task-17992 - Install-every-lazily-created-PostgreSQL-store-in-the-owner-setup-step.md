---
id: TASK-17992
title: Install every lazily created PostgreSQL store in the owner setup step
status: To Do
created_date: 2026-12-26 01:15
priority: medium
updated_date: 2026-12-26 01:17
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Found in the live check of PR 6035; the same on dev. Some stores install their tables on first use, which a restricted role cannot do. Core Jobs (ensure_jobs_tables_pg) and workflow schedules run their schema statements at every start, so their workers are skipped unless JOBS_DB_URL and WORKFLOWS_SCHEDULER_DATABASE_URL use a role that owns those tables. Chatbooks jobs and provider keys work once their tables exist, but a new installation served only by the restricted role never gets them.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 The documented owner step installs all of these tables on a new database
- [ ] #2 Jobs and workflow schedules start under a role that has only row access when their schema is current
- [ ] #3 The deployment guide lists the roles and grants, or states which stores need their own owner role
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
JOBS_PG_SKIP_SCHEMA_INIT=1 already lets a restricted role serve Core Jobs once the owner has installed the tables (Jobs/manager.py); document it or detect a current schema instead. WORKFLOWS_SCHEDULER_DATABASE_URL has no such setting. chatbooks_cleanup_service.py omits CharactersRAGDBError from its handled errors, so on an installation without the Chatbooks tables its cleanup loop stops until restart.
Two more statements fail under the restricted role without harm to users: the MCP media module's health check creates _mcp_healthcheck every minute, so the module shows as degraded but keeps working, and Prompt Studio creates idx_ps_prompt_family at start.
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
