---
id: TASK-17991
title: Open Chatbooks exports under a PostgreSQL role without schema rights
status: Done
created_date: 2026-12-26 01:13
priority: high
updated_date: 2026-12-26 01:18
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Found in the live check of PR 6035. ChatbookService runs CREATE TABLE IF NOT EXISTS for export_jobs and import_jobs on every request. PostgreSQL refuses that for a role without CREATE on the schema even when the tables exist, so every export list, download and new export returned 500 under the restricted role the README asks for. The code is the same on dev.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Existing export and import job tables are used without schema statements
- [x] #2 Missing or outdated tables are still created or upgraded by a role that may do so
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Core Jobs has its own schema step under a restricted role; see TASK-17992.
Exports answered 500 under the restricted role because the service repeated CREATE TABLE on every use. It now returns early when both job tables are current. The PostgreSQL test failed before the fix with a permission error. No documentation change needed.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Exports and imports work under a database role without schema rights.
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
