---
id: TASK-18005
title: Keep the other background loops running after a database outage
status: To Do
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Follow-up of TASK-18004. Other loops in app/services retry only a fixed list of errors that leaves out psycopg and asyncpg errors, so an outage during one of their passes can end them until the server is restarted. They did not end in the live check, because they run rarely or are off by default. To check: admin_backup_scheduler, agent_task_jobs_worker, audiobook_jobs_worker, chatbooks_cleanup_service, claims_alerts_scheduler, connectors_worker, ingestion_sources_cleanup_service, llm_usage_aggregator, notifications_prune_service, reading_digest_scheduler, reminders_scheduler, scheduled_task_automation_scheduler, scheduled_task_recurring_question_scheduler, usage_aggregator, workflows_artifact_gc_service, and websub_renewal_loop and _cleanup_worker in core.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 Each loop that uses a database goes on after a database error, with one shared test over all of them
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Also from the review: core_jobs_worker renewal does not catch a general OperationalError, so a brief restart ends renewal and the job is delivered again. Both loops of TASK-18004 do not start when the database is down at startup. In the notification bridge, event delivery and the checkpoint still run on the event loop and can each wait up to 30 seconds once. The command line tools evals_cli, evals_cli_enhanced and migration_tools still print variable values in their own logs.
The Scheduler's PostgreSQL notification listener (postgresql_backend._listen_for_notifications) also ends after an outage. The workers poll every second, so only the early wake-up is lost.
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
