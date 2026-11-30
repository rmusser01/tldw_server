---
id: TASK-15853
title: An int owner_user_id breaks Jobs quota and fair-share checks on PostgreSQL
status: To Do
labels:
- jobs
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Four producers pass owner_user_id as an int (reminders_scheduler, scheduled_task_automation_scheduler, reading_digest_scheduler, scheduled_task_automation_service) and nothing normalizes it before the SQL (core/Jobs/manager.py _build_create_job_command). The jobs INSERT stores it as text, but with JOBS_QUOTA_MAX_QUEUED or JOBS_QUOTA_SUBMITS_PER_MIN set create_job fails on PostgreSQL with operator does not exist (text compared with an integer bind), and with JOBS_MAX_PER_USER or JOBS_MAX_PER_ORG set the per-user count fails, the error is swallowed and the limit silently does not apply. Found by the pre-flight scan of TASK-15851; older than it.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 _build_create_job_command stores the owner as text for every producer
- [ ] #2 A PostgreSQL test with a queue quota set admits a job from an int-owner producer, and one with a per-user limit set counts that owner's active jobs
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Renumbered from TASK-15703 on 2026-11-29, for the same reason as TASK-15852.
Renumbered a second time on 2026-11-29, from TASK-15773: open pull requests took TASK-15771 to TASK-15773 while this branch was still local. The ids named in the notes above are the current ones.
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
