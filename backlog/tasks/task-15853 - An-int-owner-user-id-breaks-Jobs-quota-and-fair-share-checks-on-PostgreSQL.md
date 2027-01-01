---
id: TASK-15853
title: An int owner_user_id breaks Jobs quota and fair-share checks on PostgreSQL
status: Done
labels:
- jobs
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Four producers pass owner_user_id as an int (reminders_scheduler, scheduled_task_automation_scheduler, reading_digest_scheduler, scheduled_task_automation_service) and nothing normalizes it before the SQL (core/Jobs/manager.py _build_create_job_command). The jobs INSERT stores it as text, but with JOBS_QUOTA_MAX_QUEUED or JOBS_QUOTA_SUBMITS_PER_MIN set create_job fails on PostgreSQL with operator does not exist (text compared with an integer bind), and with JOBS_MAX_PER_USER or JOBS_MAX_PER_ORG set the per-user count fails, the error is swallowed and the limit silently does not apply. Found by the pre-flight scan of TASK-15851; older than it.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 A PostgreSQL test with a queue quota set admits a job from an int-owner producer, and one with a per-user limit set counts that owner's active jobs
- [x] #2 CreateJobCommand stores the owner as text, so every create and admit path, every producer included, passes text to the SQL
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Renumbered from TASK-15703 on 2026-11-29, for the same reason as TASK-15852.
Renumbered a second time on 2026-11-29, from TASK-15773: open pull requests took TASK-15771 to TASK-15773 while this branch was still local. The ids named in the notes above are the current ones.
2026-11-30: criterion 1 reworded. _build_create_job_command is not on every path (admit_resource_job, retry_failed_job_admission, claims_jobs, semantic_jobs, the workspace clone and operations/resource.py build CreateJobCommand themselves), so the owner is turned into text in CreateJobCommand.__post_init__.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
CreateJobCommand turns any owner into text (None stays None), so the quota SQL and the per-user count get text on every create and admit path; the four producers that pass an int are unchanged. The tests call create_job(owner_user_id=7) directly, as those producers do: on PostgreSQL the submits-per-minute and max-queued quotas admit and count that owner and the per-user limit counts its active jobs, in a plain and in an admin RLS context; a SQLite guard checks the stored value is text.
Tests: Local runs (CI on a pull request to dev runs no test suite). On the pushed code: the two account-lock SQLite files 99 passed; the PostgreSQL lock module 68 passed; the PostgreSQL set of 8 files 98 passed, with 1 fixture error in the setup of the session's first test (TASK-15684); tests/lint and tests/Docs 804 passed; Watchlists, Collections, Claims, Notifications, Workflows, Utils and Services 7915 passed and 43 skipped, with 2 failures and 4 teardown errors in tests this change does not touch, which pass when their files run alone. On the head before the last rebase (it brought 8 lines of application code from dev) and the last commit (tests and records only): tests/AuthNZ_SQLite 802 passed and 1 stale test failed, since fixed; tests/Jobs 2554 passed on SQLite and 4146 on PostgreSQL with RUN_JOBS=1; 9 more test files that name the changed code 337 passed; AuthNZ unit and Admin 4931 passed, and the failures there were dev's own (34 fixed on dev since, 6 fail the same way on plain dev); frontend 7394 passed in the shared UI and 431 in the web app. The pull request lists every run and its comparison with plain dev.
Documentation: ADR 104 (Owner values matched), the CHANGELOG.
Known skips: not checked on a running server (the eleventh wrong code inside a minute answering 429; what a WebSub hub does with a 503; the WebUI link page in a browser). Bandit is not installed locally; ruff's S rules on the touched application files report nothing on a line this change added or changed.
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
