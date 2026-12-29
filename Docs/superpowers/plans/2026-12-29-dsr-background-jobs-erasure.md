# Data-subject erasure of background jobs

Task: TASK-18620. ADR required: yes, `Docs/ADR/374-data-subject-erasure-of-background-jobs.md`, because it sets a durable
rule for privacy, persistence and running jobs.

**Goal:** an erasure of notes, chats, media or embeddings leaves no job record with the user's text, on SQLite and PostgreSQL.

## Stage 1: Jobs database

- `core/DB_Management/jobs_subject_erasure.py`: count and one-transaction erase.
- `staged_upload.py`: remove one erased job's upload folder.
- Embeddings Redis stages and the archive upload reconciler stop the work of a cancelled job.
- Files that only a job knows about are removed.
- Tests on both databases: every table for two owners, running job, rerun, failure and retry, counters, row security.

**Status:** Complete

## Stage 2: Request service

- `background_jobs` category, automatic selection, first in order, stop on failure, repeat until complete, refusal of
  requests recorded earlier.

**Status:** Complete

## Stage 3: Admin screens

- Category and explanation in `DataSubjectRequestsSection.tsx` and `DataOpsPage.tsx`.

**Status:** Complete

## Stage 4: Verification

- Jobs, admin and erasure suites, linters, frontend checks, trial merge with TASK-18590, Opus review.

**Status:** Complete
