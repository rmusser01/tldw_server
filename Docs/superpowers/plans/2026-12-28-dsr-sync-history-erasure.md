# Data-subject erasure of Sync history

Task: TASK-18590. ADR required: yes, `Docs/ADR/373-data-subject-erasure-of-sync-history.md`, because it sets a durable
rule for privacy, persistence and device access.

**Goal:** an erasure of notes, chats or media leaves no Sync copy and no device that can restore one.

## Stage 1: Sync store

- `core/DB_Management/subject_sync.py`: count, note-file check, one-transaction erase, `sync_outbox` erase.
- `core/Sync/v2/blob_store.py`: delete one dataset folder, delete one staged upload, set aside and settle shared files.
- Tests on SQLite and PostgreSQL: every dataset table emptied for one owner and unchanged for another, revoked device
  stays refused, relinking gives an empty dataset, a failure part-way rolls back and a second run completes, shared file
  kept while another user needs it, deletion-ledger dataset still accepted.

**Status:** Complete

## Stage 2: Chat continuity and orchestration

- `ChatSyncH4Service.erase_history()`.
- `core/Sync/v2/subject_erasure.py`: both possible Sync stores, chat continuity, then the unsent queue.

**Status:** Complete

## Stage 3: Request service

- `sync_history` category, automatic selection, first in order, stop on failure, note-file refusal at preview and execution.

**Status:** Complete

## Stage 4: Admin screens

- Category and explanation in `DataSubjectRequestsSection.tsx` and `DataOpsPage.tsx`.

**Status:** Complete

## Stage 5: Verification

- Erasure, Sync, Notes deletion and admin suites; ruff, mypy, Bandit, static lint suite, frontend checks; Opus review.

**Status:** In Progress
