# ADR-373: Data-subject erasure of Sync history

**Status:** Accepted
**Date:** 2026-12-28
**Backfilled from:** not backfilled
**Decision owner:** rmusser01 (approved the design and the note-file rule on 2026-12-28)
**Related task:** TASK-18590
**Related spec/plan:** `Docs/superpowers/plans/2026-12-28-dsr-sync-history-erasure.md`

## Decision

Erasing a user's notes, chats or media also erases the user's whole Sync footprint and unlinks every device, as a
`sync_history` category that runs before the content categories.

## Context

Erasure deleted notes, chats and media from their own stores but left the Sync v2 copies readable. Linked devices keep
their own copies, so a device that stays linked can upload erased content again. Sync v2 stores one SQLite file per user.
A shared store (`SYNC_V2_DATABASE_URL`, `SYNC_V2_SQLITE_PATH`) is accepted only in single-user mode, and its core tables
are keyed by dataset, not by user.

1. **Selection.** An erasure that selects notes, chats or media also selects `sync_history`. It can be selected alone.
2. **Order.** `sync_history` runs first. If it fails, no content category runs, because a linked device could restore
   what those categories delete. The request is marked failed and can be run again. Every run with a category still
   to finish also repeats `sync_history`, notes, chats and media, because a device linked since the earlier attempt may
   have restored them.
3. **What goes.** Every row of a table with a `dataset_id` in the user's datasets, found from the live schema so that a
   new Sync table is covered without a code change, plus conflict, key, authorization and Personal Context link rows,
   attachment files, staged uploads, the separate chat continuity store with its files, and the user's `sync_outbox` rows.
   Rows and files go inside one write transaction. An interruption keeps the rows, so the next run finds the files again.
   The note attachment records in the Notes database go too. Only Sync writes them, they describe files that are now
   gone, and their foreign key would otherwise stop the Notes category from ever finishing.
4. **What stays.** Revoked device rows without names, labels, versions or capabilities. The permanent note-deletion
   records of ADR-313. Dataset rows are deleted, except those enrolled in a deletion ledger: these return to the empty
   reserved state, because the ledger refuses a user whose enrolled dataset is missing.
5. **Returning devices.** A revoked device stays refused. Chat continuity consent is switched off and its revision
   advanced, so late requests fail. The user must link again, which creates an empty dataset. Whatever that device still
   holds is then uploaded, so the admin screens say to clear devices first.
6. **Note files.** With note attachment sync enabled, Sync holds the only copy of a note's files (ADR-038). An erasure
   that would delete them without selecting Notes is refused before anything is deleted, and checked again under the
   store's lock. Files from older clients count too. So does a recently deleted file until retention releases it.
7. **Shared files.** Uploads outside `attachment.ref` use a content-addressed path that identical files of different
   users share. Such a file is deleted only when no other user's Sync store points to it. The check takes each store's
   write lock after moving the file aside, so an upload in progress either finishes first or writes its own copy. If a
   store cannot be read, the category fails, but only for a user who has such a file.
8. **Workspaces.** Datasets for workspaces the user owns are erased with the rest. Other accounts cannot write to them,
   because each account has its own store.

## Alternatives considered

| Option | Why rejected |
| --- | --- |
| Delete only the envelopes of the erased domains | Linked devices would still hold the content and upload it again. |
| Leave Sync as a choice the admin must tick | An admin could erase notes and leave readable copies behind. |
| Archive datasets instead of deleting them | Low-level writes do not check `archived_at`, so a request in progress could write after the wipe. An archived default dataset also blocks Personal Context linking. |
| Delete note files with a chats-only request | Permanently destroys data the request did not cover. |
| Keep only the note files | Needs part of the dataset, its heads and its capture to stay active. Larger and riskier than asking for Notes. |

## Consequences

- Erasing only media unlinks all devices.
- A user with note files held only in Sync cannot have a chats-only or media-only erasure.
- Requests recorded before this change that would leave Sync copies behind are refused at execution with a message to
  record a new request.
- In multi-user mode with a shared Sync store configured, Sync refuses to open the store, so the category fails until
  the configuration is corrected.
- Not covered: backups, copies on the user's devices, a device linked again while an erasure is running, and the
  separate Personal Context database, which has no erasure category.

## Follow-up

`relocate_legacy_blob`, which has no caller yet, leaves its source file unrecorded. A caller must arrange its removal.
Files that the older upload path stores beside the Notes database, which the Notes category does not delete. Personal rows
in the Jobs database (active jobs, archive, events and receipts), and the Jobs tables added by PR 5993.
