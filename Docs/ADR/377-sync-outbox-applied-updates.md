# ADR-377: Update applied objects through the native Sync outbox

Status: Proposed

Date: 2026-12-19

## Context

Global conversation edits and background enrichment commit in the owner's
database. Waiting for a remote projection conflict would block an otherwise
valid local edit. Reusing a create would enroll old chats and ignore edits
to objects already known to Sync. See [Wave 12c decisions 51-54](../Development/2026-11-12-ux-burndown/wave12b-12c-scope.md).

## Decision

Extend both native histories with a forward migration under [ADR-312](312-converge-native-notes-chat-sync-histories.md).
Queue an update in the writer transaction. A pending create or update covers
the latest stored row. A completion that needs to publish an existing chat
can promote an update into a create. Deletes take precedence. Message
appends remain immutable.

Keep one sequence number while coalescing. Count folded edits in an
`update_generation` column, initially zero on existing rows. A create with
edits can refresh an already enrolled chat; a plain create cannot. Check
the observed kind and generation when settling, so a drain that read the
old row cannot acknowledge or fail a later edit. Checking the local object
version instead would require another read per object and would not distinguish
a plain create from a create with edits after a crash.

If a keyword edit journals before the product commit, retain its original
eligibility as a boolean in the private recovery intent. Only a replay that
performs the conversation write also recreates the outbox row. Old intents
without that flag stay unarmed. No eligibility metadata is sent to devices.

Under the selected dataset's projection fence, publish a changed live row
only against its applied head. Withhold edits if another live dataset also
holds the id: the shared product row does not say which dataset wrote it.
Tie an update's replay key to the revision;
retain existing keys for initial snapshots and deletes. Discard unseen,
deleted, private and identical objects, and retry unapplied history. This
does not change the log-first mutation plans in [ADR-034](034-durable-server-origin-sync-mutation-batches.md).

## Consequences

An update is a request to publish current state, not a snapshot of the edit.
A device that replaces the stored row before the drain can supersede that
edit. Local versions can advance without a Sync revision. The outbox stores
no new content and creates no independent authorization to sync a product.
