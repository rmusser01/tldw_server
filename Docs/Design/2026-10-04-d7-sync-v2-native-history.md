# D7: native history for Sync v2 owners

- **Date:** 2026-10-04
- **Status:** §3 is implemented on `feat/chat-sync-v2-native-history`. §5.2 and §5.3 are fixed on `fix/sync-v2-unenrolled-delete` (#3181, #3182). The migration in §5.3 and the tombstone rule in §5.4 are on `fix/sync-v2-placeholder-and-device-tombstone`. The owner's decisions Q7 and Q8 of 2026-10-19 (the §5.4 rule for chats and notes, and the id-only tombstone of a direct delete in §5.2) are on `fix/sync-v2-satisfied-tombstones-all`. §4.2 (the outbox) and the fix for §5.1 are built in Wave 12 of #3101 (#3182, `ux/burndown-wave12`), with decision 35's durable tombstones for §5.2, the periodic sweep and the drain at a device's push or pull. Wave 12b implements §4.1 through that outbox. Wave 12c-A/B adds updates to already-synced conversations. §6 records what the owner has decided and what is still open.
- **Tracking:** epic #3101 · E2 #3126 · D7 design PR #3165, §8 Q4 ("Sync v2 users are in scope")
- **Builds on:** P3 (PR #3174, client-supplied chat id). Independent of P1 (#3171) and P2; see §8 for the merge.
- **Code base:** `origin/feat/chat-idempotent-create-p3 @ a96114f238`. Line numbers are on that commit.
- **Path shorthand:** `api/` = `tldw_Server_API/app/`; `ui/` = `apps/packages/ui/src/`.

---

## Summary

A user with an active Sync v2 profile (the Chatbook desktop client plus the WebUI on one account) could not use the WebUI's native history owner at all. Capture, admission and settlement returned 409 `sync_owner_unsupported`, and a chat could not be created with a client id (409 `sync_client_chat_id_unsupported`). After D1 (P4) that user could not send from the WebUI.

**What works now for a Sync v2 owner**

| Step | Route | Result |
|---|---|---|
| Create the chat with a client id (P3) | `POST /chats/` with `id` | Same replay (200), conflict (409) and trash (410) rules as without Sync. Publishes one `chat.conversation` upsert. |
| Capture a selection | `POST /chat/conversations/{id}/history/selection` | Allowed, except for a chat bound to a character (below). A read; publishes nothing. |
| Confirm a reviewed legacy path | `POST /chat/conversations/{id}/history/legacy-projection` | Allowed. Server-local; publishes nothing. |
| Admit the user turn | `POST /chats/{id}/messages` with `tldw_history_selection_v1` | Publishes one `chat.message` append. |
| Settle the reply | `POST /chats/{id}/messages` with `tldw_history_admission_v1` | Publishes one `chat.message` append. |

This is the client-managed turn the WebUI uses for ordinary chats today: capture, admit, a stateless `/chat/completions` (`save_to_db: false`, no conversation id), settle.

**Server-settled turns** with selected history, including character chats and saved-question Retry, use the transactional outbox (§4.1). Images stay on the server; only stored text is published.

**What is still refused for a Sync v2 owner**

- Selected durable `tldw_turn` requests and document chat writes.
- Client-managed message writes with an image (400 `sync_v2_binary_message_unsupported`).
- The character routes `complete-v2` and `completions/persist`, message edit, chat restore and permanent delete. These were already refused under Sync v2 and are unchanged.

**Four defects found on the base branch** are listed in §5. The second (a delete that blocked the dataset), the third (the placeholder persona, including the rows that already hold it) and the fourth (a device's delete that blocked the dataset) are fixed. The first is fixed by the outbox (§4.2, Wave 12): the rows reach the other devices.

---

## 1. How Sync v2 writes a chat today

Sync v2 is an append-only log of envelopes per dataset, plus a projection of that log into the owner's ChaChaNotes database.

- **A profile is active** when the user has the default personal Chatbook dataset (`api/core/Sync/v2/server_origin.py:293-308`). The check is per user. Nothing records which conversations are in the dataset.
- **An ordinary API write is routed through the log.** With an active profile, `POST /chats/`, `PUT /chats/{id}`, `DELETE /chats/{id}`, `POST /chats/{id}/messages` and `DELETE /messages/{id}` call `capture_server_origin_mutation` (`server_origin.py:103-197`) for chats in the global scope. Workspace chats are never routed. A delete is routed only for rows the dataset holds (§5.2).
  1. It appends an accepted envelope (`chat.conversation` upsert or tombstone, `chat.message` append or tombstone) from the reserved device `server-origin`.
  2. A materializer writes the row (`api/core/Sync/v2/materializers/chat.py:18-256`, using `upsert_conversation_from_sync` and `append_message_from_sync`, `api/core/DB_Management/chacha/conversation_store.py:636`, `chacha/message_store.py:1675`).
  3. It records object state (revision, payload hash, cursor) and marks the envelope applied.
- **The log comes first.** If step 2 fails the envelope stays pending or failed, and repair replays it later. The projection is designed to be replayable from the envelope alone.
- **One fence per dataset.** Projection takes a dataset-wide lock (`api/core/DB_Management/Sync_DB.py:2579-2642`). An envelope is not projected while an earlier one is unapplied (`:2815-2859`), and no new envelope is accepted while a projected conflict is unresolved (`:7539-7561`).
- **Other devices** pull accepted envelopes in cursor order (`api/core/Sync/v2/service.py:10772-10824`) and push their own, which go through the same materializers.
- **A Sync-written message carries Sync metadata.** `append_message_from_sync` stamps `message_metadata.extra_json.sync_v2` (stable id, payload hash, revision) on the row (`message_store.py:1931-1958`).

## 2. Why history selection was refused

The refusal was deliberate. The H1 design says (`Docs/Design/2026-09-16-chatbook-h1-history-selection-design.md:165-167`):

> Existing sync routing must be respected, but cannot be used as permission to materialize H1 state natively. Before mutation, route through an adapter that supports retained selection/admission, or return `unsupported_history_capability` without writes. In H1 that adapter is not implemented.

So each versioned entry point checked for an active profile and stopped before any write:

| Entry point | Refusal on the base commit |
|---|---|
| Admission and settlement through `MessageCreate` | `api/api/v1/endpoints/character_messages.py:424-427` |
| Capture | `api/api/v1/endpoints/chat.py:8299-8300` |
| Legacy projection confirm | `chat.py:8340-8341` |
| Server-settled completion | `chat.py:4615-4616` |
| Client chat id (P3) | `api/api/v1/endpoints/character_chat_sessions.py:4642-4650, 4745-4747` |

Capture is a read, but it is also the capability handshake: a client that cannot capture sends no versioned write. That is why it was refused too.

Three properties of a versioned write make the ordinary route (log first, materializer second) unusable for it:

1. **It is validated and written in one owner transaction.** `append_selected_history_input` re-resolves the selection under the conversation lock and appends in the same transaction (`message_store.py:700-782`). A refusal (`stale_selection`, and P1's `history_branch_changed`) must leave nothing behind. An envelope accepted first could not be taken back, and an envelope that cannot be projected blocks every later one in the dataset.
2. **The materializer cannot write owner provenance.** `history_admission_json` is owner-only (`message_store.py:648-653`: "public CRUD and sync never call this seam"), and the envelope must not carry it.
3. **Sync metadata would break settlement.** The admission stores a digest of the input row that includes its metadata (`message_store.py:655-683, 778-781`). If the materializer stamped `sync_v2` metadata on the row afterwards, the digest would change and settlement would fail with `stale_parent` (`:904-908`).

The client-id refusal had a similar cause: the id is claimed, and the create fingerprint stored, by the conversation INSERT (P3). The Sync materializer upserts and knows nothing of the fingerprint.

## 3. What this change does

### 3.1 The mechanism: applied capture

The order is reversed for these writes. The owner write commits first, inside the Sync fence, and is then recorded in the log as an envelope that is already applied.

`capture_applied_server_origin_write` (`api/core/Sync/v2/server_origin.py`) does this in one Sync transaction (`SyncV2Store.projection_fence`):

1. **Take the dataset projection fence.** No other envelope can be accepted or projected for the dataset until the transaction ends.
2. **Check before writing.**
   - The dataset policy allows server-origin writes, and the domain is enrolled.
   - No id the write is about to create has Sync history that is not applied.
   - If one of those ids is not in the log yet, no projected conflict is unresolved. A pure replay skips this check, so an idempotent retry still answers while the dataset is blocked.
3. **Run the owner write.** It commits in ChaChaNotes. If it raises, nothing is recorded and the error reaches the client unchanged.
4. **Record what it wrote.** For each new object: one accepted envelope, its object state, and `apply_status = applied`. No materializer runs, so the row keeps its owner provenance and gets no Sync metadata. An object that already has Sync history is skipped.

The helper is general. The three callers are the message admission, the message settlement and the client-id create.

### 3.2 Envelopes

Each write emits the same envelope an ordinary Sync-routed write would, so another device needs no new handling.

| Write | Domain / operation | `object_id` | `parent_id` | Payload |
|---|---|---|---|---|
| Client-id create | `chat.conversation` / `upsert` | the client's chat id | none | The same fields as the ordinary Sync create: `title`, `root_id`, assistant identity, `state`, `topic_label`, `cluster_id`, `source`, `external_ref`, `rating`, `client_id`, `scope_type`, `workspace_id` |
| Admission | `chat.message` / `append` | the client's message id | the chat id | `conversation_id`, `parent_message_id` (the last selected message, or null), `sender`, `content`, `timestamp`, `client_id` |
| Settlement | `chat.message` / `append` | the client's reply id | the chat id | The same fields; `parent_message_id` is the admitted input |

Every envelope has `device_id = server-origin`, `object_revision = 1`, no base, `status = accepted`, `apply_status = applied`, and object state with the payload hash. The payload is read back from the stored row, so it carries what the owner transaction wrote: the parent and timestamp of a message, the normalized state of a chat.

**Not in any envelope:** the selection, the admission, `history_admission_json`, the create fingerprint, and reviewed legacy projections. These are the server owner's own state.

### 3.3 Ordering, idempotency and conflicts

- **Ordering.** A chat's envelope precedes its messages, and an input precedes its reply, because each is published before its request returns. Settlement also publishes the admitted input first if that input is not in the log (see the failure window below).
- **Idempotency.** The message id (or chat id) is the identity. A repeated admission, settlement or create runs the same idempotent owner write and finds the object already in the log, so it publishes nothing twice. The envelope id is derived from the object id, so a second insert could not create a duplicate either.
- **Later Sync writes.** Because object state is recorded, a later rename, message delete or chat delete finds its base and applies normally. A device push into the conversation applies normally.
- **Id collision with another device.** A device that pushes a message id the server already published gets a conflict at push time, as for any reused id. Nothing is projected and the dataset is not blocked.
- **Blocked dataset.** If a projected conflict is unresolved, new versioned writes return 503 `sync_server_origin_append_failed` before the owner write. This matches ordinary Sync-routed writes. The one conflict the server clears by itself is the stranded tombstone described in §5.2.
- **Busy fence.** If the fence cannot be taken (a lock timeout), the request returns the same 503 before the owner write.
- **Replay and repair.** `repair` re-runs applied envelopes. The materializer sees matching object state and does nothing, so the owner's row is not rewritten.

### 3.4 The one failure window

The owner commit and the Sync commit are two commits. If the process dies between them, or the Sync database fails at that moment, the message exists on the server and is not in the log.

- The client gets an error (503, or a dropped connection), never a success.
- **The retry repairs it.** Admission, settlement and client-id create are idempotent, and the same request sent again publishes the row it finds.
- Settlement publishes an unpublished input before the reply, even if the admission was never retried.
- A replayed client-id create publishes a chat whose first capture was lost.

What is not repaired: a client that never retries, or that retries with a new message id (which adds a second message). The first row then stays out of the log until something else publishes it. It can still be deleted (§5.2). §4.2 is the durable fix; Wave 12 wires it for the unversioned completion save and for direct deletes, not for this client-managed turn, which still relies on the retry.

A server-origin write that fails after its owner commit is logged at warning level with the dataset and object ids.

### 3.5 A plain chat stays plain when Sync upserts it

A chat created with a client id and no assistant is stored as a plain chat. On the base branch, the first rename through Sync would have rewritten it as persona `sync-v2` (§5.3). The conversation materializer no longer invents that persona: an upsert that names no assistant is stored with none, for a chat that is already stored and for one first seen through Sync.

### 3.6 Capture of character chats and saved questions

The handshake allows selected completions and existing-input Retry independently of Sync enrollment. Ownership and scope are checked again at admission. The optional `include_saved_context_rows_support` flag requests `native_completion_v1.saved_context_rows_supported`: the server includes saved system instructions and removes assistant error envelopes. Older servers without this flag retain client settlement for these rows.

### 3.7 Behaviour without Sync v2

Unchanged. With no active profile the same code path runs the owner write directly and never opens the Sync store. Workspace chats are never routed through Sync.

---

## 4. Server publication and remaining work

### 4.1 Server-settled turns (`/chat/completions` with a selection)

**Built in Wave 12b (#3182, decisions 48-50).** Publish through the outbox only. Unlike client-managed turns, the server generates the IDs and consumes the selection once. Retrying the request is neither safe nor necessary for publication.

1. After validating ownership, check the current profile for the global save. Note the found conversation before admission, so the transaction queues the conversation before the input chain.
2. Under the conversation lock, validate the selection and append the user and tool inputs. Queue each ID on the same connection without modifying the admission digest. A stale selection queues nothing. Existing-input Retry, Regenerate and Continue reuse the question.
3. Enqueue each settled reply or tool row with its own write. The normal drain follows the final save. A provider failure after admission leaves the question available to a later drain. Recover lost drains through the same push, pull and sweep paths as §4.2.

The owner retains generation metadata, including the finish reason. Sync publishes stored text, not images, private admission proofs or generation metadata. This does not backfill earlier client-settled replies or add support for sources at settlement.

### 4.2 A durable record of unpublished rows (transactional outbox)

**Status: built in Wave 12 (#3182)** for the unversioned completion save (§5.1) and the direct deletes of §5.2 (decision 35). Server-settled turns (§4.1) use it in Wave 12b (decision 37); the other writers that skip Sync are wired in Wave 12c (decision 33). The build is recorded in `Docs/Development/2026-11-12-ux-burndown/wave12-log.md`.

**Problem.** §3.4 relies on a client retry. Three cases have none: a client that goes away, server-settled turns (§4.1), and the unversioned completion save (§5.1).

**The table.** ChaChaNotes introduced `sync_outbox` in SQLite v93 and PostgreSQL v99. SQLite v105 and PostgreSQL v111 add `update` without changing existing sequence numbers, retry state or PostgreSQL owner policies.

- One row per owner and object, with its domain (`chat.conversation`, `chat.message` or `notes.note`), the parent chat of a message, and a kind: `create`, `update` (conversations and notes only), or `tombstone` with an id-only payload. Updates refer to stored state; no text is copied into the outbox.
- A state (`pending` or `failed`), the attempts and the last error code.
- No foreign keys, so a row outlives a hard delete of its object. On PostgreSQL, row-level security is forced, by owner.
- There is no backfill: rows written before the migration are enrollment (§4.3).

**Who writes it.** Every row is written in the ChaChaNotes transaction of the row it names, so neither commits without the other:

- `/chat/completions` with `save_to_db` and no selection, for an owner with an active profile, in a global chat: the chat if the request creates it, and every system, user, retry-instruction, assistant and tool row it saves. The legacy regenerate re-parent stays local (§4.5). The request decides once, before its first write (`api/core/Chat/sync_outbox_arming.py`). A save into an existing chat also records that chat, in each of its message transactions and ahead of the messages, under a savepoint so that a chat row that cannot be written never takes the messages' rows with it; the chat keeps the row and sequence of its first enqueue (§4.3). A workspace-scoped save is not recorded, unless it forks its workspace chat into a new global chat (the chat's assistant does not match): the owner's profile is looked up then, and the new chat and its rows are recorded as any global save's.
- Both conversation PATCH aliases, including keyword replacement, and the auto-tag and clustering workers enqueue global conversation updates for active Chat owners. They start a best-effort drain after commit. Keyword projections keep their separate Notes authority. Workspace and document-linked conversations are not published.
- A direct delete of a message or chat Sync never saw, and a Notes Trash purge whose tombstone Sync cannot take now: the id-only tombstone (§5.2).

**The drain** (`drain_sync_outbox` in `api/core/Sync/v2/outbox.py`) publishes an owner's pending rows in order as applied server-origin envelopes, as an applied capture records a create (§3.1), under the dataset fence.

- Rows are published as stored, as text; image bytes stay on the server (decision 34).
- A deleted create can publish an id-only tombstone, never its content. An update never creates a tombstone, enrolls an unseen object, or revives a deleted object.
- Under the projection fence an update waits for a matching applied head and state. A changed payload becomes the next revision on that base. A matching hash settles without another revision, including after a lost acknowledgement. The Notes create and update reader uses the same four fields as the routed writer.
- It drops what must never be published: a workspace chat, an object another dataset of the owner holds (Q9), a tombstone of a row that is still live in the owner's database, and every row the owner's default dataset itself refuses (a client-private policy, or a domain it does not enrol).
- A pending create or update covers further edits. A completion can promote an update into a create for enrollment. Each edit advances an internal generation without changing queue order. The drain settles only the kind and generation it listed, so an edit that arrived after publication stays pending. A tombstone replaces either kind under a new sequence so that a chat's tombstone follows its messages.
- A device replacing the whole object before the drain can supersede the pending edit. The drain publishes current state, not an edit history. A local version can advance without a Sync revision (for example, a tagging watermark); a later device projection can reset it to the Sync revision, requiring a stale editor to reload.
- A blocked dataset or a Sync failure leaves the row pending, with an attempt counted on the row at fault. A history that has not applied yet under a delete also waits, since it may still apply.
- A row fails (`failed`, never retried) when an adapter refuses it, or when its own publication fails with the same error 10 drains in a row once it has been queued an hour, so the rows after it go on. Only an error of the row's own counts: a blocked dataset, or a database or network error (a driver, connection or timeout error, wherever it happened), never fails a row in an ordinary outage. Both backends raise most statement errors as the same bare `DatabaseError` as a lost connection, so the drain cannot tell a statement that fails the same way every time from an outage: such an error met publishing a row fails that row once it has repeated 100 attempts in a row over at least 7 days (`error_since` on the row), with an ERROR log naming the owner and the error classes. A failed row is kept 30 days for diagnosis, then a drain deletes it.
- A message create never goes ahead of its chat. A chat create that fails takes its pending message creates with it, and a message create whose chat the dataset holds no history of is refused (`sync_parent_not_published`). Such a refusal is retried: a later pass that lists the chat's create (a later save into the chat writes it when the first one's row was lost) reopens those messages and publishes them right after the chat, whether it publishes the chat or finds Sync already has it; within a pass, a chat create always goes ahead of the message creates listed with it. Message tombstones still publish: a device holding a copy outside Sync applies them.
- The owner commit, the Sync commit and the outbox delete are three commits. If the last one is lost, the next drain finds the object already published and drops the row, so no device receives it twice.

**When it runs.**

- **Inline, after a completion's last save:** after the non-streamed reply (and its tool loop), and at the end of the stream's finalizer, after the tool rows. It does not run after a provider failure, or when the profile lookup failed; those rows wait.
- **At the start of a device's push or pull,** for the owner's default personal dataset, so the device receives those rows in the same exchange (`SyncV2Service`, with the drainer the Sync factory injects).
- **By a periodic sweep** over every owner with an active profile (`services/sync_outbox_drain_service.py`), for what neither published: a blocked dataset, a busy fence, a Sync outage. It is on by default and off under pytest (`SYNC_V2_OUTBOX_DRAIN_ENABLED`), runs every 300 seconds (each process's first pass after a random wait of up to a quarter of that), and warns once about a row pending for a day.

The inline drain and the push/pull drain are the same drainer (`api/core/Sync/v2/outbox_drainer.py`):

- It reads at most `SYNC_V2_OUTBOX_DRAIN_BATCH` rows (200).
- The reply never waits for it: the inline drain is started on the drainer's own pool and the reply, its tool results and the stream's `[DONE]` go out at once.
- A push or pull waits for its drain first, at most `SYNC_V2_OUTBOX_DRAIN_REQUEST_WAIT_SEC` (2 seconds), so the device receives the rows in that exchange; a drain still running then finishes in the background. That bounds the wait, not the drain: the drain keeps the projection fence, and a push's own projection can queue behind it (on PostgreSQL up to the fence's 10-second lock timeout, then a retryable `sync_projection_busy`).
- In each process an owner is drained by one drain at a time. A drain that finds the owner claimed leaves the rows to the drain holding it and does not wait.
- A push or pull skips its drain for 60 seconds after an unresolved conflict that blocks the dataset refused the owner's next row (`sync_projection_predecessor_unresolved`), so a device that exchanges every few seconds does not retry a refused drain, under the fence, each time. The sweep is not held back, and a push settles a stranded tombstone before its drain.
- Each drain runs in its own ChaCha operation and never fails the save, the reply, the push or the pull.
- The drainer's pool is shut down with the app (the executor registry) without waiting for a drain: one not yet started is cancelled and its rows stay pending.

The settings are in `Docs/Operations/Env_Vars.md`.

**What it does not cover.** The client-managed turn (§3.4) still relies on its retry. Enrollment of rows that predate the profile is §4.3.

### 4.3 Conversations that predate the profile (enrollment)

**Problem.** Nothing publishes chats that existed before the profile was activated. Their new messages are published with a parent and a conversation the other device has never seen. This is also true of ordinary Sync-routed writes on the base branch.

The completion save (§4.2) covers its own case: a save into a chat it did not create also enqueues the chat, once per request and before its first message, so the drain publishes the chat ahead of the turn, or drops it when Sync already has it. The chat's older messages are still not published; that remains enrollment.

**Options**

- **A. Leave it.** New turns in an old chat reach the other device without their history.
- **B. Enroll on first write.** Publish the conversation and every live message, parents first, the first time a Sync-routed write touches the chat. Complete, but a long chat is thousands of envelopes in one request.
- **C. An explicit backfill.** A job the user starts ("Sync my existing chats"), using the outbox from §4.2 as its queue.

**Recommendation: C**, built on §4.2. The H1 design assigned enrollment to "H4"; this is that work.

Three things the backfill has to decide, found while fixing §5.2 and §5.4:

- A chat that is not enrolled can be deleted on the server, and that delete publishes nothing (§5.2). Its rows stay in the database as soft-deleted rows with no Sync history.
- A device can enrol a row the server already holds by pushing the same id with the same content. The adoption does not look at `deleted`, so a row deleted on the server before the device's push stays deleted there while the log, and every other device, has it live. The backfill should either skip such rows or publish their tombstones.
- The other direction is covered: a device that deletes a message the server holds outside Sync pushes a tombstone, and the server deletes its copy (§5.4).

### 4.4 Messages from other devices are unversioned

**Problem.** A message the Chatbook client pushes has no owner provenance. The history snapshot treats it as legacy data (`message_store.py:284-305`):

- A chat written only by the device, as one parent chain, is read as a graph. The WebUI can continue it without a review.
- Device messages without parent ids, or a device message whose parent is a WebUI message, make the chat `legacy_review_required`. The user must confirm a path (the review this change now allows under Sync) before the next WebUI send, and again after the device appends more.

So two devices can take turns in one conversation, but each hand-over from the device to the WebUI costs a review. All three cases are covered by tests (§7).

**Options**

- **A. Leave it.** Correct, but clumsy.
- **B. Mark a pushed message that names its parent as graph data.** The materializer would write the interpretation tag only (`{"interpretation": {"kind": "parent_graph_v1"}}`), not an admission. H1 forbids Sync from writing owner authority, so this needs the H1 owner's agreement. It also needs the Chatbook client to always send `parent_message_id`.
- **C. Loosen the classifier** to accept an unversioned row whose parent is versioned. This weakens the check for real legacy data.

**Recommendation: B**, as its own change with its own contract tests.

### 4.5 Character routes and edits

The legacy regenerate path can fill in a missing parent on an existing reply.
This stays server-local: M1 message appends cannot carry an edit to an existing
message (Wave 12c decision 54). Conversation updates do not change that rule.

`complete-v2`, `completions/persist` (`character_chat_sessions.py:6420, 8505`) and message edit (`character_messages.py:1014-1020`) stay refused under Sync v2. For D7's CM-01, Edit & resend is an admission at the edited message's parent, which this change supports. An in-place edit is still refused. No change is proposed here.

---

## 5. Defects found on the base branch

These existed before this change. §5.2 and §5.3 are fixed on `fix/sync-v2-unenrolled-delete` (#3181, #3182); the migration in §5.3 and §5.4 are fixed on `fix/sync-v2-placeholder-and-device-tombstone`. Q7 and Q8 (§6) extend §5.4 and §5.2 on `fix/sync-v2-satisfied-tombstones-all`. §5.1 is fixed by the outbox in Wave 12 (#3182).

### 5.1 An unversioned completion save publishes nothing (fixed by the outbox, #3182)

**Fixed in Wave 12.** With an active profile, the save records each row in the outbox in its own transaction, and the drain publishes them, the chat first and then the messages in save order (§4.2). Nothing is refused (decision 20; §6 Q4). A test pulls the turn into a second device, streamed and not, on SQLite and PostgreSQL, including an inline drain that was lost or failed (`tldw_Server_API/tests/Sync/test_sync_v2_completion_outbox_end_to_end.py`). The analysis below is what led there.

With an active profile, `POST /chat/completions` with `save_to_db: true` and no selection writes the system, user and assistant rows directly. No envelope and no object state are written. Verified with a probe: three rows, an empty log. `chat.py` has no Sync capture on this path; only the character routes are guarded.

Effect: other devices never see these messages. Since §5.2 they can be deleted like any other row, so they are no longer a risk to the dataset.

Neither of the two possible fixes was shipped as a bug fix.

| Fix | Can it lose or duplicate data? | Why it was not shipped |
|---|---|---|
| Publish the rows with an applied capture | Yes, both | The server generates the message ids, so the request is not idempotent. A capture lost after the owner commit is never published, and the client's retry saves a second set of messages. The reply is saved in the stream's finalizer, where nothing retries a capture that was cut short. Rows with images or tool calls do not fit the M1 `chat.message` payload. This is §4.1 again and needs the outbox (§4.2). |
| Refuse the save with 409, before the provider call and any write | No | It turns a send that works today into an error. The UI package sends `save_to_db: true` without a selection whenever no history turn is in play (`ui/models/index.ts:146-149`, where the default is `!temporaryChat`; `ui/hooks/chat-modes/chatModePipeline.ts:716` forces `false` only for a client-managed turn), and so can any OpenAI-compatible client. Which of those flows a Sync v2 owner reaches was not audited. A refusal first needs a signal the client can read before it sends (§6 Q2). |

Refusal is the only one of the two that cannot lose or duplicate data, so it is the fix to ship once the clients can handle it. The place is `chat.py`, before `_build_context_and_messages_compat`: `build_context_and_messages` (`api/core/Chat/chat_service.py`) both decides `should_persist` and writes the user turn. Publication becomes possible with §4.2.

The outbox removes both objections to publication: a lost capture is published by the next drain, and the server-generated ids do not matter, because nothing is captured inline and the client does not retry the save. So the owner kept the save working, and Wave 12 publishes it (decision 20).

### 5.2 Deleting a row Sync never saw blocked the dataset (fixed, #3181)

**The defect.** With an active profile, `DELETE /messages/{id}` (or deleting the chat) for a message with no object state appended a tombstone, which the materializer rejected as `message_base_conflict` / `missing_server_message` (`materializers/chat.py:363-380`). The request returned 503, the conflict stayed unresolved, and every later Sync-routed write for that user returned 503 `sync_server_origin_append_failed`. A chat with no object state could not be deleted at all: the store refuses a `chat.conversation` tombstone without a base at insert (`_validate_envelope_contract` in `api/core/DB_Management/Sync_DB.py`), so that request returned 503 without blocking anything.

Rows this applied to: any chat that predates the profile (§4.3), the rows from §5.1, and a row left by the window in §3.4.

**The rule now.** `delete_unenrolled_server_origin_objects` (`api/core/Sync/v2/server_origin.py`) checks each row a delete names, inside the dataset projection fence.

| The dataset holds | The delete |
|---|---|
| No current head and no object state for the row | Direct: the same soft delete as without a profile. Then a tombstone that carries only the id is published (Q8, below). |
| Anything else | A tombstone through the log, as before. |

- **Message delete.** One row.
- **Chat delete.** The chat and its live messages are checked in one pass. Unpublished messages are deleted directly, in one transaction, and then published by id. Published messages are tombstoned in order. The chat goes last: by a tombstone if it is published, directly and then by id if it is not.
- **A chat with both kinds of row.** Only the published rows produce ordinary tombstones; the others are published by id. If an unresolved conflict blocks the dataset and any row needs a tombstone, the request is refused before anything is deleted.
- **A row whose envelope is accepted but not applied** counts as published, because a pull delivers pending envelopes. Its delete is refused by the head check at insert and appends nothing.
- **The chat row of a published chat** is not touched by a direct message delete. Without a profile a message delete also bumps the chat's version; with one, only the log changes a published chat.
- **A client-private dataset** cannot be written by the server front end, so the delete is refused there as before (409).

**Why delete directly, and not publish first.** The alternative was to publish the row with an applied capture and then tombstone it.

| | Direct delete | Publish, then tombstone |
|---|---|---|
| What other devices receive | Nothing. They never had the row. | The content of the deleted message, then its tombstone. |
| The log | Unchanged. | Keeps the deleted content. The log is append-only. |
| A chat that predates the profile | Deleted with no envelope. | Needs the chat and every message published first, two envelopes per row in one request. This is enrollment (§4.3) as a side effect of a delete. |
| Rows M1 cannot carry (images, tool calls) | Deleted. | Cannot be published, so they still could not be deleted. |
| While another conflict blocks the dataset | Works. Nothing is appended. | Refused. |
| A device that holds a copy by another route | Not told. See route 2 below. | Told, by the tombstone. |

Since §5.4 there is a third option: a tombstone for such a row is applied instead of rejected, so the server can publish a tombstone alone, which carries the id and no content. It was first left out, because it adds envelopes for rows nobody else has, and it went to the owner (§6).

**The id-only tombstone (owner decision Q8, 2026-10-19).** After a direct delete, the server publishes a tombstone of each row it deleted. It reaches a device that holds a copy by route 2 below, without putting the deleted content in the log. The payload is the one an ordinary tombstone of the row carries: for a message the id, `deleted`, the chat id and the owner; for a chat the id, `deleted` and the owner.

- **How it is recorded.** As an applied capture records a create (§3.1): one first-revision envelope from `server-origin` with no base, accepted and already `applied`, and object state with `deleted = true`. No materializer runs; the row is already deleted. It goes to the owner's default personal dataset, like every server-origin write, and names the owner in its routing metadata.
- **What a device does with it** is the rule in §5.4. A device that never had the row applies it as a no-op: it records the object as tombstoned and changes nothing else. A device that keeps a copy outside Sync deletes it. A device that later pushes its own copy of the id meets the tombstone as the object's head, so that push is a push conflict, which blocks nothing, and the device pulls the delete.
- **Cost.** One envelope per row deleted this way. A chat that predates the profile costs one per live message and one for the chat. Each is recorded in the same Sync transaction, under the dataset fence, as the check that allowed its direct delete.
- **Idempotent.** A second delete of the row finds the tombstone as its head, so the row counts as published and nothing is published twice. The route answers 404 before that anyway: the row is already deleted.
- **It never blocks.** While an unresolved conflict blocks the dataset, the row is still deleted directly and nothing is published then: the dataset accepts no new history. If the Sync transaction fails after the direct delete, the row stays deleted, nothing is published then, the failure is logged and the request succeeds.
- **It is not lost (owner decision 35, Wave 12).** The direct delete records the id-only tombstone in the outbox (§4.2), in the delete's own transaction, and the drain publishes it once the conflict is resolved or Sync is back, so a device that keeps a copy is told then. Whether Sync takes the tombstone is known only after the delete commits, so the record is written every time; when the tombstone was published at once, or another dataset holds the row (below), the drain drops it. The Notes Trash purge does the same. Before decision 35, a device that kept a copy was never told.
- **Not for a row another dataset of the owner holds** (route 3 below). That row has Sync history there, and a device that holds it there would read a tombstone in the default dataset as not its own to apply (§5.4) and record a conflict. It is deleted directly, as before, and nothing is published.
- **Notes** are not deleted directly: the note route always deletes through the log. A note Sync never saw is covered by Q7 instead (see "Notes" at the end of this section).

**Can a device hold a copy of such a row?** Three routes were checked.

1. *Through this dataset.* Only if an envelope for the row exists. A pull also delivers envelopes that are accepted but not applied, which is why the rule asks for no current head and not only for no object state.
2. *Under the same id, without Sync.* Yes. `append_message_from_sync` (`api/core/DB_Management/chacha/message_store.py`) adopts a stored row that has no Sync metadata when a device pushes the same id with the same content, so a device can enrol a row the server already has. Before Q8, if the server deleted that row directly first, the device's later push was applied and the other devices received the message, while the server row stayed deleted and object state said it was live. Now the id-only tombstone is the object's head, so that push is a push conflict, which blocks nothing, and the device pulls the delete (`test_a_device_that_later_publishes_its_own_copy_of_a_directly_deleted_row_is_told_it_was_deleted`). A row deleted before the profile existed is still adopted, because the adoption does not look at `deleted`. What a first sync should do with rows deleted on one side belongs to §4.3.
3. *Through another dataset of the same user.* This one is from reading the code; it was not run. Server-origin writes go to the default personal dataset only, and the check is against that dataset. A row that a device pushed into another dataset is deleted on the server with no tombstone there. Before the fix its delete blocked the default dataset. Since Q8 nothing is published for it either (above). Workspace chats were already deleted directly.

**A dataset that is already blocked** by this defect recovers on the next server-origin write (a send, a chat create or rename, a delete, a note write) and on the next push from any device. `SyncV2Service.settle_stranded_tombstones` resolves the stranded conflict with `skip` when all of these hold.

- The conflict is `chat.message` / `message_base_conflict` with reason `missing_server_message`, or, since Q7, `chat.conversation` or `notes.note` / `whole_object_conflict` with reason `missing_server_object`.
- Its envelope is a tombstone from `server-origin`, accepted, with `apply_status = conflict`. A message tombstone also has no base.
- The object still has no object state.

`skip` marks the envelope `superseded` (`sync_conflict_skipped`), restores the object's head and dismisses the conflict with the note `server_origin_tombstone_of_object_without_sync_history`. Nothing is lost by it:

- no device received the tombstone, because a pull withholds conflicted and superseded envelopes and stops at the blocking one;
- nothing was projected from it;
- its request returned 503, so no client was told the delete happened.

The row it named is left as it is, and deleting it again now works. A device's stranded tombstone is settled differently: it is applied (§5.4). Every other conflict is left for review.

A conflict can still be cleared by hand:

1. `GET /api/v1/sync/conflicts?dataset_id=…&status=unresolved`
2. `POST /api/v1/sync/conflicts/resolve` with `{"dataset_id": …, "device_id": …, "resolutions": [{"conflict_id": …, "action": "skip"}]}`

**Notes (changed by Q7).** A server-origin `notes.note` tombstone for a note with no object state used to be refused at insert ("tombstones require base metadata"), so such a note could not be deleted through the API while the profile was active. The store now accepts it and the notes materializer applies it as satisfied (§5.4). So the note route's delete soft-deletes the row, with what an ordinary Sync delete does to a note, and its tombstone, which carries no content (`deleted_at`, `reason`), reaches the other devices. That is Q8 for notes, through the log instead of a direct delete. Because it goes through the log, an unresolved conflict that blocks the dataset still refuses it, as it refuses every note write. Whether notes that predate the profile are enrolled when it is created was not checked.

### 5.3 A Sync upsert stored a plain chat as persona `sync-v2` (fixed, #3182)

**The defect.** The conversation materializer filled in `assistant_kind = persona`, `assistant_id = sync-v2` when a payload had no assistant identity. No such persona exists, so persona admission (`require_current_persona`, `api/core/Persona/conversation_admission.py`) answered 404 `persona_not_found` for the chat, on `POST /chat/completions` with its conversation id among other routes.

- On the base branch this also rewrote an existing plain chat on any later upsert, such as a rename. The WebUI reads the stored identity to choose how to send (`ui/hooks/chat/effective-assistant-state.ts`), so a renamed chat would have been treated as a persona chat for a persona that does not exist. This is from reading the code; it was not run in a browser.
- `feat/chat-sync-v2-native-history` fixed that case only: an already plain chat stayed plain.

**New upserts.** An upsert is the whole chat. One that names no assistant is stored with none, whether the chat is new or already stored. The special case for an already plain chat is gone with the placeholder. A payload that names an assistant is stored as named.

- A chat created by an id-less `POST /chats/`, or by a device push with no assistant, is a plain chat.
- An upsert without an assistant on a chat that has one clears it. It did before too, to the placeholder. The server's own upserts are built from the stored row and always carry the identity. A device must send it as well.

**Rows that already hold the placeholder** are repaired by a migration (owner decision, §6): ChaChaNotes SQLite v75 → v76, PostgreSQL v79 → v80.

```sql
UPDATE conversations
   SET assistant_kind = NULL,
       assistant_id = NULL,
       persona_memory_mode = NULL,
       assistant_startup_json = NULL
 WHERE assistant_kind = 'persona'
   AND assistant_id = 'sync-v2'
   AND character_id IS NULL
   AND NOT EXISTS (
       SELECT 1 FROM persona_profiles AS profile
        WHERE profile.id = 'sync-v2'
          AND profile.user_id = conversations.client_id
   )
```

- **Which rows.** Only the exact placeholder: both values are compared exactly. A persona that is only *named* `sync-v2` has another id and is not matched, and neither is `sync-v2-custom` or `SYNC-V2`. A chat whose owner has, or had, a persona profile with id `sync-v2` (a deleted profile counts) is that owner's own binding and is left alone; another owner's profile with that id does not protect it. Chats in trash are repaired too, so a restored chat is plain.
- **What changes on the row.** The four columns that make up a binding. A plain chat cannot keep a memory mode (`_normalize_conversation_assistant_identity` rejects it), and startup provenance belongs to a binding the chat never really had. `character_id` is NULL by the predicate. `version` and `last_modified` do not move: nothing was edited, and under Sync the row version is the object revision.
- **Other tables.** None holds a chat's binding. A Workspace startup receipt holds a digest of it, and a replay compares that digest with the current row. The placeholder was written by `upsert_conversation_from_sync`, which invalidates the chat's receipts in the same transaction when the binding changes, and an invalidated receipt stays invalid. So the repair does not bring a receipt back, and it leaves the table alone.
- **A turn in flight across the upgrade.** From reading the code, not run: a history selection binds a digest of the stored identity (`storage_context_digest`, `chacha/message_store.py`). One captured on such a chat before the upgrade no longer matches after it and is refused as stale.
- **Readers.** After the repair the row is a plain chat for every reader (persona admission, the completion context, the chat response, the WebUI's send path), with no special case in any of them.
- **PostgreSQL.** One database holds every owner's chats, and `conversations` has a forced tenant policy. A role that bypasses row-level security (the documented superuser setup) sees all rows. A table owner that does not bypass it would repair only the rows its session sees and then record the version. So the migration takes an ACCESS EXCLUSIVE lock on the table, lifts the forced policy for the owner, repairs, and restores the policy before the version bump, as the PostgreSQL migrations v56 to v60 do for `notes`. A role that is neither owner nor exempt is refused with a `SchemaError`.
- **Idempotent.** A second run matches nothing. The version is bumped in the same transaction, and a failure rolls back both.

**No envelope is appended, and Sync state is untouched.** The repair is a server-local correction of a server-local artefact.

- The placeholder was invented while projecting. The envelope that created such a chat names no assistant, on the server-origin route and on a device push alike. Clearing the row makes the projection agree with the log.
- Object state holds the payload hash and cursor of the last envelope, not anything read from the row. The next upsert finds its base as before.
- The placeholder did reach the log in one way. A rename through the server API was built from the stored row, so that envelope carries `persona` / `sync-v2`, and a device that received it can echo it. A corrective envelope cannot come from a schema migration: the migration has no Sync store (another file on SQLite, another database on PostgreSQL), cannot take the dataset fence, and the dataset may be blocked or client-private. It is not needed either: the conversation materializer now reads that identity in a payload as no assistant, under the same rule as the migration (`ConversationStore.is_retired_sync_placeholder_assistant`), so a replay or an echo projects a plain chat, and the next server-origin upsert of the chat publishes the corrected payload on the current base.

The client-managed turn sends no conversation id to `/chat/completions`, so it never met this defect. A server-settled turn did (§4.1).

### 5.4 A device's tombstone of a message the server does not have blocked the dataset (fixed)

**The defect.** Verified with a probe. A device that pushed a `chat.message` tombstone for a message the dataset holds no state for got `message_base_conflict` / `missing_server_message`, the same rejection as §5.2. The conflict blocked the dataset, and no other device received the delete. A device has such a message when it predates the profile, or when it was created and deleted offline.

**Owner decision.** Do not reject it at insert: "that would indicate a sync issue and blocking it wouldn't help fix things, at least with a delete it'd be deleted both sides."

**The rule.** The end state the tombstone asks for is "gone". When the dataset has no object state for the message, that already holds, so `ChatMessageMaterializer` applies the tombstone.

| For that id the server holds | Result |
|---|---|
| Nothing | Applied as a no-op. |
| A row with no Sync history (a copy kept outside Sync) in a chat this owner holds | The row is soft-deleted, and the tombstone is applied. |
| Object state | Unchanged: the base must match, otherwise it is a conflict. |
| A row that carries Sync history, but no object state in this dataset | Refused at push as a conflict that blocks nothing (`message_base_conflict`, reason `held_by_other_sync_history`; owner decision of 2026-10-23, PR #3299). The row was projected from other Sync history and is not this tombstone's to delete. Before, it was applied as a projection conflict (`missing_server_message`) that blocked the dataset; the materializer keeps that as a fallback for a row that turns foreign between push and apply. |

- The envelope is accepted with `apply_status = applied`. No conflict is recorded and the dataset is not blocked.
- Object state records the message as tombstoned: the envelope's revision, hash and cursor, `deleted = true`.
- Only chats the projection's owner holds are searched. The lookup is by message id, and on PostgreSQL one database holds every owner's messages; with no object state tying the id to this owner, the chat's owner is the only thing that does.
- The rule does not depend on where the tombstone came from. Since Q8 the server publishes one, already applied, for a row it deletes directly (§5.2).
- The rule is for a tombstone with no base, which is what a device sends for a message it never synced. One that names a base while the dataset has no head for the message claims server history that does not exist. The head check refuses it at push as `stale_base_state`, as before. That is a push conflict, so nothing is blocked, and the same delete sent without a base is applied.

**Convergence.** Every replica that applies the tombstone under this rule ends at "gone", whatever it started with.

| Replica | Before | After the tombstone |
|---|---|---|
| The device that pushed it | Already deleted locally | Its push is accepted and applied. |
| The server | No row, or a copy outside Sync | No live row. |
| A third device that never had the message | Nothing | A pull delivers the tombstone; applying it is a no-op. |
| A third device that kept a copy outside Sync | A live copy | A pull delivers the tombstone; the same rule deletes the copy. |
| A third device that created the same id offline and pushes it later | A live, unpublished message | Its append has no base, and the tombstone is the object's head, so the head check refuses it as a push conflict. That is not a projection conflict and blocks nothing. The device pulls the tombstone and deletes its copy. |

The delete reaches the other devices because the tombstone is an ordinary applied envelope. Under the old behaviour it was a conflicted one, which a pull withholds. Nothing is resurrected: object state is tombstoned, and an append that got past the head check would meet `message_deleted_conflict` in the materializer.

The two "third device" rows that hold a copy are tested with a second projection that runs this materializer on its own database. A device client that projects envelopes with other code has to follow the same rule; a client that rejects the tombstone instead keeps its copy and diverges.

**A dataset that is already blocked** by a device's tombstone recovers on the next push from any device and on the next server-origin write. `SyncV2Service.settle_stranded_tombstones` applies the stranded tombstone under the rule above, so the delete the device asked for is honoured and delivered, not discarded. Its conflict record is closed as `resolved` with the action `apply_on_retry`. A device that pushes its stranded tombstone again also gets it applied. The server's own stranded tombstone is still resolved with `skip` (§5.2), and every other conflict is left for review.

**Conversations and notes (owner decision Q7, 2026-10-19).** The same rule now applies to a device's tombstone of a chat or a note the dataset holds no state for. Before, such a tombstone did not block the dataset, but it did not help either: the delete never reached the other devices, and the device got an error for a state that already held.

| The tombstone | Before Q7 |
|---|---|
| Has no base | `push` raised `SyncStoreError` ("tombstones require base metadata") from the store contract. The whole call failed, including the envelopes after it in the batch. |
| Has a base | A push conflict (`stale_base_state`): the head check finds no head. |

What changed, together:

1. **The store contract** (`_validate_envelope_contract`, `api/core/DB_Management/Sync_DB.py`). A `chat.conversation` or `notes.note` tombstone may come without a base. `notes.provenance` keeps the rule: it is deleted with its note, from the note's own head. A partial base and an update without a base are still refused.
2. **The head check** (`_require_expected_current_head`) is not changed, so the three domains follow one rule. It already accepts a tombstone without a base when the object has no head, and refuses one when the object has a head. A tombstone that names a base the dataset never issued is still a push conflict (`stale_base_state`), as for messages: it claims history that does not exist, nothing is blocked, and the same delete sent without a base is applied. The earlier draft of this list proposed accepting it; matching messages was preferred.
3. **`ChatConversationMaterializer` and `NotesMaterializer`** (`materializers/satisfied_tombstone.py` holds the shared part). With no object state, a tombstone is applied as satisfied, with or without a base: a base can only name history that never reached a projection here, such as an upsert a reviewer skipped. Object state records the object as tombstoned. A copy the owner keeps outside Sync is soft-deleted:
   - a chat by `tombstone_unsynced_conversation_from_sync`: the chat row only, as for any Sync chat tombstone; its messages are hidden with it and are deleted by their own tombstones;
   - a note by `tombstone_unsynced_note_from_sync`, with what an ordinary Sync delete does to a note: provenance, clipper sidecars, graph and Studio state.

   The lookup is by id and by owner (`client_id`), as for messages. On PostgreSQL that keeps out every other owner's rows, whether or not the role bypasses row-level security; under the forced tenant policy the same calls work and see only the owner's rows. On SQLite, where each owner has a database of their own, a row written under another `client_id` label is not reached either. Messages behave the same.
4. **What is refused.** A push conflict that blocks nothing (`whole_object_conflict`, reason `held_by_other_sync_history`; owner decision of 2026-10-23, PR #3299). The device is told, the object stays, and later writes are not held up behind it. Messages with other Sync history are refused the same way. This applies to:
   - a row another live dataset of the owner holds a head or object state for. Chats and notes keep no Sync metadata on the row, so the owner's other datasets are asked instead. The server's own tombstone is exempt: it comes from the owner deleting that very row through the API;
   - a chat Sync cannot carry (a native bundle or a pending projection). Sync never deletes one.

   The push checks this read-only (`foreign_device_tombstone` on each materializer, `is_foreign_device_tombstone` in `materializers/satisfied_tombstone.py`). The materializers keep the old projection conflict (`missing_server_object`) only as a fallback for an object that turns foreign between push and apply. A conflict of that kind recorded before this change is still left for review.
5. **Records that point at a note** were checked against a note known only by such a tombstone, which the server may hold no row for. A `notes.link` to it waits, as it did while the note was unknown (`_never_live_here` in `domain_adapters/notes_link.py`); the server's own tombstone had a row to delete, so a link can still name that note. A task or a task activity is a push conflict (the parent is deleted), a folder or keyword link is rejected (the dependency is deleted), and provenance needs a live parent, as before. Attachments do not read the note's head.

The guarantees are those of messages:

| | A chat or a note the dataset never held |
|---|---|
| The push | Accepted and `applied`. No conflict, and the dataset is not blocked. The envelopes after it in the batch go through. |
| Object state | Tombstoned: the envelope's revision, hash and cursor, `deleted = true`. |
| The server's copy | A copy this owner keeps outside Sync is soft-deleted. Another owner's row is never reached. |
| Other devices | A pull delivers the tombstone. A replica that never had the object applies it as a no-op; one that kept a copy deletes it. |
| A later create of the id | Refused by the head check as a push conflict, which blocks nothing. The device pulls the delete. |
| The same push again | An idempotent replay: the same envelope, still applied. |
| Real conflicts | A tombstone whose base disagrees with an object the dataset holds, and one without a base for an object the dataset holds, are still push conflicts. |

**A dataset that is already blocked** by such a tombstone (`whole_object_conflict` / `missing_server_object`, the tombstone accepted with `apply_status = conflict`, the object still without state) recovers on the same triggers as for messages: the next push from any device, the device's push of the same tombstone, and the next server-origin write. A device's tombstone is applied and its conflict closed as `resolved` with `apply_on_retry`. The server's own is resolved with `skip`. One the rule still refuses (a row another dataset holds) is left for review, as is every other conflict. A *failed* tombstone of such an object, which the old materializers left when no row carried the id, is applied by `repair` (`failed_only`).

Still open: a contract violation in one envelope raises out of `push` and fails the whole call. It should become a rejection of that envelope.

---

## 6. Questions for the owner

1. **§4.2 outbox.** Approve a small ChaChaNotes table and migration to make publication durable? It is the prerequisite for server-settled turns under Sync v2. Decided (2026-11-19, decision 20 of #3101): approved, and the current save behaviour stays until it lands. Built in Wave 12 (§4.2); decision 35 (2026-12-11) adds the durable tombstones of §5.2.
2. **§4.1 timing.** P5 moves every chat to server-settled turns. Should P5 wait for §4.2 and §4.1, or should P5 keep the client-managed turn for Sync v2 owners until they land? The second needs a signal the client can read before it dispatches. The 409 on `/chat/completions` comes too late: the WebUI has already marked the turn as dispatched and would keep an "unknown outcome" record. The capture response is the natural place for that signal. Decided (2026-11-23, Wave 8 of #3101): P5 keeps the client-managed turn for Sync v2 owners until the outbox lands (#3182). The signal is `native_completion_v1.supported` on the capture. Wave 12b enables this signal for eligible Sync owners (decisions 37 and 48-50).
3. **§4.4.** Is it acceptable for the Sync materializer to mark a pushed message as graph data when it names its parent? Does the Chatbook client send `parent_message_id` on every message?
4. **§5.1.** Decided: wait. The unversioned completion save is not refused now; it waits for the outbox (§4.2). Shipped in Wave 12 (§5.1).
5. **§5.3.** Decided: migrate. Shipped (§5.3).
6. **§5.4, messages.** Decided: a device's tombstone of a message the server does not have is not rejected and must not block. Shipped (§5.4).
7. **§5.4, conversations and notes.** Decided (2026-10-19): yes, the same rule as for messages. Shipped (§5.4).
8. **§5.2.** Decided (2026-10-19): yes, the server's direct delete of a row Sync never saw also publishes a tombstone that carries only the id, at one envelope per row. Shipped (§5.2) for messages and chats. A device that never had the row applies it as a no-op. A note is deleted through the log and is covered by Q7.
9. **§5.4, objects other Sync history holds.** Decided (2026-10-23, code review of PR #3299): a device's tombstone of a chat, note or message that another dataset of the owner holds, of a native chat, or of a workspace chat is refused at push as a conflict that blocks nothing, instead of a projection conflict that blocks the dataset. Shipped (§5.4, item 4).

**Review notes, not changed (2026-10-23).**

- *Row version.* A tombstone of a row kept outside Sync stores the tombstone's revision as the row's `version`. That can lower a local optimistic-lock counter (a note edited to version 5 becomes version 1). Messages (#3198) do the same; a later local edit of a deleted row is refused anyway.
- *Note route and other datasets.* The note route's delete always captures a server-origin tombstone, which is exempt from the "held by another dataset" check, while §5.2 publishes nothing for a chat or message another dataset holds. A note held only by another dataset is therefore deleted and its tombstone published into the default dataset. Bring the note route under the same rule if that case becomes real.
- *Two deletes from the same base.* A device that deletes a held object from a base another delete already replaced gets a `stale_base_state` push conflict that blocks nothing but is left unresolved for review. Settling a tombstone whose head is already a tombstone would close it.
- *Older devices.* No Sync v2 client lives in this repository. Before release, confirm that clients treat a pulled tombstone of an id they never had as a no-op; §5.2 sends one per directly deleted row.

## 7. Tests

- `tldw_Server_API/tests/Sync/test_sync_v2_applied_server_origin_capture.py`: the helper. One applied envelope and object state per object, in order; a refused write records nothing and its own error is passed through; replay, including while the dataset is blocked; a lost capture and a failed Sync commit repaired by the retry; a partly recorded capture rolls back as a whole; refusals before the write (blocked dataset, unavailable fence, unapplied history on a claimed id, client-private policy, missing dataset, unsupported adapter version); tombstone and pull afterwards; full repair leaves the row untouched.
- `tldw_Server_API/tests/Sync/test_sync_v2_native_history_capture.py`: the routes, with a real Sync service and a separate materializer handle on the same database, as the service factory wires it. Capture, admit and settle; capture of a character chat still refused; a second turn; a second device pulls and applies the envelopes into its own database; replays; refusals; both repair paths; a blocked dataset; image refusal; chat delete; a rename that keeps a plain chat plain; a device push into the conversation (and the review it then requires); a turn that continues a chat the device wrote; a device push that reuses a published id; legacy review; the client-id create rules (201, 200 replay, rename then replay, 409, 410, lost capture, concurrent duplicates, character chat, workspace chat); and the same turn with no profile.
- `tldw_Server_API/tests/Sync/test_sync_v2_chat_materializer.py`: an upsert that names no assistant keeps an existing plain chat plain, creates a plain chat, and clears a stored placeholder; one that names an assistant is stored as named; one that names the retired placeholder is stored plain, unless the owner has that persona (§5.3).
- `tldw_Server_API/tests/DB_Management/test_sync_placeholder_assistant_migration.py` (§5.3), on SQLite and PostgreSQL: the placeholder is cleared, in trash too, with its memory mode and startup provenance; every other identity is untouched, including look-alikes and a real persona with that id, live or deleted; version and timestamps do not move; idempotent on reopen and when the migration runs twice; an interrupted run rolls back the repair and the version. PostgreSQL only: all owners are repaired in one run, another owner's persona does not protect a chat, and under a role that does not bypass row-level security the hidden rows are repaired and the forced policy is restored.
- `tldw_Server_API/tests/ChaChaNotesDB/test_chacha_conversation_store.py`: which identity counts as the retired placeholder.
- `tldw_Server_API/tests/Sync/test_sync_v2_satisfied_tombstone.py` (§5.4): a device's tombstone of a message the server never had is applied with tombstoned object state and no conflict; later writes succeed; a replayed push; the server's copy outside Sync is deleted; a third device receives the tombstone; a replica that never had the message and one that kept a copy both end at "gone"; a later append of the same id is refused without blocking; a tombstone that disagrees with a held message, one that names a base the dataset never issued, a row with other Sync history and another owner's message are left alone; recovery of a blocked dataset from a server write, a push, a re-push and a versioned write, and the conflicts it must leave.
- `tldw_Server_API/tests/ChaChaNotesDB/test_chacha_message_store.py`: the store method behind the rule (absent, deleted, replayed, other Sync history, another owner).
- `tldw_Server_API/tests/Sync/test_sync_v2_satisfied_tombstone_objects.py` (§5.4, Q7), for a chat and a note: the store contract (a tombstone without a base is accepted; a partial base, an update without a base and a provenance tombstone without a base are still refused); a device's tombstone of an object the server never had is applied with tombstoned object state and no conflict, and no longer fails the rest of the push; later writes succeed; a replayed push; a copy outside Sync is deleted, and one already deleted stays deleted; a third device receives the tombstone; a replica that never had the object and one that kept a copy both end at "gone"; a later create of the id is a push conflict that blocks nothing; a base that disagrees with a held object, a tombstone without a base of a held object and a base the dataset never issued are still conflicts; another owner's row, a row another dataset of the owner holds and a native chat are left alone; the note route deletes a note Sync never saw and publishes its tombstone; recovery of a blocked dataset from a server write, a push and a re-push, the server's own stranded tombstone skipped, and the conflicts recovery must leave; a failed tombstone applied by repair.
- `tldw_Server_API/tests/ChaChaNotesDB/test_chacha_conversation_store.py` and `test_chacha_note_store.py`: the store methods behind the rule (absent, deleted, replayed, already deleted, another owner, an empty id; a native chat is left alone).
- `tldw_Server_API/tests/Sync/test_sync_v2_notes_link_materializer.py`: a link to a note known only by a device's tombstone without a base waits; one to a note the server deleted that way is accepted.
- `tldw_Server_API/tests/Sync/test_sync_v2_unenrolled_delete.py` (§5.2): the delete routes and the helper. A message and a chat Sync never saw are deleted directly and published by id (Q8: the id-only payloads, the messages before the chat, tombstoned object state), and later writes still succeed; nothing is published while another conflict blocks the dataset, or for a row another dataset of the owner holds; a device that never had the row applies its tombstone as a no-op, one that kept a copy deletes it, and one that later pushes its own copy gets a push conflict; a second delete publishes nothing twice; the helper publishes only what it deleted, keeps a committed delete when publication fails, and refuses a tombstone that is not a delete; a row whose capture was lost; chats with both kinds of row, in both directions; a published delete still tombstones and reaches a second device; a row with a pending envelope is not deleted directly; a blocked dataset (direct delete still works, a needed tombstone refuses the whole request); stale versions; what follows a direct delete (a retried admission); recovery of a dataset blocked by the old behaviour, from an ordinary write, a retried delete and a versioned write, and the conflicts it must leave alone; and the same deletes with no profile.
- `tldw_Server_API/tests/Sync/test_sync_v2_unenrolled_delete_postgres_contract.py`: the delete routes (with their id-only tombstones, and a blocked dataset that publishes nothing) and the device tombstone rule for a message, a chat and a note, with the chat database on PostgreSQL and with the Sync store on PostgreSQL; a tombstone that names another owner's message, chat or note in the shared database; and the chat and note store methods run as a role that does not bypass the forced row-level security policy.
- `tldw_Server_API/tests/Chat_NEW/integration/test_history_selection_api.py`: opt-in capabilities, enrollment changes, server-owned settlement and duplicate refusal.

## 8. Merge notes

- **P1 (#3171)** edits the same lines of `character_messages.send_message`. Resolve by adding `history_branch=message_data.tldw_history_branch` to the `append_selected_history_input` call inside `history_write`, and `**exc.details` to the 409. One closure serves both the Sync and the non-Sync path, so the leaf check then applies to Sync v2 owners too. A `history_branch_changed` refusal is raised inside the owner write, so it records nothing.
- **OpenAPI fingerprint.** `POST /chats/` changed its description and its 409 description; nothing else in the schema changed. Regenerate the fingerprint after merging with any other PR that touches it.
- **`sync_client_chat_id_unsupported`** no longer exists. P4 needs no special case for Sync v2 owners.
- **`fix/sync-v2-unenrolled-delete`** (§5.2, §5.3) is based on `feat/chat-sync-v2-native-history`. It changes `character_messages.delete_message`, `character_chat_sessions.delete_chat_session`, `server_origin.py` and the conversation materializer. No route, schema or docstring changed, so the OpenAPI fingerprint and the privilege snapshot are the same.
- **`fix/sync-v2-placeholder-and-device-tombstone`** (§5.3 migration, §5.4) is based on the P3 stack (`feat/chat-idempotent-create-p3`). It takes the next ChaChaNotes schema versions, SQLite v76 and PostgreSQL v80; another branch that adds a migration must renumber. `SyncV2Service` gains `recover_stranded_tombstones` and `settle_stranded_tombstones`; `push` calls the first before its loop, which costs one conflict lookup per push when nothing is blocked. No route, schema or docstring changed, so the OpenAPI fingerprint and the privilege snapshot are the same.
- **`fix/sync-v2-satisfied-tombstones-all`** (Q7, Q8) is based on `dev`. It adds no ChaChaNotes or Sync schema migration. No route, schema or docstring of a route changed: the OpenAPI fingerprint was regenerated and is unchanged, and the privilege snapshot tests pass. `delete_unenrolled_server_origin_objects` gains `tombstones` and `source`; `SyncDatabase.list_datasets_for_user` gains `connection`; `CharactersRAGDB` gains `tombstone_unsynced_conversation_from_sync` and `tombstone_unsynced_note_from_sync`.
