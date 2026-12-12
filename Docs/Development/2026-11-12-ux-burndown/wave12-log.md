# Wave 12 log: the server Sync v2 outbox, #3182 (2026-12-11)

Wave 12 of the /notes and /chat burn-down (#3101). Scope and agreed interfaces: `wave12-outbox-scope.md`. Owner decisions 20 and 33–37 are in the plan.

- Branch: `ux/burndown-wave12`, from `44a07ccc53`.
- Lanes 12A, 12B, 12C and 12E are on the branch with the integration commits below. Lane 12D is being built separately and is added afterwards (§5).
- "Sync doc" is `Docs/Design/2026-10-04-d7-sync-v2-native-history.md`. Paths are under `tldw_Server_API/app/` unless they start with `tldw_Server_API/tests/` or `Docs/`.

## 0. Which outbox this is

The plan says "P7 and the outbox (P15–P17) have not started" (plan, "D7 frontend status"). That wording mixes up two outboxes:

- **P15–P17** are the WebUI's Dexie queue for offline sends (model doc §3.4 and §6.1, Phase 3). Under Q1 ("read-only offline") they are unscheduled. Wave 12 does not touch them.
- **Wave 12** built the server's transactional outbox from the sync doc §4.2, which #3182 needs.

The plan's Status table and decisions are left as they are. This section is the correction.

## 1. What each lane did

| Lane | Commits | What it built |
|---|---|---|
| 12A, schema and store | `712a5d0ab2`, `2f168e2630`, `a932a9a8a3` | The `sync_outbox` table in ChaChaNotes (SQLite v93, PostgreSQL v99, with forced row-level security by owner). The store is `db.sync_outbox`: `enqueue`, `list_pending`, `has_pending`, `delete` and `record_attempt`. `delete` and `record_attempt` take an optional `kind`, so a tombstone that upgraded a create between two commits is not lost. |
| 12B, the drain | `140a17c140`, `a0f0526e4c`, `af9b51c3af`, `cee72d7ecc` | `drain_sync_outbox` (`core/Sync/v2/outbox.py`) publishes an owner's pending rows in order as applied server-origin envelopes. It drops what must never be published (workspace chats, Q9 objects, stale tombstones), leaves rows pending for a blocked dataset or a Sync failure, and marks permanent refusals `failed`. The chat payload builders moved to `core/Sync/v2/chat_payloads.py`. `server_origin.py` gained `publish_unpublished_server_origin_objects`. |
| 12C, the completion save | `39c56c035a`, `5413c293cb` | `core/Chat/sync_outbox_arming.py` decides once per `/chat/completions` request, before the first write, whether its saves go to the outbox. That is a persisted, global, non-media, unversioned save by an owner with an active profile. Each write then enqueues its row in its own transaction: the chat it creates, and the system, user, retry-instruction, assistant, tool and tool-loop rows. |
| 12E, durable tombstones (decision 35) | `fa96757ade`, `02b508ef6f`, `2d797cae3a` | A direct message delete, a direct chat delete and a Notes Trash purge record their id-only tombstone in the outbox, in the delete's own transaction. The drain publishes it once Sync can take it, or drops it when the route already published it. |
| 12D, worker, config and the push/pull drain | not yet on this branch | §5. |

## 2. Integration

1. **`6ff0d2c475` The drain's settle writes are committed on PostgreSQL.** Lane 12D found this.
   - **The bug.** The drain reads the owner's rows, and psycopg leaves that read's implicit transaction open. The store's `delete` and `record_attempt` used `preserve_existing=True`, so they joined that transaction and never committed it.
   - **The effect.** Under an operation-scoped checkout, the published, dropped and failed rows came back when the connection was released. On a thread-local connection, the row locks stayed held.
   - **The fix is in the store.** Both methods commit their own write unless the caller has an explicit transaction open, which they still join. A caller that commits again afterwards is unaffected.
   - **Tests, red first, on PostgreSQL.** For a thread-local connection and an operation checkout, a separate handle sees the published and dropped rows gone, the failed row's attempt recorded, and no row lock held. A caller's explicit transaction that commits or rolls back still decides.
2. **`38ad4a41cc` An inline drain after a completion's last save.** This is §4.2's "published by the next request".
   - **Where it runs.**
     - In `completion_execution._run_chat_non_stream_branch`, after the provider loop. That covers the reply and the tool loop.
     - At the end of `streaming_pipeline.save_callback`, after the tool rows.
   - **The bound.** At most 50 rows (`INLINE_DRAIN_LIMIT`). The reply waits at most 2 seconds (`INLINE_DRAIN_TIMEOUT_SECONDS`), because the Sync fence can wait 10 seconds on PostgreSQL. A drain past the bound finishes on its own; drains of one owner are safe to overlap.
   - **Its own ChaCha operation.** The request's operation shares one connection between its threads, and a drain left behind may outlive the request.
   - **Nothing it raises reaches the reply** (decision 20).
   - **The arming's profile lookup.** The drain reuses the service the arming looked up, so a request still makes one lookup. When that lookup raised, the request is not drained inline, because a drain without a service would drop the rows.
   - **When it doesn't run.** A provider failure or a cancelled stream never reaches the drain; their saved rows wait for the next drain.
   - **One seam.** `drain_after_completion_save` calls `_drain_owner_outbox`, the single helper that can switch to 12D's `try_claim_owner_drain`/`release_owner_drain` when 12D lands. No claim is built here.
   - **A tenant guard on the arming.** It refuses a database bound to another tenant than the owner (§3).
3. **`e63050bd13` End to end.** The real chat route, outbox, drain and Sync service; only the provider and the profile lookup are faked. A second device pulls from its cursor and applies each page. Each case runs streamed and not, on SQLite and on PostgreSQL under forced RLS. The device ends with the whole turn, in order and once:
   - after the inline drain;
   - when the inline drain was lost (the next completion publishes both turns);
   - when Sync failed during it;
   - when its outbox delete was lost;
   - after a provider failure.
4. **`0982a4a4cc` A refused message delete no longer claims Sync failed** (§3).
5. **`cea6dcefab` The wave stays inside two lint ratchets.**
   - The drain and the payload builder read through the stores (`conversation_store`, `message_store`, `note_store`), not CharactersRAGDB's delegated methods.
   - Three tests no longer patch the `character_messages` endpoint module. 12C's profile fixture fakes the Sync factory the real lookup calls, and the end-to-end test reuses it. The Q8 test patches the chat facade in its home module.
6. **The docs commit.** The docs and the purge messages (§4).

## 3. Decisions taken in the integration

- **Q8: the error a message delete gives when its outbox write fails.**
  - **Before:** 12E's message delete answered 500 `sync_server_origin_failed`, because its Sync branch mapped every error to a Sync failure. Nothing in Sync had run.
  - **Decided:** the outbox is a ChaChaNotes table written in the delete's own transaction, so its failure is the owner database's error. The whole delete fails and is reported as such: 500 "Failed to delete message", or 409 for a conflict, as without Sync. Decision 20 is about Sync failures; it does not hide the owner database's own errors.
  - **How:** the branch re-raises `ConflictError` and `CharactersRAGDBError` before the Sync mapping, as the chat delete already did. The Notes purge already reported a failure of its own delete as a database error.
- **RLS: `owner_id == db.client_id` on every armed path.**
  - On PostgreSQL an outbox row passes RLS only when its `owner_id` is the session's `app.current_user_id`, which is `db.client_id`. If not, the insert fails and rolls the saved row back with it.
  - **Checked.** The only armed production path is `/chat/completions`. Its database comes from `get_chacha_db_for_user`, whose `tenant_client_id` forces `client_id == str(user.id)`, and the arming's owner is that user. 12E's delete routes use the same dependency. The Trash retention job opens each owner with `client_id=str(owner)`. The MCP Notes purge uses the context's user as both the owner and the `client_id`, and falls back to `db.client_id` for both.
  - **Guarded.** `arm_completion_save` takes the database's tenant and does not arm, or look up the profile, when it differs from the owner. A wiring fault then gives an unpublished save rather than a failed one. Unit-tested.

## 4. Docs and API descriptions

- **The sync doc.**
  - The Status line.
  - The Summary, and §3.4's last paragraph.
  - §4.2, rewritten as built: the table, its writers, the drain, when it runs and what it does not cover.
  - §5.1 marked fixed.
  - §5.2's "It never blocks", with decision 35's durable tombstone.
  - §6 Q1 and Q4 marked decided and shipped.
- **The OpenAPI descriptions (wording only; the OpenAPI artifacts were not regenerated):**
  - `NotePurgeResponse.sync_tombstone_published`: False also covers a tombstone Sync could not take now, which is queued with the purge and published later.
  - `NotesTrashEmptyResponse.sync_tombstone_published`: the same.
  - The `DELETE /notes/{id}/purge` and `POST /notes/trash/empty` route descriptions.
- **The purge messages.**
  - A purge whose tombstone was queued says "Its deletion is queued for Sync: synced devices will delete their copies once Sync can publish it."
  - Empty Trash counts such notes.
  - Internally, `NotePurgeResult` gained `tombstone_queued` and `NotesTrashPurgeResult` gained `queued_ids`. The response fields are unchanged.

## 5. Lane 12D (placeholder)

To be filled when 12D is cherry-picked:

- the worker (`services/sync_outbox_drain_service.py`, `sync_outbox_drain_task`) and its config (`core/config_sections/sync_outbox.py`, the `SYNC_V2_OUTBOX_DRAIN_*` variables);
- the push/pull drain wired through `core/Sync/v2/factory.py` and `core/Sync/v2/service.py`;
- the per-owner drain claim, and switching `_drain_owner_outbox` to it;
- whether `INLINE_DRAIN_LIMIT` should read `SYNC_V2_OUTBOX_DRAIN_BATCH`;
- the `Env_Vars.md` entries;
- test results.

## 6. Known limits

- **Until 12D lands, only the inline drain runs.** Rows a request leaves pending wait for the owner's next completion:
  - after a provider failure, a cancelled stream or a failed profile lookup;
  - past the 50-row bound;
  - for a blocked dataset.

  Delete and purge tombstones have no drain of their own until then.
- **Overlapping drains.** Two inline drains of the same owner, or one left past its time bound, can overlap until 12D's claim. That is safe (idempotent, under the fence) but does the work twice.
- **Only the #3182 path is wired.** About nine other chat writers, conversation updates and several note writers still skip Sync v2. They are Wave 12c (decision 33).
- **Updates are not published.** In-place updates (the legacy regenerate re-parent, `PATCH /chat/conversations/{id}`) need routing, not an applied capture. Wave 12c.
- **Server-settled turns** (`/chat/completions` with a selection) are still refused for Sync owners. Wave 12b (decision 37).
- **No backfill.** Rows written before the migration are not enrolled (sync doc §4.3).
- **The Q9 purge message.** A direct purge of a note that another dataset of the owner holds says its deletion is queued, though the drain drops that record. The route cannot tell that case from a blocked dataset or a Sync failure at purge time.
- **Lint ratchets that still fail.** `tldw_Server_API/tests/lint` has 16 failures on this branch:
  - layering and core→api imports;
  - function size and env reads (including the env-var docs ratchet);
  - delegated callers and endpoint patches;
  - keyword identity, service singletons, test-mode branches and test-seam env reads;
  - a fresh-interpreter import of `endpoints.chat`, whose subprocess cannot import `tldw_profile_core` in this environment.

  None of their entries is a file, function or count this wave grew. For the two counts that name wave files:
  - `character_messages.py` has 33 delegated calls at `44a07ccc53` and 32 here, against a ceiling of 31.
  - `notes.py`'s endpoint patches are the same as on the base.

  The base's ratchets were not run as a whole.
