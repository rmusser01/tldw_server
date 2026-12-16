# Wave 12 scope: the Sync v2 outbox, #3182 (2026-12-11)

This checks #3182 against dev `7afe0a73fc` (2026-12-11), the day Wave 10's backend (#4529) landed. The wave is backend only. Decision 20 approved the outbox migration and kept today's save behaviour until the outbox lands. #3182 has no comments since its 2026-10-19 status note.

Paths: `BE/` is `tldw_Server_API/app/`, `T/` is `tldw_Server_API/tests/`, "sync doc" is `Docs/Design/2026-10-04-d7-sync-v2-native-history.md` and "model doc" is `Docs/Design/2026-10-04-d7-conversation-model.md`.

**Not P15–P17.** The plan says "P7 and the outbox (P15–P17) have not started" (plan, lines 29–30). P15–P17 are a different outbox: the WebUI's Dexie queue for offline sends (model doc §3.4, lines 298–338; §6.1 Phase 3, lines 531–537). Under Q1 ("read-only offline", line 674) they are unscheduled. #3182 needs the server-side transactional outbox in the sync doc §4.2 (lines 169–183). Wave 12 builds that one. The plan's wording is corrected in the Wave 12 log.

## Status on dev

| Item | Status | Evidence |
|---|---|---|
| #3182 part 2: a plain chat stored as persona `sync-v2` | Fixed (#3203) | The materializer stores "no assistant" as none, and reads the retired placeholder as none too (`BE/core/Sync/v2/materializers/chat.py:655-661`). The v76/v80 migration repaired existing rows (sync doc §5.3). |
| #3182 part 1: `/chat/completions` with `save_to_db` and no selection publishes nothing | **Open** | The path never looks up Sync. The only Sync check in completion preparation refuses *versioned* turns (`BE/core/Chat/completion_preparation.py:471-476`). Both versioned kinds set `native_history_selection` (`completion_admission.py:291`). The unversioned save then writes rows with no envelope and no object state (call sites below). The retriage's `chat_service.py:3240-3305` citation is stale: that code moved to `history_context.py`, `persistence_service.py` and `streaming_pipeline.py`. |
| The outbox table and its drain | Not started | Nothing named `outbox` exists in `BE/core/Sync`, `BE/core/DB_Management/chacha` or `BE/core/Chat`. ChaChaNotes is at SQLite v92 and Postgres v98 (`BE/core/DB_Management/ChaChaNotes_DB.py:1305-1306`). |
| A durable record of a direct delete's id-only tombstone | Not started | While the dataset is blocked, or when Sync fails after the delete, nothing is published and nothing is recorded (`BE/core/Sync/v2/server_origin.py:609-616, :632-647`; sync doc §5.2 line 284: "A durable record of such rows is §4.2"). |
| Sync v2 pin domain (decision 29) | Not started | `pinned_at` is outside the Sync object, and the pin writes publish nothing (`BE/core/DB_Management/chacha/note_store.py:2736-2740`). `conversations.pinned_at` has no endpoint until Wave 11. |

### The unversioned completion save, write by write

All of these run only when `should_persist` is true (`BE/core/Chat/history_context.py:695-696`, `:731-738`). Every message row goes through `_save_message_turn_to_db` (`BE/api/v1/endpoints/chat.py:2452`) and then `db.add_message` (`chat.py:2442`).

| Write | Where |
|---|---|
| Conversation create | `history_context.py:747-760` → `get_or_create_conversation` → `db.add_conversation` (`BE/core/Chat/chat_helpers.py:515`) |
| System row | `completion_preparation.py:789-796` → `_persist_system_message_if_needed` (`:239`) |
| User rows | `history_context.py:1197-1200` |
| Retry instruction block | `history_context.py:1157-1184` (`add_retry_system_instruction_block`) |
| Assistant reply, streaming | `BE/core/Chat/streaming_pipeline.py:383`, in the stream finalizer |
| Assistant reply and tool rows, non-streaming | `BE/core/Chat/persistence_service.py:387, :424, :432` |
| Tool-loop replies and tool rows | `BE/core/Chat/tool_execution_service.py:161, :301-330` |
| Legacy regenerate re-parent (an in-place update) | `history_context.py:1144-1152` (`update_message`) |

`chat.py:2469-2470` and `:2640-2656` already record rows in the same transaction for a Buddy publication, through a ContextVar. That is the precedent for writing an outbox row in the message's own transaction.

### Other writers of synced objects that bypass Sync v2

The scope is global-scope chats, plus notes. Workspace chats are never routed, by design (`character_messages.py:189-195`). The character routes `complete-v2` and `persist` are refused under Sync and stay that way (sync doc §4.5).

| Writer | Writes | Evidence | Wave 12? |
|---|---|---|---|
| `PATCH /chat/conversations/{id}` | `state`, `topic_label`, `cluster_id`, `source` and `external_ref`. All five are fields of the `chat.conversation` payload (`character_chat_sessions.py:985-1001`), and the route bumps the row version outside the log. | `chat.py:4229-4307` | No: it is an update, which an applied capture cannot publish. It needs routing like `PUT /chats/{id}` [33] |
| Auto-tagging and clustering | The same fields | `BE/core/Chat/conversation_enrichment.py:151, :208` | No [33] |
| Speech chat turn | Messages | `BE/core/Streaming/speech_chat_service.py:822, :830, :844` | [33] |
| Voice streaming chat | Messages | `BE/api/v1/endpoints/audio/audio_streaming.py:2322, :2330, :2344` | [33] |
| Chat workflows | A global chat and its messages | `BE/api/v1/endpoints/chat_workflows.py:805, :815, :831` | [33] |
| Chat macros | Messages | `BE/core/Chat_Macros/jobs.py:220` | [33] |
| Research hand-off | Messages | `BE/core/Research/chat_handoff.py:95` | [33] |
| Legacy history save wrapper | Chat, messages, deletes | `BE/core/Chat/chat_history.py:153, :222, :299, :324` | [33] |
| Chatbooks and OpenWebUI import | Chats, messages, notes | `BE/core/Chatbooks/chatbook_service.py:4629-4891, :7039, :7273, :7480` | No: this is enrollment (sync doc §4.3) |
| MCP notes create and update | Notes | `BE/core/MCP_unified/modules/implementations/notes_module.py:1961, :2006` (only its purge goes through Sync) | No: separate audit [33] |
| Workflows knowledge adapter, Notes Studio, agent lessons | Notes | `BE/core/Workflows/adapters/knowledge/crud.py:189, :228, :242`; `BE/core/Notes/studio_service.py:258, :376`; `BE/core/Agent_Orchestration/agent_lessons_service.py:182, :195` | No: separate audit [33] |

None of these files refers to Sync v2. For the notes rows, I didn't trace whether any caller wraps the write in a capture.

## What the outbox must guarantee

These come from the sync doc §4.2, with §3.3, §3.4, §5.2 and §5.4.

1. **Same transaction.** The outbox row commits in the ChaChaNotes transaction that writes the row, whenever the owner has an active profile for that scope (§4.2, lines 173–177).
   - The Sync store is a different database (`BE/core/Sync/v2/factory.py`: `SYNC_V2_DATABASE_URL`, `SYNC_V2_SQLITE_PATH` or the per-user `SYNC_DB_FILENAME`). So the outbox can only live in ChaChaNotes.
   - If the row rolls back, so does its outbox row.
2. **Publication is an applied capture** (§3.1, §3.2).
   - Each object becomes one first-revision envelope from `server-origin`, `accepted`, already `applied`, with object state.
   - The payload is read back from the stored row at drain time.
   - No materializer runs, and no `sync_v2` metadata is stamped on the row. The envelopes are the ones routed writes emit, so devices need no new handling.
3. **Drain and retries.**
   - **Where it runs:** inline right after the request's last save, at the start of a device's push and pull for that owner (bounded, best effort), and by a periodic sweep (§4.2, line 180).
   - **Retryable failures** leave the row pending and increase its attempt count: a blocked dataset, a busy fence, a Sync outage.
   - **Non-retryable failures** mark the row `failed` and the drain moves past it: the adapter rejects it, the domain isn't enrolled, or the dataset policy is client-private. A failure is logged once.
   - **Removing a row:** the outbox row is deleted after the Sync commit. That is a third commit, so a lost delete is cleaned up by the next drain, which finds the object already has history.
4. **Ordering.**
   - Rows drain per owner, in outbox sequence order. A conversation is created before its messages, so its row comes first (§3.3).
   - The drain stops an owner's pass at the first retryable failure, so a child never goes ahead of its parent.
5. **Idempotency.**
   - The object id is the identity. The envelope id derives from it (`applied_server_origin_envelope_id`, `server_origin.py:833`).
   - An object that already has a head or object state is skipped (as at `server_origin.py:403-406`). Draining twice, or from two processes at once, publishes nothing twice.
   - The drain reads the ChaChaNotes row inside the projection fence. A routed delete or rename of the same id is therefore serialized against it.
6. **Blocked dataset (Q8, never block).**
   - The save never fails because of Sync (decision 20). The rows stay pending.
   - Each pass first settles stranded tombstones (`settle_stranded_tombstones`, as `_require_claims_publishable` does at `server_origin.py:452-454`). It publishes nothing new while another conflict is unresolved.
   - A row pending past a threshold is warned about once, as the Trash job does (`BE/services/notes_trash_purge_service.py:181-195`).
7. **Held by another dataset (Q9).** If another dataset of the owner holds an object's conversation (`held_by_another_dataset`, `BE/core/Sync/v2/materializers/satisfied_tombstone.py:122`), nothing is published into the default dataset. The rows are dropped with an INFO log, as for a direct delete (§5.2 route 3, lines 285 and 292).
8. **The #3198 tombstone rule.** A row deleted before its drain, with no Sync history, is published as an id-only tombstone (§5.2, lines 278–284), never as its content.
   - It is recorded as already applied, with tombstoned object state.
   - A device that never had the row applies it as a no-op (§5.4).
   - If a routed delete already published the tombstone, the drain finds the head and only drops the outbox row.
9. **What devices see.**
   - On their next pull after the drain, devices see the conversation upsert and the message appends, in drain order. The payload timestamps are the rows' own.
   - With an inline drain that is the same request. Otherwise it is the next push or pull, or the next sweep.
   - Nothing is duplicated, because publication is keyed by id. The client gets no new contract.
   - Rows saved before the upgrade stay unpublished. Enrolling them is sync doc §4.3.

## What already exists on dev to reuse

- **Applied capture:**
  - `capture_applied_server_origin_write`: `BE/core/Sync/v2/server_origin.py:313-429`.
  - `_record_applied_object`: `:740-817`.
  - `_require_claims_publishable`, the blocked and replay rules: `:432-467`.
  - `projection_fence`: `BE/core/Sync/v2/store.py:167`.
- **Direct delete with an id-only tombstone, Q8 and Q9:**
  - `delete_unenrolled_server_origin_objects`, with `published_out` and `refuse_while_blocked`: `server_origin.py:470-659`.
  - `held_by_another_dataset` and `other_datasets_of_owner`: `materializers/satisfied_tombstone.py:113-122`.
- **Profile lookup:**
  - `get_active_server_origin_sync_service_for_user`: `server_origin.py:927-942`, cached storage check at `factory.py:411-420`.
  - The API-layer scope gate `_active_message_sync_service`: `BE/api/v1/endpoints/character_messages.py:189-195`, reached from core through `chat.py:2714`.
- **Payload builders**, in the API layer today:
  - `_conversation_sync_payload`: `BE/api/v1/endpoints/character_chat_sessions.py:985-1001`. It is imported by `T/Workspaces/test_assistant_startup_projection.py`, so it keeps an alias.
  - `_applied_message_object`: `character_messages.py:198-224`.
- **Same-transaction side record:** the Buddy publication ContextVar (`chat.py:2469-2470, :2640-2656`). `add_message` and `add_conversation` already take `conn=` (`chacha/message_store.py:1483`, `chacha/conversation_store.py:638`).
- **Worker precedent:**
  - `BE/services/notes_trash_purge_service.py`: owner paging `_authnz_owner_page` at `:384`; `_open_owner_database` and its SQLite skip at `:396-430`; the per-owner thread release at `:371`; the stop event.
  - Registration: `BE/services/startup_cleanup_workers.py:79-86`, enabled by `job_enabled(default=not context.test_mode)` at `:103-107`.
  - Config: `BE/core/config_sections/notes.py`.
- **Migration precedent:**
  - v92/v98: `chacha/migrations/sqlite_steps.py:2536-2547`, `postgres_steps.py:2500-2516`. Fresh databases reach the current version through the same linear steps, so there is no fresh-schema DDL (commit `e58016689c`).
  - Postgres owner RLS: `postgres_steps.py:2346-2355`.
  - Pins: `T/DB_Management/test_chacha_structure_pins.py:241-242, :249-365, :388-391`.
- **Test harnesses:**
  - `T/Sync/test_sync_v2_native_history_capture.py:87-272`: a real service, a separate materializer handle, `_pull` and `_apply_to_replica`.
  - `T/Sync/test_sync_v2_unenrolled_delete_postgres_contract.py:90`: the `stack` fixture, with the chat database on Postgres or the Sync store on Postgres.
  - `T/Services/test_notes_trash_purge_service.py`: the worker-pass fakes.

## The pin domain (decision 29)

It isn't naturally part of this wave, and it's L on its own.

- **No existing domain can carry it.** Putting `pinned_at` into the `notes.note` or `chat.conversation` upsert would raise the object revision. Under Sync that revision becomes the row version, which breaks decision 29's rule that a pin changes neither the version nor `last_modified`. So it needs new domains (say `notes.pin` and `chat.pin`).
- **What new domains take:**
  - the `SyncDomain` literal (`BE/core/Sync_Contracts/models.py:21-49`);
  - an adapter and a materializer each;
  - enrollment of the new domains into existing datasets (precedent: `_enroll_personal_context_domains_in_transaction`, `BE/core/DB_Management/Sync_DB.py:4524`);
  - device capability negotiation;
  - a Chatbook client change. No Sync v2 client lives in this repo.
- **Conversation pins don't exist yet.** They have no endpoint until Wave 11 (Wave 10 follow-ups).
- **The outbox doesn't help.** It neither needs pins nor makes them easier. See [36].

## Migration: ChaChaNotes SQLite v92→v93, Postgres v98→v99

Lane 12A adds one new table:

```
sync_outbox(
  seq            INTEGER PRIMARY KEY AUTOINCREMENT  -- BIGINT GENERATED ALWAYS AS IDENTITY on Postgres
  owner_id       TEXT NOT NULL
  object_domain  TEXT NOT NULL      -- CHECK IN ('chat.conversation','chat.message','notes.note')
  object_id      TEXT NOT NULL
  conversation_id TEXT              -- the parent, for message rows
  kind           TEXT NOT NULL      -- 'create' | 'tombstone'
  tombstone_payload_json TEXT       -- id-only payload, no content; tombstone rows only
  state          TEXT NOT NULL DEFAULT 'pending'   -- 'pending' | 'failed'
  attempts       INTEGER NOT NULL DEFAULT 0
  last_attempt_at, last_error_code, created_at
  UNIQUE (owner_id, object_domain, object_id)
)
INDEX (owner_id, state, seq)
```

- **Name.** The sync doc calls it `chat_sync_outbox`. A generic name is used because [35] may put `notes.note` tombstones in it.
- **No foreign keys.** An outbox row must outlive a hard delete of its object.
- **Postgres.** `ENABLE` and `FORCE ROW LEVEL SECURITY`, with an owner policy `owner_id = current_setting('app.current_user_id', true)`, as for `document_chat_links`. The version bump and its verification follow the v98 step.
- **Rows written before the migration.** There is no backfill; the table starts empty. Older unpublished rows are enrollment (sync doc §4.3, whose recommendation C is a user-started backfill built on this table). A migration cannot reach the Sync store anyway (sync doc §5.3, line 357).
- **Pins and version tests:**
  - `test_chacha_structure_pins.py`: versions 93/99, and new `FROZEN_SQLITE` and `FROZEN_POSTGRES` entries.
  - Any other branch with a ChaChaNotes migration renumbers.

## Worker and config

- **Service:**
  - `BE/services/sync_outbox_drain_service.py` provides `run_sync_outbox_drain_pass` (injected owner page, open-database and Sync-resolver functions, as in the Trash job) and `run_sync_outbox_drain_loop(stop_event)`.
  - It is registered as a `WorkerSpec` named `sync_outbox_drain_task`, next to `notes_trash_purge_task` in `startup_cleanup_workers.py`, with the same shutdown phase.
- **A cheap pre-filter.** An owner with no Sync storage (`sync_v2_storage_exists_for_user`) or no active profile is passed over before ChaChaNotes is opened. Without it, the sweep would open every Postgres owner, the cost Wave 10 listed as a known limit.
- **Shared code.** The owner paging and owner-open helpers move from `notes_trash_purge_service.py:384-430` to a shared module, so the two workers don't diverge.
- **Config,** in `BE/core/config_sections/sync_outbox.py` (env only, like `notes.py`):
  - `SYNC_V2_OUTBOX_DRAIN_ENABLED`: unset means on, except under pytest.
  - `SYNC_V2_OUTBOX_DRAIN_INTERVAL_SEC`: default 300, minimum 30.
  - `SYNC_V2_OUTBOX_DRAIN_BATCH`: default 200, from 1 to 1000. Rows per owner per pass, and the bound for an inline drain or a push/pull drain.
  - `SYNC_V2_OUTBOX_STALE_WARN_SEC`: default 86400.
- **The push/pull hook.** The Sync factory injects a drainer bound to the owner's ChaChaNotes handle. `SyncV2Service.push` and `pull` (`BE/core/Sync/v2/service.py:4632, :5171`) call it first, for the default personal dataset only. A drain failure is logged and never fails the push or the pull.
- **Tests keep the worker off** through `job_enabled(default=not context.test_mode)`. Tests call the pass function directly with fakes. The push/pull hook is off when the factory gets no drainer: unit-built services pass none, and tests that want it inject it.

## Plan

### Lanes

The order is 12A first, because it is the contract the rest builds on. Then 12B, 12C and 12D run in parallel worktrees off the wave branch. 12E starts after 12B merges, because both edit the delete hunks of `character_messages.py` and `character_chat_sessions.py`. Each lane writes its red tests first and has SQLite and Postgres tests.

**Agreed interfaces,** so the parallel lanes compile against each other:
- 12A's store (`BE/core/DB_Management/chacha/sync_outbox_store.py`, as built):
  - `db.sync_outbox.enqueue(conn, *, owner_id, domain, object_id, conversation_id=None, tombstone_payload=None) -> bool`. It returns whether a row was written.
    - It is idempotent. A tombstone upgrades a create in place: the row keeps its `seq`, so it stays behind its parent, and it is pending again with no attempts. That includes a `failed` create. A tombstone never goes back to a create, and the first tombstone payload stays.
    - A `chat.message` row must name its `conversation_id`, tombstones too. An unknown domain, an empty id or a non-mapping payload raises `InputError` before any SQL, so the caller's transaction is still usable.
  - `list_pending(owner_id, limit) -> list[SyncOutboxRow]` in sequence order, skipping `failed`. `SyncOutboxRow` is a `TypedDict` (dict access) with `seq`, `owner_id`, `domain`, `object_id`, `conversation_id`, `kind` (`create` or `tombstone`), `tombstone_payload` (a decoded dict, or `None`), `state`, `attempts`, `last_attempt_at`, `last_error_code` and `created_at`. The timestamps are ISO 8601 UTC text on both backends.
  - `has_pending(owner_id) -> bool`, `delete(seqs, *, kind=None) -> int` (rows deleted) and `record_attempt(seq, *, error_code, failed, kind=None) -> bool` (row found). A retryable attempt leaves the row pending and doesn't reopen a `failed` one.
  - **Added to the agreed interface: the optional `kind`.** A tombstone can upgrade a create between the drain's Sync commit and its outbox delete (the third commit). Then `delete(seqs)` would drop the tombstone. 12B should pass the kind it listed, e.g. `delete(create_seqs, kind="create")`, and the same for `record_attempt`. The kept row is then a tombstone whose object already has a live head, not a tombstone head. 12B has to tell the two apart, and not drop such a row as "already published".
- 12B's drain (`BE/core/Sync/v2/outbox.py`, as built): `drain_sync_outbox(db, *, user_id, sync_service, limit, source="sync_outbox") -> SyncOutboxDrainResult(published, dropped, failed, pending)`, unchanged.
  - **What the caller passes.** `sync_service=None` means the lookup found no active profile, and the listed rows are dropped. A caller whose lookup *raised* must not call the drain, or the rows are lost. A service whose owner has no active default dataset (archived, or never bootstrapped) drops them too.
  - **What it raises.** Only `CharactersRAGDBError`, when the outbox can't be listed. A Sync failure leaves the rows pending. A failure to delete or mark rows after the Sync commit is logged, and the next drain settles those rows. Callers still wrap it, since push and pull must never fail because of it.
  - **The result** counts the rows this pass listed. `pending` is the row Sync couldn't take now plus every listed row after it. Rows beyond `limit` aren't counted, so use `has_pending` to ask whether more are waiting.
  - **`last_error_code`.**
    - Pending rows: `sync_projection_predecessor_unresolved` (blocked dataset), `sync_projection_busy`, `sync_adapter_deferred`, or the exception class name (an outage, or a row that couldn't be read). Only the row the pass stopped at counts an attempt.
    - Failed rows: `sync_server_frontend_client_private_disabled`, `sync_domain_not_enrolled`, `unsupported_adapter_version`, the adapter's own code, `sync_object_history_not_applied`, or `sync_outbox_create_unsupported`.
  - **What is never published:**
    - a workspace chat or its messages (dropped);
    - an object another dataset of the owner holds, or a message whose chat it holds (dropped, Q9);
    - a tombstone row whose owner row is still live (dropped as stale).
  - **A `notes.note` create** is marked failed (`sync_outbox_create_unsupported`). No Wave 12 writer enqueues one; Wave 12c adds its payload builder.
  - **Tombstone rows (12E).**
    - They publish their own stored payload, with the row's `conversation_id` as the envelope parent.
    - Build them with `chat_payloads.message_tombstone_payload` and `conversation_tombstone_payload`, the payloads the delete routes send today. A note tombstone keeps the purge's `{"deleted_at", "reason"}`.
    - Enqueue the tombstone in the delete's own transaction. The drain publishes it as the object's first revision when Sync never saw the object. If the log already holds it live, it publishes it on top of that applied state. If the log already holds the tombstone, it drops the row.
  - **The payload builders** live in `BE/core/Sync/v2/chat_payloads.py`. The API modules keep `_conversation_sync_payload` and `_applied_message_object` as aliases.
  - **`server_origin.py` additions:**
    - `publish_unpublished_server_origin_objects` and `find_default_personal_dataset`;
    - `applied_capture_refusal`;
    - `SyncServerOriginRefusedError`, a `SyncStoreError` that `_record_applied_object` now raises for an adapter refusal. Its message is unchanged.

**12A, schema and store (M).**
- Files:
  - `BE/core/DB_Management/chacha/sync_outbox_store.py` (new);
  - `chacha/migrations/sqlite_steps.py` and `postgres_steps.py`;
  - `ChaChaNotes_DB.py` (the versions and the facade attribute);
  - `T/DB_Management/test_chacha_structure_pins.py`.
- Red tests:
  - `T/DB_Management/test_chacha_migration_v93_sync_outbox.py`, on SQLite and Postgres:
    - an upgrade from v92/v98 creates the empty table and bumps the version in one transaction, and an interrupted run rolls both back;
    - reopening is idempotent;
    - Postgres: RLS is forced, one owner can't see another's rows under a role that doesn't bypass RLS.
  - `T/ChaChaNotesDB/test_chacha_sync_outbox_store.py`:
    - an enqueue inside a message transaction that rolls back leaves nothing;
    - a duplicate enqueue does nothing;
    - rows list in sequence order and `failed` rows are skipped;
    - a tombstone upgrades a create;
    - delete and `record_attempt` work;
    - owners are isolated.

**12B, drain core (L).**
- Files:
  - `BE/core/Sync/v2/outbox.py` (new): the drain.
  - `server_origin.py`: a new `publish_unpublished_server_origin_objects`, which runs in the fence, settles stranded tombstones, records already-applied objects and tombstones, and reuses `_record_applied_object`.
  - `BE/core/Sync/v2/chat_payloads.py` (new): the two payload builders move here from the API layer.
  - The import lines in `character_chat_sessions.py:985` and `character_messages.py:198`, keeping aliases.
- Red tests: `T/Sync/test_sync_v2_outbox_drain.py`, using the native-history-capture fixtures.
  - **Publication:**
    - an enqueued chat and its system, user and assistant rows publish as applied `server-origin` envelopes, the chat first and the rest in sequence order, and the outbox empties;
    - the payloads equal the routed builders' output;
    - a second device pulls and applies them;
    - `repair` leaves the owner's rows untouched (no `sync_v2` metadata).
  - **Idempotency:**
    - a second drain publishes nothing;
    - a row whose object already has history is dropped without publishing;
    - a lost outbox delete is cleaned up on the next drain, with nothing published twice;
    - two concurrent drains publish once.
  - **Blocked and failing:**
    - a blocked dataset publishes nothing and keeps the rows pending, with attempts counted; once the conflict is resolved, the next drain publishes them in order;
    - a stranded server tombstone is settled first;
    - a busy fence leaves the rows pending;
    - a client-private policy or a domain that isn't enrolled marks the row failed, and later rows go on;
    - an owner whose profile is no longer active has their rows dropped.
  - **Deletes (#3198):**
    - a row deleted before its drain is published as an id-only tombstone, and a replica that never had it applies a no-op;
    - a row a routed delete already tombstoned is dropped.
  - **Q9:** a chat another dataset holds publishes nothing.
- Red tests on Postgres: `T/Sync/test_sync_v2_outbox_drain_postgres_contract.py`, with the `stack` parameter. Order, the blocked case and owner isolation under forced RLS.

**12C, wiring the completion save (M).**
- Files:
  - `BE/core/Chat/sync_outbox_arming.py` (new): a ContextVar, set once per request, after `should_persist`, for a global-scope save with an active profile. It is not set for media analysis.
  - `completion_preparation.py`: the arming, around `:497-507`.
  - `chat.py:2452-2700`: when armed, always take the transaction branch and enqueue inside it.
  - `chat_helpers.py:449-530`: the conversation create plus its enqueue, in one transaction.
  - `history_context.py:1157-1184`: the retry block.
- Red tests: `T/Sync/test_sync_v2_unversioned_completion_save.py`, through `TestClient` with a mocked provider, non-streaming and streaming.
  - **#3182 inverted:** with an active profile, a `save_to_db` completion with no selection leaves one outbox row per stored row, in the same transaction.
  - **Each write is enqueued:**
    - the finalizer's assistant row;
    - the tool rows;
    - a user row saved before a provider failure;
    - the retry block.
  - **Nothing is enqueued:**
    - for a row whose transaction rolls back;
    - for a workspace chat;
    - with no profile;
    - for media analysis.
  - **Lookup failure:** the rows are enqueued anyway (see the defaults).
  - **Sync failure:** never fails the completion (200, rows saved).
  - **Chat already published:** its messages are enqueued and the chat isn't.
- Postgres: the same file parameterized with the chat database on Postgres.

**12D, worker, config and the push/pull hook (M).**
- Files:
  - `BE/services/sync_outbox_drain_service.py` (new);
  - `BE/core/config_sections/sync_outbox.py` (new);
  - a shared owner-iteration module extracted from `notes_trash_purge_service.py:384-430`;
  - `startup_cleanup_workers.py`;
  - `BE/core/Sync/v2/factory.py`, and `service.py` (the start of `push` and `pull`).
- Red tests:
  - `T/Services/test_sync_outbox_drain_service.py`:
    - a pass drains each owner with pending rows;
    - owners without Sync storage or a profile are passed over without opening ChaChaNotes;
    - one owner's failure doesn't stop the others;
    - `stop_event` is honoured;
    - the worker is off in test mode and on otherwise;
    - env parsing and clamping work.
  - `T/Services/test_notes_trash_purge_service.py` still passes after the helper extraction.
  - `T/Sync/test_sync_v2_outbox_push_pull_hook.py`:
    - a pull first drains pending rows, and the device receives them in the same pull;
    - a drain failure never fails a pull or a push;
    - a service built without a drainer behaves as before.
  - Postgres: the pass opens each owner's session under RLS.

**12E, deferred id-only tombstones (S),** only if [35] is yes.
- Files:
  - `character_messages.py:1440-1500` (message delete);
  - `character_chat_sessions.py:8780-8860` (chat delete);
  - `BE/core/Notes/trash_purge.py` (purge).

  Each enqueues the id-only tombstone inside its own delete transaction. The drain publishes it, or drops it when the route already published.
- Red tests: additions to `T/Sync/test_sync_v2_unenrolled_delete.py`, `test_sync_v2_unenrolled_delete_postgres_contract.py` and `T/Sync/test_sync_v2_notes_trash_purge.py`:
  - a direct delete while the dataset is blocked is published by id after the conflict is resolved;
  - a Sync failure after a direct delete is published by the next drain;
  - a row another dataset holds stays unpublished;
  - a user's note purge while blocked is published later.
- Existing tests that pin "publishes nothing while blocked" (for example `test_postgres_a_blocked_dataset_still_takes_a_direct_delete_and_publishes_nothing`) become "nothing now, published after the conflict is resolved".

**Integration (S).**
- The inline drain call, after the request's last save: the non-stream reply and the stream finalizer.
- An end-to-end test: a completion's turn reaches a second device with no gaps and no duplicates, including after a lost capture.
- Docs:
  - the sync doc §4.2 and §5.1 status, and §6 Q1;
  - the plan's Wave 12 log, which also fixes the P15–P17 wording;
  - closing #3182's part 1.

**OpenAPI:** no change is expected. No route, schema or route docstring changes. Regenerate the fingerprint anyway to confirm. Wave 10 found that dev's checked-in sha doesn't reproduce locally. [33] B/C or [37] would change route descriptions.

**Wave size:** L, as the plan has it. That is about 2.5 lanes of M plus one of L, with 12E S.

## Owner decisions

**Answered 2026-12-11.** The owner chose to finish all of the Sync work in
this workstream, in stages, so 33 is answered C, staged: Wave 12 wires the
#3182 path below, and Wave 12c wires the other writers and routes the
conversation updates. 34 and 35 are answered A. 36 is answered A, as Wave
17. 37 is answered A, as Wave 12b. No follow-up issue is needed for the
other writers. The plan's decisions section records them.

The questions as they were asked:


33. **Which bypassing writers does Wave 12 wire?**
    - A: only the #3182 path, the unversioned `/chat/completions` save. File one follow-up issue that lists the other writers in the table above.
    - B: A, plus the other live chat-turn writers: speech chat, voice streaming, chat workflows, chat macros and the research hand-off. Each is an enqueue in its own transaction, but needs its own tests (+M).
    - C: B, plus routing the conversation-metadata updates (`PATCH /chat/conversations/{id}`, auto-tagging) through `capture_server_origin_mutation`. Those are updates, which the outbox can't publish (+M).
    - **Recommended: A.** The wave is already L. The others are separate features with their own owners. Once the outbox exists, each is an S follow-up, and the PATCH route needs routing, not the outbox.
34. **Rows that M1's text-only `chat.message` can't fully carry** (images, tool rows, assistant tool-call placeholders, and system rows carrying the composed system prompt).
    - A: publish each row as stored. Image placeholders and tool text go as text; image bytes stay on the server.
    - B: skip those rows. Devices see gaps and parents they can't resolve.
    - C: refuse such saves under Sync before the provider call.
    - **Recommended: A.** Devices see the whole turn in order, nothing that works today is refused (decision 20), and the server keeps the full row. B breaks parent chains, and C turns working sends into errors.
35. **Should direct-delete id-only tombstones that weren't published (dataset blocked, Sync failed) go through the outbox?**
    - A: yes, for message delete, chat delete and the note purge.
    - B: chats and messages only.
    - C: not now.
    - **Recommended: A** (+S). The sync doc §5.2 names §4.2 as the durable fix, and the drain already handles "deleted before drain". The visible change: a device that kept a copy outside Sync now deletes it once the dataset is unblocked, where today it keeps it.
36. **The Sync v2 pin domain (decision 29).**
    - A: its own wave after Wave 11, when conversation pins exist, with a domain contract and the Chatbook client.
    - B: in Wave 12, as lane 12F (L).
    - C: drop pin sync, so pins stay REST only.
    - **Recommended: A.** It needs new domains, dataset enrollment and a client change, and it shares no code with the outbox (see "The pin domain").
37. **Server-settled turns for Sync owners** (sync doc §4.1; decision 23 says "revisit with #3182").
    - A: a short Wave 12b right after Wave 12. It lifts the 409 on selection and existing-input turns, publishes them through applied capture plus the outbox, refuses images before admission, and turns `native_completion_v1.supported` on for Sync owners (`chat.py:5256-5260`).
    - B: fold it into Wave 12.
    - C: Sync owners stay on client-managed turns.
    - **Recommended: A.** The WebUI already reads the flag, so no frontend change is needed. But it moves every Sync owner's send onto the new path, which is safer once the outbox has run on dev by itself.

### Defaults taken without asking

Each follows an existing rule or the shipped behaviour.

- **The save never fails because of Sync** (decision 20, Q8). Sync errors and a blocked dataset leave outbox rows pending. Nothing is refused, and no interim capability signal is added (sync doc §6 Q2 is moot).
- **The outbox lives in ChaChaNotes** (§4.2). It is the only database the owner transaction can write.
- **Publication is an applied capture of the stored row** (§3.1, §3.2): no materializer, no `sync_v2` metadata, the same envelopes as routed writes, and no client contract change.
- **Order and stops.** Rows drain in sequence order per owner, stopping at the first retryable failure. The object id is the identity (§3.3).
- **A row deleted before its drain** is published as an id-only tombstone, never as its content (#3198, Q8).
- **Nothing is published for:**
  - a chat another dataset holds (Q9, §5.2 route 3);
  - workspace chats (never routed);
  - an owner whose profile is no longer active.
- **Rows that can't be published** (client-private policy, a domain that isn't enrolled) are kept as `failed` for diagnosis, not retried.
- **A failed profile lookup at save time** still enqueues the rows. The drain decides, so a lookup error never silently loses a publication.
- **No backfill of rows from before the migration.** That is sync doc §4.3 enrollment.
- **The legacy regenerate re-parent** (`history_context.py:1144-1152`) stays server-local. M1 has no message update, and §4.5 keeps edits refused. Recorded as a known limit.
- **The worker** is on by default and off under pytest, as the Trash job is.
- **Where the drain runs:** inline, then the device's push or pull (best effort), then the sweep. This is the sync doc's "next Sync-routed request" plus "periodic sweep", where the request is the one that touches Sync for the owner.

## Risks

- **Fence contention.**
  - An inline drain in the stream finalizer, and a drain at the start of push and pull, take the dataset fence. A busy fence leaves rows pending and never blocks the response.
  - Pull latency rises by one bounded drain when rows are pending.
  - Measure on Postgres with the Sync store on Postgres.
- **Three commits.** The ChaChaNotes row and outbox row, then the Sync record, then the outbox delete. Every gap is covered by idempotency, but 12B must test each gap explicitly.
- **Cost of the profile lookup.** Every global-scope saving completion pays one lookup. On a Postgres Sync store that is a datasets query. The storage check is cached (`factory.py:411-420`).
- **A change devices can see.** Chatbook devices start receiving completion-saved turns, including system rows (the composed system prompt) and tool rows. Nothing in this repo can confirm how the Chatbook client renders a `tool` sender or a run of system rows (the sync doc §6 "Older devices" note says the same).
- **Character-bound chats** saved through this path publish a `character_id` that devices may not hold, because characters aren't a Sync domain. This already happens with `POST /chats/` under Sync.
- **Migration numbering.** v93/v99 belong to whichever migration lands first. The parked #3071, #3159 and #3226 also touch `chat.py`, `message_store.py` and Sync core, and rebase if they return.
- **Scope creep.** The inventory shows the defect is broader than #3182: nine more chat writers and several note writers. [33] A keeps the wave at L, but the follow-up issue has to be filed in the same PR so the gap stays visible.
