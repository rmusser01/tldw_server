# Wave 12 log: the server Sync v2 outbox, #3182 (2026-12-11)

Wave 12 of the /notes and /chat burn-down (#3101). Scope and agreed interfaces: `wave12-outbox-scope.md`. Owner decisions 20 and 33–37 are in the plan.

- Branch: `ux/burndown-wave12`, from `44a07ccc53`.
- All five lanes are on the branch with the integration commits below. Lane 12D was built separately and cherry-picked after the first integration pass (§5); the second pass fitted it in (§2, items 7–10).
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
| 12D, the sweep, its settings and the push/pull drain | `79da95f740`, `ca84c7a49c`, `a302ecb573`, `705fda9a38` | §5. |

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
   - **The bound.** First 50 rows and a 2-second wait, as constants, because the Sync fence can wait 10 seconds on PostgreSQL. A drain past the bound finishes on its own. Item 7 replaced both with 12D's settings.
   - **Its own ChaCha operation.** The request's operation shares one connection between its threads, and a drain left behind may outlive the request.
   - **Nothing it raises reaches the reply** (decision 20).
   - **The arming's profile lookup.** The drain reuses the service the arming looked up, so a request still makes one lookup. When that lookup raised, the request is not drained inline, because a drain without a service would drop the rows.
   - **When it doesn't run.** A provider failure or a cancelled stream never reaches the drain; their saved rows wait for the next drain.
   - **One seam.** `drain_after_completion_save` calls `_drain_owner_outbox`, the single helper item 7 switched to 12D's claimed drainer.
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
6. **`5934429609` The docs and the purge messages** (§4).

After 12D was cherry-picked (head `705fda9a38`):

7. **`4e66b5883a` The inline drain runs through 12D's drainer.** `_drain_owner_outbox` runs `SyncOutboxRequestDrainer`, the drainer a device's push or pull runs, configured from `core/config_sections/sync_outbox.py`.
   - **Rows.** At most `SYNC_V2_OUTBOX_DRAIN_BATCH` (default 200), the batch setting itself: the env docs already named "a drain after a save" as one it bounds.
   - **The wait.** The reply waits at most `SYNC_V2_OUTBOX_DRAIN_REQUEST_WAIT_SEC` (default 2 seconds), the same concept as for a push or pull, plus one indexed pending-row read.
   - **The claim.** The drainer claims the owner in this process. An owner another drain holds is neither drained nor waited for. The claim is released when the drain ends, also when it outlives the wait and finishes in the background on the drainer's pool.
   - **Operations.** The pending-row read runs in an independent ChaCha operation, so a PostgreSQL read never stays open on the request's shared connection. The drain runs in another independent operation, on the drainer's pool.
   - **Docs.** The env docs (both copies) and the config docstrings now name the completion reply next to the push and pull. They also say the outbox holds the delete and purge tombstones, and that one drain at a time handles an owner per process.
8. **`a092c8751c` Why the drain still commits after it returns.** 12D's `drain_owner_outbox` ends with an empty transaction on PostgreSQL. Since `6ff0d2c475` the store commits its own settle writes, so that commit no longer carries them.
   - **Kept.** A drain whose last step is a read (nothing pending, or a failed read) still leaves the driver's implicit transaction open. On a thread's own connection that sits idle in transaction, keeping its snapshot and table locks. Inside a caller's explicit transaction the empty transaction joins and commits nothing.
   - **Only the docstring changed.** 12D's sweep and hook tests pass on both backends with both fixes in place (§7).
9. **`fb715add5f` The Q9 purge message.** `delete_unenrolled_server_origin_objects` already decided that another dataset holds a deleted note and skipped its tombstone. It now reports those objects through `held_elsewhere_out`. A purge of such a note is not reported as queued, and its message is "Note permanently deleted." Other callers are unchanged.
10. **`eac099bc72` 12D stays inside two lint ratchets.** After the cherry-pick, `tests/lint` failed one test the branch passed before it, `test_service_singleton_ratchet[globals]`.
    - **The pool.** The request drainer built its thread pool lazily behind a `global` statement. The pool is per process by design, like the claims, so it is now built at import, as `async_db_wrapper.py`'s `DB_THREAD_POOL` is. A `ThreadPoolExecutor` starts no thread before its first drain.
    - **`SyncV2Service.push`.** The hook took it to 539 lines, one past its ceiling. Its two early returns that refuse every envelope with one error now share `_reject_every_envelope`, instead of the ceiling rising.
11. **This commit.** The sync doc's §4.2 "When it runs" and Status line for 12D and the shared drainer, and this log.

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
  - A purge whose tombstone was queued says "Its deletion is queued for Sync: synced devices will delete their copies once Sync can publish it." A note another dataset holds is never published, so its purge says only "Note permanently deleted." (item 9).
  - Empty Trash counts such notes.
  - Internally, `NotePurgeResult` gained `tombstone_queued` and `NotesTrashPurgeResult` gained `queued_ids`. The response fields are unchanged.

## 5. Lane 12D: the sweep, its settings and the push/pull drain

Built separately and cherry-picked as four commits.

- **`79da95f740` Shared owner iteration.**
  - The Notes Trash job's owner walk moved to `services/chacha_owner_sweep.py`: page owners from AuthNZ, open each owner's ChaChaNotes with that owner as `client_id` (RLS), pass over a SQLite owner with no ChaChaNotes file without creating one, and wait for the stop event between passes.
  - The Trash job keeps its behaviour and names.
- **`ca84c7a49c` The sweep** (`services/sync_outbox_drain_service.py`, `run_sync_outbox_drain_pass`). The backstop for rows no request published: a blocked dataset, a busy fence, a Sync outage.
  - **Who it drains.** An owner without Sync storage or an active profile is passed over before ChaChaNotes is opened; in multi-user mode that costs a file check. An owner whose lookup raises is skipped without calling the drain, which would drop the rows as having no profile.
  - **Per-owner isolation.** Each owner drains at most `SYNC_V2_OUTBOX_DRAIN_BATCH` rows per pass, on a worker thread in its own ChaCha operation. One owner's failure never stops the others, and the stop event is checked before every owner.
  - **The claim.** `core/Sync/v2/outbox_drainer.py` holds a per-process owner claim (`try_claim_owner_drain`, `release_owner_drain`), so the sweep, a device's exchange and the inline drain don't queue on one owner's projection fence. An owner another drain holds counts as busy.
  - **`drain_owner_outbox`** runs the drain, then an empty transaction on PostgreSQL (item 8).
  - **The stale warning.** The oldest row still pending after `SYNC_V2_OUTBOX_STALE_WARN_SEC` is warned about once.
  - **Settings** are env only, in `core/config_sections/sync_outbox.py`, clamped; an unparsable value falls back to its default.
- **`a302ecb573` The worker** (`sync_outbox_drain_task`). A cleanup stop-event worker next to `notes_trash_purge_task`, stopped in the background-worker shutdown phase.
  - It is on by default and off in test mode; `SYNC_V2_OUTBOX_DRAIN_ENABLED` overrides both.
  - The `startup_cleanup_workers.py` test-mode ceiling rose from 5 to 6, with a reason.
  - Both `Env_Vars.md` copies document the settings.
- **`705fda9a38` The push/pull drain.** `SyncV2Service.push` and `pull` call an injected `outbox_drainer` first, after the dataset and device checks, so the device receives the owner's outbox rows in the same exchange.
  - **Scope.** Only for the owner's default personal dataset, the one the outbox publishes into.
  - **Who gets it.** The factory gives every service a `SyncOutboxRequestDrainer` bound to the owner's ChaChaNotes handle. A service built without one skips the drain.
  - **Bounded wait.** Nothing pending costs one indexed read. Otherwise the drainer claims the owner, drains on a four-thread pool in its own ChaCha operation, and waits at most `SYNC_V2_OUTBOX_DRAIN_REQUEST_WAIT_SEC`. A drain still running then finishes in the background.
  - **Never fails the exchange.** A failure is logged and the push or pull goes on (Q8).

**Settings** (`Docs/Operations/Env_Vars.md`, "Sync v2 Outbox"):

| Variable | Meaning | Default |
|---|---|---|
| `SYNC_V2_OUTBOX_DRAIN_ENABLED` | Run the sweep | on, off in test mode |
| `SYNC_V2_OUTBOX_DRAIN_INTERVAL_SEC` | Seconds between sweeps | 300, at least 30 |
| `SYNC_V2_OUTBOX_DRAIN_BATCH` | Rows per owner per sweep, and per inline or push/pull drain | 200, 1–1000 |
| `SYNC_V2_OUTBOX_DRAIN_REQUEST_WAIT_SEC` | How long a push, a pull or a completion reply waits for its drain | 2, 0–30 |
| `SYNC_V2_OUTBOX_STALE_WARN_SEC` | A row pending this long is warned about once | 86400, at least 60 |

**12D's open risks:**

- **A lapsed profile.** Rows of an owner whose profile lapsed (archived, or Sync storage removed) are never swept. The sweep passes such an owner over, and only a drain given no service drops rows. They stay in the outbox until the profile is active again.
- **A drain past its wait shares the service.** A background drain that outlives its request (inline or push/pull) uses the same `SyncV2Service` as the request's thread. The service is built per owner and the fence serializes projection, but the service object is shared across threads.
- **Per-process claims.** Each process (worker) can drain the same owner at once. That is safe, because the drain publishes by object id, but the second drain waits on the first one's fence.

## 6. Known limits

- **Rows the inline drain leaves wait for the next drain.** That means a device's push or pull, or the sweep, at most `SYNC_V2_OUTBOX_DRAIN_INTERVAL_SEC` later. This covers:
  - a provider failure or a cancelled stream;
  - a failed profile lookup;
  - an owner another drain held;
  - rows past the batch;
  - a blocked dataset.

  Delete and purge tombstones have no inline drain; they wait for the same two drains.
- **12D's open risks** (§5): lapsed profiles, a background drain sharing the service, and per-process claims.
- **Only the #3182 path is wired.** About nine other chat writers, conversation updates and several note writers still skip Sync v2. They are Wave 12c (decision 33).
- **Updates are not published.** In-place updates (the legacy regenerate re-parent, `PATCH /chat/conversations/{id}`) need routing, not an applied capture. Wave 12c.
- **Server-settled turns** (`/chat/completions` with a selection) are still refused for Sync owners. Wave 12b (decision 37).
- **No backfill.** Rows written before the migration are not enrolled (sync doc §4.3).
- **Lint ratchets that still fail.** `tldw_Server_API/tests/lint` has 16 failures on this branch, the same 16 names as before 12D (item 10):
  - layering and core→api imports;
  - function size and env reads (including the env-var docs ratchet);
  - delegated callers and endpoint patches;
  - keyword identity, service singletons, test-mode branches and test-seam env reads;
  - a fresh-interpreter import of `endpoints.chat`, whose subprocess cannot import `tldw_profile_core` in this environment.

  None of their entries is a file, function or count this wave grew. For the two counts that name wave files:
  - `character_messages.py` has 33 delegated calls at `44a07ccc53` and 32 here, against a ceiling of 31.
  - `notes.py`'s endpoint patches are the same as on the base.

  The base's ratchets were not run as a whole.

## 7. Test runs

The second pass's runs, at `fb715add5f`, with a local PostgreSQL for the PostgreSQL variants. The PostgreSQL column counts the tests whose name says PostgreSQL; a test that runs on both backends in one body counts under SQLite.

| Set | SQLite and other | PostgreSQL | Failures |
|---|---|---|---|
| Sync: outbox drain and its contract, push/pull hook, end to end, completion saves, history capture, unenrolled delete and its contract, notes Trash purge, `test_sync_v2_service.py`, factory, endpoints, outbox store, v93 migration, structure pins | 556 | 116 | none |
| Services: the sweep, cleanup workers, worker groups, lifecycle matrix and catalog, Trash purge job | 109 | 1 | none |
| Chat: `Chat_NEW`, and the `Chat/unit` and `Chat/integration` files 12C touched | 1,677 passed, 15 skipped | 74 | 3, all on base |
| Notes: `ChaChaNotesDB`, Trash purge API, MCP permanent delete, four `Notes_NEW` files | 1,254 | 349, 1 skipped | 1, on base |
| `tests/lint` | 614 passed | | the 16 known (above) |

`eac099bc72` changed only the drainer's pool and `SyncV2Service.push`. After it these ran again:
- the singleton and function-size ratchets, which now hold only base entries;
- 143 tests (26 PostgreSQL), covering the push rejections, the hook, the drain, the inline drain, the sweep and the end-to-end file. All passed.

Each failure also fails alone, and fails the same way at `44a07ccc53`:

- `Chat_NEW/integration/test_chat_completions_api.py::test_saved_media_analysis_dispatches_the_whole_book_only_when_it_fits`, the two 1,405,967-token cases: 503 `moderation_unavailable`.
- `Chat/integration/test_persona_backed_chat_conversations.py::test_failed_retry_handles_legacy_metadata_reads[invalid-json]`: 500.
- `ChaChaNotesDB/test_notes_moodboard_studio_sync_postgres_tenancy.py::test_current_postgres_ordinary_runtime_still_rejects_writable_migration_version`: "Ingestion sink receipts table is missing" where it expects "runtime migration-version authority is unsafe".
