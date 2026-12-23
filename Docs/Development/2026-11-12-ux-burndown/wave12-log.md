# Wave 12 log: the server Sync v2 outbox, #3182 (2026-12-11)

Wave 12 of the /notes and /chat burn-down (#3101). Scope and agreed interfaces: `wave12-outbox-scope.md`. Owner decisions 20 and 33–37 are in the plan.

- Branch `ux/burndown-wave12` started at `44a07ccc53`. Sections 1 to 9 refer to the restack on Wave 14 (#4812). Section 10 covers the rebase after Wave 14 merged.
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
| 12A, schema and store | `aa93a95eb0`, `ddc8745ac1`, `62bd01f044` | The `sync_outbox` table in ChaChaNotes (SQLite v93, PostgreSQL v99, with forced row-level security by owner). The store is `db.sync_outbox`: `enqueue`, `list_pending`, `has_pending`, `delete` and `record_attempt`. `delete` and `record_attempt` take an optional `kind`, so a tombstone that upgraded a create between two commits is not lost. |
| 12B, the drain | `445f28f919`, `d21b63d96c`, `3772ae9e09`, `d6b24a0aab` | `drain_sync_outbox` (`core/Sync/v2/outbox.py`) publishes an owner's pending rows in order as applied server-origin envelopes. It drops what must never be published (workspace chats, Q9 objects, stale tombstones), leaves rows pending for a blocked dataset or a Sync failure, and marks permanent refusals `failed`. The chat payload builders moved to `core/Sync/v2/chat_payloads.py`. `server_origin.py` gained `publish_unpublished_server_origin_objects`. |
| 12C, the completion save | `ca86a6f690`, `e4a8eb2f33` | `core/Chat/sync_outbox_arming.py` decides once per `/chat/completions` request, before the first write, whether its saves go to the outbox. That is a persisted, global, non-media, unversioned save by an owner with an active profile. Each write then enqueues its row in its own transaction: the chat it creates, and the system, user, retry-instruction, assistant, tool and tool-loop rows. |
| 12E, durable tombstones (decision 35) | `b3f9527b19`, `046dce820a`, `08b93d537b` | A direct message delete, a direct chat delete and a Notes Trash purge record their id-only tombstone in the outbox, in the delete's own transaction. The drain publishes it once Sync can take it, or drops it when the route already published it. |
| 12D, the sweep, its settings and the push/pull drain | `1ce89a4b79`, `6525dff391`, `a64d2e1c4c`, `45b090c87b` | §5. |

## 2. Integration

1. **`b8f8750ccc` The drain's settle writes are committed on PostgreSQL.** Lane 12D found this.
   - **The bug.** The drain reads the owner's rows, and psycopg leaves that read's implicit transaction open. The store's `delete` and `record_attempt` used `preserve_existing=True`, so they joined that transaction and never committed it.
   - **The effect.** Under an operation-scoped checkout, the published, dropped and failed rows came back when the connection was released. On a thread-local connection, the row locks stayed held.
   - **The fix is in the store.** Both methods commit their own write unless the caller has an explicit transaction open, which they still join. A caller that commits again afterwards is unaffected.
   - **Tests, red first, on PostgreSQL.** For a thread-local connection and an operation checkout, a separate handle sees the published and dropped rows gone, the failed row's attempt recorded, and no row lock held. A caller's explicit transaction that commits or rolls back still decides.
2. **`0fc7251bf4` An inline drain after a completion's last save.** This is §4.2's "published by the next request".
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
3. **`3063425b73` End to end.** The real chat route, outbox, drain and Sync service; only the provider and the profile lookup are faked. A second device pulls from its cursor and applies each page. Each case runs streamed and not, on SQLite and on PostgreSQL under forced RLS. The device ends with the whole turn, in order and once:
   - after the inline drain;
   - when the inline drain was lost (the next completion publishes both turns);
   - when Sync failed during it;
   - when its outbox delete was lost;
   - after a provider failure.
4. **`193616887b` A refused message delete no longer claims Sync failed** (§3).
5. **`80cae4f655` The wave stays inside two lint ratchets.**
   - The drain and the payload builder read through the stores (`conversation_store`, `message_store`, `note_store`), not CharactersRAGDB's delegated methods.
   - Three tests no longer patch the `character_messages` endpoint module. 12C's profile fixture fakes the Sync factory the real lookup calls, and the end-to-end test reuses it. The Q8 test patches the chat facade in its home module.
6. **`c39a2b3b64` The docs and the purge messages** (§4).

After 12D was cherry-picked (head `45b090c87b`):

7. **`05d4aac6bf` The inline drain runs through 12D's drainer.** `_drain_owner_outbox` runs `SyncOutboxRequestDrainer`, the drainer a device's push or pull runs, configured from `core/config_sections/sync_outbox.py`.
   - **Rows.** At most `SYNC_V2_OUTBOX_DRAIN_BATCH` (default 200), the batch setting itself: the env docs already named "a drain after a save" as one it bounds.
   - **The wait.** The reply waits at most `SYNC_V2_OUTBOX_DRAIN_REQUEST_WAIT_SEC` (default 2 seconds), the same concept as for a push or pull, plus one indexed pending-row read.
   - **The claim.** The drainer claims the owner in this process. An owner another drain holds is neither drained nor waited for. The claim is released when the drain ends, also when it outlives the wait and finishes in the background on the drainer's pool.
   - **Operations.** The pending-row read runs in an independent ChaCha operation, so a PostgreSQL read never stays open on the request's shared connection. The drain runs in another independent operation, on the drainer's pool.
   - **Docs.** The env docs (both copies) and the config docstrings now name the completion reply next to the push and pull. They also say the outbox holds the delete and purge tombstones, and that one drain at a time handles an owner per process.
8. **`abfa15e08f` Why the drain still commits after it returns.** 12D's `drain_owner_outbox` ends with an empty transaction on PostgreSQL. Since `b8f8750ccc` the store commits its own settle writes, so that commit no longer carries them.
   - **Kept.** A drain whose last step is a read (nothing pending, or a failed read) still leaves the driver's implicit transaction open. On a thread's own connection that sits idle in transaction, keeping its snapshot and table locks. Inside a caller's explicit transaction the empty transaction joins and commits nothing.
   - **Only the docstring changed.** 12D's sweep and hook tests pass on both backends with both fixes in place (§7).
9. **`df12eb6596` The Q9 purge message.** `delete_unenrolled_server_origin_objects` already decided that another dataset holds a deleted note and skipped its tombstone. It now reports those objects through `held_elsewhere_out`. A purge of such a note is not reported as queued, and its message is "Note permanently deleted." Other callers are unchanged.
10. **`79753eb638` 12D stays inside two lint ratchets.** After the cherry-pick, `tests/lint` failed one test the branch passed before it, `test_service_singleton_ratchet[globals]`.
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

- **`1ce89a4b79` Shared owner iteration.**
  - The Notes Trash job's owner walk moved to `services/chacha_owner_sweep.py`: page owners from AuthNZ, open each owner's ChaChaNotes with that owner as `client_id` (RLS), pass over a SQLite owner with no ChaChaNotes file without creating one, and wait for the stop event between passes.
  - The Trash job keeps its behaviour and names.
- **`6525dff391` The sweep** (`services/sync_outbox_drain_service.py`, `run_sync_outbox_drain_pass`). The backstop for rows no request published: a blocked dataset, a busy fence, a Sync outage.
  - **Who it drains.** An owner without Sync storage or an active profile is passed over before ChaChaNotes is opened; in multi-user mode that costs a file check. An owner whose lookup raises is skipped without calling the drain, which would drop the rows as having no profile.
  - **Per-owner isolation.** Each owner drains at most `SYNC_V2_OUTBOX_DRAIN_BATCH` rows per pass, on a worker thread in its own ChaCha operation. One owner's failure never stops the others, and the stop event is checked before every owner.
  - **The claim.** `core/Sync/v2/outbox_drainer.py` holds a per-process owner claim (`try_claim_owner_drain`, `release_owner_drain`), so the sweep, a device's exchange and the inline drain don't queue on one owner's projection fence. An owner another drain holds counts as busy.
  - **`drain_owner_outbox`** runs the drain, then an empty transaction on PostgreSQL (item 8).
  - **The stale warning.** The oldest row still pending after `SYNC_V2_OUTBOX_STALE_WARN_SEC` is warned about once.
  - **Settings** are env only, in `core/config_sections/sync_outbox.py`, clamped; an unparsable value falls back to its default.
- **`a64d2e1c4c` The worker** (`sync_outbox_drain_task`). A cleanup stop-event worker next to `notes_trash_purge_task`, stopped in the background-worker shutdown phase.
  - It is on by default and off in test mode; `SYNC_V2_OUTBOX_DRAIN_ENABLED` overrides both.
  - The `startup_cleanup_workers.py` test-mode ceiling rose from 5 to 6, with a reason.
  - Both `Env_Vars.md` copies document the settings.
- **`45b090c87b` The push/pull drain.** `SyncV2Service.push` and `pull` call an injected `outbox_drainer` first, after the dataset and device checks, so the device receives the owner's outbox rows in the same exchange.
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
- **After the review rounds (§8):**
  - **The sweep's profile check.** For an owner with Sync storage, the sweep builds the full Sync service every pass. With more than 256 such owners this cycles the factory's `lru_cache(256)`.
  - **The stale warning** is given once per process, so every worker warns about the same row.
  - **The stale check** reads the head row with `list_pending`, which marks an unreadable row `failed`. The exchange uses `peek_head`, which doesn't write.
  - **A 60-second lag.** After a row is refused because its predecessor isn't resolved, or its history never applied, an exchange skips its drain for `WAITING_ROW_BACKOFF_SEC` (60 seconds). Once the cause is fixed, a device can wait up to that long. The sweep isn't held back.
  - **A deterministic database error** holds the owner's queue for at least 7 days and 100 attempts before the row is failed (§8, round 2). The drain can't tell it from an outage.
  - **Saturated lookups.** If all four profile-lookup threads hang, completions fall back to the sweep until the server restarts.
  - **Lock errors.** `Sync_DB._is_materialization_lock_error` matches "database is locked" anywhere in the error chain, so a ChaChaNotes lock inside the fence gives a retryable 503 `sync_server_origin_append_failed`. This was already so before the wave.
- **`error_since` was added in place** to the unreleased v93 and v99 (§8). A local database migrated by an earlier Wave 12 build lacks the column, and its drains fail until it is rebuilt. No released build has v93 or v99.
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

The final full runs were on the Wave 12 head that sat on Wave 14 before its second rebase (§9). They used Python 3.12 with a local PostgreSQL, ran three workers in random order, and had a 240-second signal timeout per test. Each set includes its PostgreSQL variants. Every failure was rerun in a fixed order on this branch and on Wave 14: the same ids fail on both, except where noted.

| Set | Passed | Failed |
|---|---|---|
| `tests/Sync` | 3,690 | 1, on base |
| `tests/ChaChaNotesDB` | 1,561 (1 skipped) | 1, on base |
| `tests/DB_Management`: the ChaChaNotes, migration, structure and history-select files | 1,081 (1 skipped) | 15: 14 on base, and `test_db_migration_planning.py::test_split_statements_preserves_sql_literal_values`, which passes alone |
| `tests/Services` | 1,909 | 3, on base |
| `tests/Chat_NEW` | 1,048 (11 skipped) | 3: 2 on base, and `test_chat_command_replace_mode.py::test_chat_command_replace_mode_truncates_injected_text`, which passes alone |
| `tests/Chat/unit` | 2,864 (1 skipped) | 1: this wave's lookup-saturation test (below) |
| Notes Trash purge API | 18 | none |
| `tests/lint` | 626 | the 16 known (§6) |
| OpenAPI contract artifacts | 25 | none |

- **The lookup-saturation test** (`test_a_lookup_queued_behind_hung_ones_still_counts_as_failed_at_its_bound`) was racy. When a pool thread was still busy from an earlier test, one of its four hung lookups timed out while queued and was cancelled, as designed, and the test counted three threads.
  - `50eafe2d36` waits for all four threads to be inside a hung lookup.
  - With one thread held busy, the old version failed three times out of three; the new one passed every run.
- **The base failures:**
  - the PostgreSQL migration and handle tests in `DB_Management`;
  - `test_notes_moodboard_studio_sync_postgres_tenancy`;
  - `test_sync_v2_notes_link_postgres_contract`'s RLS case;
  - two Kanban retention tests and the router-groups contract;
  - the two 1,405,967-token media-analysis cases (503 `moderation_unavailable`).
- **Earlier runs** were full gate runs on each review round's head. Their failures were base failures or flakes that passed alone, and one run where the disk filled.
- **pre-commit** over the wave's commits (`96570c1880..HEAD`) passes.

## 8. The review and its fixes

The wave was reviewed in four slices against `44a07ccc53`:

- **A:** the schema, store and drain;
- **B:** the completion wiring and the inline drain;
- **C:** the delete and purge tombstones;
- **D:** the sweep and the push/pull hook.

Every slice said "with fixes", and none found anything Critical. Three lanes then fixed the findings in parallel from the same head: F1 the store and drain, F2 the wiring and worker, F3 the deletes. They were joined one commit at a time.

### Store and drain (F1)

- **Rows that could never publish piled up** (A, Important). For an owner whose default dataset is client-private, or whose chat domains aren't enrolled, every row was refused and marked `failed`, and nothing ever removed it.
  - The drain now deletes rows the dataset refuses for policy or enrollment, and logs it at info.
  - Adapter refusals and `unsupported_adapter_version` stay `failed`, so they can be diagnosed.
  - A `failed` row older than 30 days is deleted with a warning (`SYNC_OUTBOX_FAILED_RETENTION`). This backstops the other permanent failures.
  - Commit: `96741d4734`.
- **A tombstone over a pending create kept the create's place** (A, C). So a chat's tombstone could be published before its own messages' tombstones, and a device holding the chat then failed to apply them.
  - A tombstone now deletes the create and is inserted under a new seq, in the caller's transaction. It therefore follows everything enqueued before it.
  - The `kind=` guard stays as a second check.
  - Commit: `decd6fcc3e`.
- **Driver errors escaped the save path** (B). A raw `sqlite3` or backend error from the outbox insert gave a 500 after the provider had run, and in a stream it skipped the finalizer.
  - The store now wraps them in `CharactersRAGDBError`, and the existing handlers roll back that row alone.
  - A row whose payload can't be read is marked `failed` (`sync_outbox_payload_unreadable`). It isn't skipped, because a skipped row would stay pending forever.
  - Commit: `fea54114b4`.
- **A deterministic error held the queue forever** (A).
  - A row is marked `failed`, with a warning naming the code, after 10 failures in a row with the same error code, and only once it has been queued for at least an hour. Drains run on every save, push, pull and sweep, so without the age floor a busy device could reach 10 in minutes.
  - The attempt is counted on the row whose publication raised (`SyncUnpublishedObjectError`), not on the head. Counting on the head would fail an innocent row.
  - An outage, a busy fence or an unresolved predecessor never fails a row.
  - `sync_object_history_not_applied` now leaves the row pending ("blocked") instead of failing it, and the same cap applies.
  - Commit: `237479732b`.
- **`delete` and `record_attempt` filter on the owner** (A). Commit: `3d7cfa8597`.
- **Docs.**
  - The store and drain docstrings now say exactly which transaction a write joins: on SQLite, any transaction open on the connection; on PostgreSQL, only a `db.transaction()` block. Commit: `1e97e2db3c`.
  - The sync doc's §4.2 drain rules match the new behaviour. Commit: `7f3a9cfb7c`.

### Wiring and worker (F2)

- **The inline drain no longer holds the reply** (B, D).
  - It used to wait up to 2 seconds on a default-executor thread, and the message saves share that executor. The stream's `tool_results`, `stream_end` and `[DONE]` waited behind it.
  - It now starts on the drainer's own pool and the reply returns at once. The claim is released when the drain ends.
  - A device's push or pull keeps its bounded wait. The env docs (both copies) and the sync doc now say that this bound limits only the wait, not the fence's 10-second lock timeout behind it.
  - Commit: `4cc6180c08`.
- **A completion arms only when its rows can publish** (A, B).
  - It isn't armed when the dataset refuses applied captures for the domain, or when there is no dataset.
  - The profile lookup is bounded at 2 seconds, and a timeout counts as a failed lookup.
  - A transient failure still arms. A permanent one doesn't, including the shared-store refusal in multi-user mode, which `Sync_DB` now raises as `SyncStoreConfigurationError`.
  - The log names the owner.
  - Commit: `a84c42ede9`.
- **A chat that was never published** (B). A save into an existing chat now enqueues the chat once per request, before its first message, so a device never receives messages for a chat it doesn't have.
  - The drain treats a chat with history as already published, so this is idempotent.
  - The chat's older messages are still not published. That is enrollment (sync doc §4.3).
  - Commit: `d562b969be`.
- **A workspace chat forked into a new global chat is enqueued** (B). The fork carries an arming, and the profile is looked up only if the fork happens. Commit: `2d10721a92`.
- **The sweep and the hook** (D):
  - `SYNC_V2_OUTBOX_STALE_WARN_SEC` is capped at one year (`17a08ab60f`). A larger value used to stop every sweep pass with an `OverflowError`.
  - A push settles a stranded tombstone before it starts its drain (`b02236d942`).
  - After a `sync_projection_predecessor_unresolved` refusal of the next row, an exchange skips its drain for 60 seconds (`4962bcf691`). The sweep isn't held back. After the conflict is resolved, an exchange's drain can therefore lag up to 60 seconds.
  - The request drain pool is shut down with the app without waiting (`40a6ce855b`). Queued drains are cancelled and release their claims.
  - The sweep's skip warnings name the owner (`a9d8c7c61e`). A configuration the store refuses ends the pass with one warning, and no longer creates an empty user directory.
  - The first sweep waits a random 0–25% of the interval, so processes don't sweep in lockstep (`addc220ddc`).
  - A failing stale-row check no longer discards the drain's counts (`49f46627cd`).
  - `is_default_personal_dataset` is the one test of the owner's default dataset. `server_origin` now uses it too (`fe1c3f1ce8`).

### Deletes (F3)

- **A blocked purge behind history that never applied said "queued"** (C, Important). The tombstone was never published: the drain refuses that history.
  - The blocked path now reads the note's Sync head first, as the unblocked path does. When no tombstone can build on it, it queues nothing and says "Note permanently deleted."
  - Commit: `384fc41594`.
- **An outbox `InputError` in a direct message or chat delete** is now the database's 500 ("Failed to delete message" or "Failed to delete chat session"), not `sync_server_origin_failed`. Commit: `39f330b56a`.
- **The two-transaction chat delete is pinned by tests** (`62523cd5b4`). It stays two transactions: messages with Sync history get their tombstones appended after the first fence call, so one transaction would publish the chat's tombstone before theirs.
- **Coverage** (`fb24486c53`). An outbox write failure now has tests for the chat step, for Empty Trash's per-note isolation, and for the message delete under PostgreSQL RLS.

### Integration

- `1cea981eed` and `2224765f5b`: the driver-error tests wait for the background drain before counting it.
- `8b76fcd731`: the OpenAPI fingerprint. The purge and delete descriptions changed, but no path or schema did.

The branch was then stacked on Wave 14 (#4812), so that one OpenAPI fingerprint covers both waves (§9).

### Review of the fixes, round 1: "with fixes"

- **Important: escalation failed a row because of where an error happened, not what it was.** A Sync store timeout or a dropped connection inside the fence counted as the row's own failure. A chat create failed that way was never retried, and its messages then published without it.
  - **Fix** (`3d33531cf4`): database and network errors inside the fence leave the row pending as `sync_outbox_transient_error`.
  - When a chat create fails, the store fails that chat's pending message creates too. A message whose chat Sync doesn't hold is refused as `sync_parent_not_published`, so a message is never published ahead of its chat.
- **Minor items:**
  - The exchange also backs off while a row waits on its own unapplied history (`6e24ab628a`). The two codes are one shared set, and the Notes purge comment now matches.
  - The exchange's pre-drain check is `peek_head`, which never decodes or writes (`ea71d0376c`). An unreadable head no longer stops an exchange from draining.
  - PostgreSQL fences now set `lock_timeout` before their first lock, so every lock wait, including retention's device lock, is bounded at 10 seconds (`820c4797a6`).
    - A lock timeout is now `SyncMaterializationBusyError`. That mapping was already broken for the projection lock before this wave.
    - A drain can no longer hang on a lock and keep the process from exiting.
  - The executor registry unregisters before shutdown, and only the executor it is shutting down, so a pool rebuilt during shutdown stays registered (`da4eb8048c`).
  - The test fixtures wait for the inline drain before they close their databases (`4bf22e3565`).
  - Profile lookups run on their own four-thread pool, so a hung Sync store can't take the threads message saves use (`d880f1707d`).
  - A found chat is recorded inside each message transaction into it, under a savepoint, instead of in a transaction of its own (`c7e0b26ad3`). A repeat keeps the earlier seq.

### Review of the fixes, round 2: "ready with fixes"

Minor items only. Each was fixed with a test that failed first.

- **A deterministic database error stalled an owner's queue for good.** Both backends raise most statement errors as a bare `DatabaseError`, so the drain can't tell a data or syntax error from an outage. Such a row stayed pending, and nothing behind it was published.
  - **Fix** (`1cb2423064`): a row is failed, logged at ERROR with the owner and the error class, once the same transient error has held it for 100 attempts in a row over at least 7 days.
  - The streak start is stored in a new `error_since` column. It is added to the outbox table in place in v93 and v99, which no released build has.
  - Only an error met while publishing that row can fail it. An error that stops the whole pass never does.
  - The SQLSTATE classes that could never match on that path were removed, and the docstring says what the drain can and can't tell apart.
- **A message failed as `sync_parent_not_published` was never retried**, which left a permanent hole on devices.
  - **Fix** (`12a8758b2f`): a pass that lists a chat's create reopens that chat's message creates failed for that reason. They are published right after the chat, in their original order.
  - Within a pass, a chat create always goes ahead of its listed messages.
- **On SQLite, a savepoint error could be swallowed** after SQLite had rolled back the whole transaction itself (a full disk or an I/O error). The message's outbox row would then commit on its own. The error is now re-raised (`756b56da92`).
- **The publish check:** a chat with Sync object state but no head now counts as published, as it does when publishing (`73f388c914`).
- **A rename:** `BLOCKED_DATASET_BACKOFF_SEC` is now `WAITING_ROW_BACKOFF_SEC`, since it also covers unapplied history (`516013097a`).
- **A known limit, documented** (`377bb669d4`): if all four lookup threads hang, completions fall back to the sweep until the server restarts.

## 9. The restack onto Wave 14 and dev

The merge queue took Wave 14 (#4812) out of the line twice on 2026-12-12, each time because its OpenAPI fingerprint conflicted with dev. The owner's session rebased it onto dev `9e02e0f581` and added a Chatbooks fix (TASK-16363). After the second eviction the owner's session rebased it again, onto dev `05bef9bde0`, as `96570c1880`. Wave 12 sits on that head.

Dev had moved the completion code in the meantime (`737bd05266`, `daf2a4ef97`). `_save_message_turn_to_db` is now in `core/Chat/persistence_service.py`. The completion's `deps` carries only the names tests patch, and `_build_chat_history_context` takes `active_message_sync_service` as an argument. Six Wave 12 commits changed in the restack:

- **The save path** (`e4a8eb2f33`): its outbox enqueue moved to `persistence_service._save_message_turn_to_db`, unchanged.
- **The arming** (`e4a8eb2f33`, `0fc7251bf4`, `2d10721a92`): `_arm_sync_outbox` takes the profile lookup as an argument. It reads `_resolve_conversation_scope` from `core/Chat/conversation_scope.py`, and the default from `completion_settings.DEFAULT_SAVE_TO_DB`. The workspace-fork lookup (`2d10721a92`) merged without a conflict but still used the old `deps` names, so it was corrected in that commit.
- **Imports** (`237479732b`, `a84c42ede9`): the error imports and exports carry both dev's `SyncNoteAlreadyExistsError` (`85357a118a`) and this wave's names.
- **The fingerprint** (`8b76fcd731`) was regenerated. Wave 12 still changes no path.

**For 12c:** dev's `85357a118a` raises `SyncNoteAlreadyExistsError` when a server note create conflicts with a note Sync already holds. The outbox publishes no note creates yet. When 12c adds them, the drain must settle such a row, not retry it.

## 10. Integration after Wave 14 merged (TASK-16409)

PR #5050 replays the 72 Wave 12 commits after `96570c1880` on dev `09031e44e0`. Only the generated OpenAPI fingerprint conflicted. It was regenerated from the server. Both contract checks passed with 2,306 paths and 3,576 schemas.

The startup delay now uses SystemRandom once per worker. The test fixture sets the database error's cause directly. The structure check also caught a missing SQLite helper after #5049. TASK-16402 restores that method without changing the search expressions, the PostgreSQL dispatcher or the manifest. All 669 tests across the 25 affected modules passed on the combined source with seed 5050, including SQLite and PostgreSQL.

**Upgrade compatibility.** The separate historical catalog work in #4766 uses the same SQLite v93 and PostgreSQL v99 for different changes. Its preflight rejected both SQLite databases upgraded by this PR. That work needs a migration from these outbox catalogs that preserves pending entries and existing history before it can land.

**ADR assessment.** This integration keeps the applied capture design in [section 4.2](../../Design/2026-10-04-d7-sync-v2-native-history.md#42-a-durable-record-of-unpublished-rows-transactional-outbox) and the ownership rules in [ADR-080](../../ADR/080-chacha-postgres-checkouts-owned-by-entry-points.md). It uses the contract process in [ADR-069](../../ADR/069-frontend-api-contract-package.md). Compound Sync mutation batches remain governed by [ADR-034](../../ADR/034-durable-server-origin-sync-mutation-batches.md). The rebase adds no new architectural rule.
