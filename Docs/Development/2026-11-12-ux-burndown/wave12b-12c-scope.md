# Waves 12b and 12c: scope (2026-12-12)

Planned on Wave 12's branch at `f651b5bec9`, before Wave 12 landed as #5050. Line numbers are from that tree and may have moved on dev. The owner answered every question on 2026-12-13, as recommended: decisions 48 to 57 in `../2026-11-12-ux-burndown-plan.md`.

- **Paths** are under `tldw_Server_API/app/` unless they start with `tldw_Server_API/tests/` (`T/`), `apps/` or `Docs/`.
- **Sources:** "the log" is `Docs/Development/2026-11-12-ux-burndown/wave12-log.md`, "the scope" is `wave12-outbox-scope.md`, "the plan" is `2026-11-12-ux-burndown-plan.md`, and "the sync doc" is `Docs/Design/2026-10-04-d7-sync-v2-native-history.md`.
- **Evidence marks:**
  - **[V]**: I opened the line at `f651b5bec9`.
  - **[I]**: it comes from a read-only inventory pass over that tree. I spot-checked about a third of those, and every spot check held.
  - **[U]**: not verified; the lane must check it first.
- **Owner questions** are numbered Q12b-n and Q12c-n here. They are the plan's decisions 48 to 57: Q12b-1 to Q12b-3 are 48 to 50, and Q12c-1 to Q12c-7 are 51 to 57.

The rules every change below keeps:
- **Q8:** Sync never fails, blocks or slows a save, delete or exchange.
- **Q9:** an object another dataset holds is never published.
- **#3198:** tombstones are id-only.
- **Decision 34:** rows are published as stored text, and image bytes stay on the server.
- **The outbox:** the row is written in the writer's own transaction, and the drain publishes in order.

---

## 0. Corrections to the Wave 12 scope

1. **Five of the scope's six note-writer rows are wrong. [I, spot-checked V]**
   - MCP notes, the Workflows knowledge adapter, Notes Studio and Chatbooks note import all go through Notes Sync when the owner has a profile. The lines the scope cites (`notes_module.py:1961`, `:2006`; `crud.py:189`, `:228`, `:242`; `studio_service.py:258`, `:376`; `chatbook_service.py`) are the `else` branches that run only without Sync.
   - Only **Agent lessons** writes notes outside Sync (`agent_lessons_service.py:182`, `:195` [V]).
   - **So the "notes.note create builder" is needed only if agent lessons go through the outbox (Q12c-3).**
2. **Chat writers the scope missed. [I, spot-checked V]**
   - The Workflows `character_chat` step (`Workflows/adapters/integration/messaging.py:run_character_chat_adapter` :762 [V]). It writes global chats and turns through `character_chat.start_new_chat_session` and `post_character_turn` (:1227 [V]), with no Sync.
   - Clustering's bulk version bump over **all** of an owner's chats (`conversation_enrichment.py:285-292` [V]).
   - Settings-only version bumps.
   - The admin data-subject erasure's raw `DELETE`.
3. **Dead code or unreachable paths. [I]**
   - `chat_history.save_chat_history_to_db_wrapper` has only test callers.
   - `conversation_enrichment._update_conversation_with_retry` has no callers.
   - Auto-tagging is reached for a Sync-owned global chat only through `post_message_to_conversation`. That function's route callers are Sync-gated, but the Workflows `character_chat` step may reach it ([U], see C3).
4. **Existing bugs found on the way** (from reading; none was run):
   - **Chat workflows rows carry `client_id` "web".** The value is the `X-Client-ID` header or `"web"`, not the owner (`chat_workflows.py:802` [V]). The `chat.conversation` payload publishes the row's `client_id` (`Sync/v2/chat_payloads.py:41` [V]).
   - **The Workflows notes adapter opens a nested `<base>/<uid>/<uid>/ChaChaNotes.db`.** The path comes from `crud.py:178-182` [V] and `Notes_Library._get_db` (:110-136 [I]). Under Sync it would likely fail to read back the note the materializer wrote [U].
   - **Agent lessons is not atomic.** It writes the note and then the proposal (`:202-212` [V]) as separate commits, so a retry after a lost proposal update creates a second note.
5. **The outbox's `kind` CHECK constraint.** The `sync_outbox` table has `CHECK (kind IN ('create', 'tombstone'))` (`chacha/migrations/sqlite_steps.py` ~:2566 [V]; PostgreSQL `postgres_steps.py:2535` [V]). Any new kind needs a migration (Q12c-1).

---

## Wave 12b: server-settled turns for Sync owners, saved system rows, CM-04 (3)

The decisions it covers:
- **37:** server-settled turns for Sync owners, revisiting 23.
- **45:** saved system rows go into the model context, and error rows never do.
- **45's second part:** a design note for CM-04 (3).

### 12b.1 Inventory

**Server-settled turn (decision 37)**

| # | Writer or route | file:function (line) | What it does today |
|---|---|---|---|
| B1 | Completion refusal | `core/Chat/completion_preparation.py:_build_chat_history_context` (:552-553) [V] | Any native selection whose owner has an active service gets 409 `sync_owner_unsupported`, before any write. |
| B2 | Arming | `completion_preparation.py:_arm_sync_outbox` (:501-529) → `Chat/sync_outbox_arming.py:arm_completion_save` [V] | `versioned=state.native_history_selection is not None`, so a native turn is never armed. |
| B3 | Admission write | `core/Chat/history_context.py:build_context_and_messages`, inner `accept_history` (:526-645) [V] | One `chat_db.transaction()`. `append_selected_history_inputs(..., conn=conn)` (:634) writes the user and tool input chain and its authority (`chacha/message_store.py:917-1025` [V]). It returns only the admission, not the chain ids. Regenerate and Continue (`reuse_selected_history_admission`) and existing input write no rows [V]. |
| B4 | Found chat | `history_context.py:774`, `record_existing_conversation` [V] | Runs after the conversation is resolved, which is **after** `accept_history`. A native admission would enqueue its rows before the chat's row. |
| B5 | Settlement write | `completion_preparation.py:_completion_save_message_with_continuation` (:600-622) [V] | Drops system rows (returns `None`). Assistant and tool rows go to `settle_history_admission` (`message_store.py:1204`) or `settle_selected_existing_input` (:1283) through `asyncio.to_thread`, with no `conn`, so the store opens its own transaction [V]. It never reaches `_save_message_turn_to_db`, where Wave 12's enqueue lives (`persistence_service.py:637-655` [V]). |
| B6 | Settlement callers | `completion_execution.py:707`, `:1001`; `streaming_pipeline.py:384`, `:421`; `tool_execution_service.py` [V/I] | Call `state.completion_save_message`, which is B5 for a native turn. |
| B7 | Inline drain | `completion_execution.py:1056`; `streaming_pipeline.py:433` [V] | Not gated on native; it does nothing because the request isn't armed. Whether a native **stream** settles through `save_callback`, and so reaches :433, is [U]. |
| B8 | Capture handshake | `api/v1/endpoints/chat.py:capture_conversation_history` (:3342) [V] | :3377-3382: 409 for a Sync owner when `required_capability == "tldw_history_server_existing_input_v1"` or the chat is bound to a character. :3415-3421: `native_completion_v1.supported = document is None and no Sync service`. |
| B9 | WebUI | `apps/packages/ui/src/hooks/chat-modes/chatModePipeline.ts:925` [V] | Server-settles only when `capture.native_completion_v1?.supported === true`. For 12b's main part no frontend change is needed, as decision 37 says. |
| B10 | Images, client-managed | `api/v1/endpoints/character_messages.py:send_message` (:561-568) [V] | 400 `sync_v2_binary_message_unsupported` for any message with an image under Sync. |
| B11 | Documents | `chat.py:3417`; `character_messages.py:555`; `character_chat_sessions.py:4697` [V] | Document chats stay refused. Unchanged. |

**Saved system and error rows (decision 45)**

| # | Where | file:function (line) | Today |
|---|---|---|---|
| B12 | Server context, native turn | `core/Chat/chat_service.py:_format_selected_history_messages` (:3380-3460), through `_history_for_request` (:3344) [V] | Maps the `system` sender to the `system` role and keeps it. It does **not** filter `__tldw_error__:` envelopes. |
| B13 | Server context, unversioned turn | `history_context.py:935-946` [V] | Already drops error envelopes (`_is_saved_chat_error_envelope`, `chat_service.py:3208`). |
| B14 | Client fallback | `apps/packages/ui/src/hooks/chat-modes/normalChatMode.ts:776-782` [V] | Any history row with role `system`, an assistant error payload, or reasoning without `reasoning_history_supported` means no `nativeCurrentInput`, so the turn stays client-settled. |
| B15 | Capability opt-in precedent | `chat.py:3348-3357`, `:3418-3420` [V] | `include_reasoning_history_support` and `include_existing_input_system_messages_support` add sub-flags to `native_completion_v1`. |

**CM-04 (3): sources at settlement (design note only, decision 45)**

| # | Where | Evidence |
|---|---|---|
| B16 | Metadata allow-list | `core/Chat/generation_metadata.py`: `GENERATION_METADATA_KEYS = {model_id, provider, finish_reason, usage, generation_status}`. There is no sources key [V]. |
| B17 | Sources key | `api/v1/schemas/chat_session_schemas.py:394-420`: `workspace_rag_sources_v1` on `metadata_extra` [V]. |
| B18 | Server refusal | `character_messages.py` ~:557-558: `metadata_extra` is accepted only on an unsynced workspace assistant message [V]. |
| B19 | Client refusal | `chatModePipeline.ts:963-964`: `unsupported_history_native_result_metadata` when a native turn has sources [V]. The Wave 8 scope's `:937-938` is stale. |

### 12b.2 Proposed changes

1. **Lift the refusal and arm native turns** (B1, B2).
   - Delete the 409 at `completion_preparation.py:552-553`.
   - `_arm_sync_outbox` arms versioned turns like any global save: drop the `versioned` gate, or pass `False` for native.
   - Workspace and media-analysis exclusions stay. The tenant guard (`arm_completion_save`, `tenant_id`) stays.
2. **Record the found chat before admission** (B4). For a versioned turn, call `record_existing_conversation(..., created=False, persists=True)` right after the arming, before `_build_context_and_messages_compat`. The admission's enqueue then puts the chat first.
3. **Enqueue the input chain in the admission's transaction** (B3).
   - `append_selected_history_inputs` gains an optional `appended_ids_out: list[str] | None`. The precedent is `delete_unenrolled_server_origin_objects`' `published_out` and `held_elsewhere_out`. This keeps the wire admission unchanged; the admission must not change, because its digest is stored.
   - `accept_history` then calls `arming.enqueue_messages(chat_db, conn, final_conversation_id, ids)` inside its `with chat_db.transaction() as conn`.
   - A refused selection rolls back the transaction and its outbox rows with it.
4. **Enqueue each settled row in the settlement's transaction** (B5).
   - In the closure, run `with db.transaction() as conn: mid = settle(..., conn=conn, ...); arming.enqueue_messages(db, conn, cid, [mid])` on a thread.
   - A replayed settle returns the existing id. Its enqueue does nothing, or writes a row the drain drops as `already_published`.
   - The `HistorySelectionError` → 409 mapping is unchanged.
5. **Publication: outbox only, no inline applied capture** (Q12b-1). The inline drain at B7 publishes after the last save. A provider failure after admission leaves the input rows to the next push, pull or sweep, as Wave 12 does after a failure.
6. **Lift the handshake refusals** (B8).
   - Remove the Sync clause from :3377-3382 for character chats and existing input (Q12b-3).
   - `supported` becomes `document is None`.
   - Add decision 45's sub-flag here, owned by lane 12b-A; see 12b.4.
7. **Images** (Q12b-2): publish as stored text.
8. **Decision 45, server side** (B12): in `_format_selected_history_messages`, skip rows for which `_is_saved_chat_error_envelope({"role": role, "content": text})` holds, and keep `system` rows. Advertise this as `native_completion_v1.saved_context_rows_supported: true`, behind `include_saved_context_rows_support`, following the B15 precedent.
9. **Decision 45, client side** (B14): in `normalChatMode.ts:776-782`, drop the `role === "system"` and error-payload clauses when the capture advertises the new flag. Keep them otherwise, so an older server still gets a client-settled turn.
   - None of the five #3132 drafts touches `hooks/chat-modes/` [V, `gh` file lists]. #4240 does touch `useChatActions.saved-normal.integration.test.tsx`, so put the new tests in a new file.
10. **CM-04 (3)** is a design note only (12b-C), with no code.
11. **Docs:**
    - the sync doc: Status, Summary ("still refused"), §3.6 and §4.1 (built), and §6 Q2;
    - the plan: decisions 23 and 37 status, and the Status table;
    - Env docs: none;
    - **OpenAPI:** the capture route gains a query parameter, so regenerate the fingerprint.

### 12b.3 Owner questions

**Q12b-1. How server-settled turns are published.**
- (a) Outbox only, as in the 12b.2 list (item 5).
- (b) The sync doc's §4.1 option B, which decision 37's wording follows: applied capture at admission and settlement, plus the outbox.
- **Recommend (a).**
  - `capture_applied_server_origin_write` runs the owner write inside the projection fence. It raises `SyncMaterializationPredecessorError` *before* the write when a conflict blocks the dataset (`Sync/v2/server_origin.py:362-479`, `_require_claims_publishable` :481-516 [V]). That blocks or slows the save, which breaks Q8.
  - The outbox already closes §4.1's two failure windows: a lost capture, and a save in the finalizer or a cancelled stream. The inline drain starts on the drainer's pool right after the last save (log §8, F2), so devices see the turn as soon as (b) would show it.
  - (a) is also the Wave 12 path, already tested end to end (`T/Sync/test_sync_v2_completion_outbox_end_to_end.py`).

**Q12b-2. Images in a server-settled turn under Sync.**
- (a) Publish the row as stored text; image bytes stay on the server.
- (b) Refuse an image input before admission (decision 37's option A wording, matching B10's 400).
- **Recommend (a).**
  - Decision 34 already chose this for completion-saved rows, and `message_sync_payload` publishes `content` only (`chat_payloads.py:48-63` [V]).
  - (b) is Sync failing a save (Q8).
  - Visible change: once the WebUI moves Sync owners to server-settled turns, image sends that get a 400 today on the client-managed route will start working, and devices will see the text without the image.
  - B10 stays as it is (out of scope); the plan records the inconsistency.

**Q12b-3. Character chats and saved-question Retry under Sync.**
- (a) Lift both capture refusals together with B1.
- (b) Keep them refused for now.
- **Recommend (a).**
  - The sync doc §3.6 says the character refusal "goes away with §4.1".
  - Known effect: devices receive a `character_id` they may not hold. This already happens with `POST /chats/` under Sync (scope, Risks).

### 12b.4 Lanes

12b lands before 12c (decision 37: after Wave 12 has run on dev by itself). 12b-A owns every edit to `chat.py`'s capture route, including 12b-B's flag, so the two lanes don't share a hunk.

**12b-A: native turns under Sync (M). Backend.**
- **Files:**
  - `core/Chat/completion_preparation.py` (B1, B2, B5, the found-chat record);
  - `core/Chat/history_context.py` (`accept_history` enqueue);
  - `core/DB_Management/chacha/message_store.py` (`appended_ids_out`);
  - `core/Chat/sync_outbox_arming.py` (docstring and parameter only);
  - `api/v1/endpoints/chat.py` (:3377-3382, :3415-3421, and the `include_saved_context_rows_support` parameter and flag);
  - the sync doc;
  - the OpenAPI fingerprint.
- **Red tests:**
  - **`T/Sync/test_sync_v2_server_settled_completion.py`** (new), streamed and not:
    - a Sync owner's native `/chat/completions` returns 200;
    - the input chain and the reply each get an outbox row in their own transaction;
    - the inline drain publishes the found chat, then the inputs, then the reply, in order;
    - a second device pulls and applies them.
  - Further cases in the same file:
    - existing-input Retry; Regenerate and Continue (reply only); Edit and send; tool-loop rows;
    - a provider failure after admission (the input is published by the next drain);
    - a settle replay publishes nothing twice;
    - a stale selection leaves no outbox row;
    - a blocked dataset: 200, rows pending, published after the conflict is resolved (Q8);
    - a failed profile lookup still arms;
    - an image input, per Q12b-2.
  - **The §2 item 3 regression:** the drain stamps no `sync_v2` metadata, so a later settle against the same admission still validates.
  - **`..._postgres_contract.py`:** the same under forced RLS.
  - **Inverted:**
    - `T/Chat_NEW/integration/test_history_selection_api.py:202`, `:779`, `:2021`;
    - `T/Sync/test_sync_v2_native_history_capture.py:407` (character capture now captured, with `supported: true`).
  - **Unchanged:** `T/Chat_NEW/integration/test_document_chat_turns.py:63` (documents stay refused).
  - **Extended:** `T/Sync/test_sync_v2_completion_outbox_end_to_end.py` gains a native case.
- **Check first [U]:**
  - B7's stream path;
  - whether `bind_legacy_assigned_dictionaries` at capture (`chat.py:3393-3399`) bumps the chat's version, which would make the row version drift from its Sync revision;
  - whether `native-history-character-send.ts` needs anything once capture stops refusing.

**12b-B: saved system rows in, error rows out (S–M).** Backend formatter and frontend.
- **Files:**
  - `core/Chat/chat_service.py` (`_format_selected_history_messages`);
  - `apps/packages/ui/src/hooks/chat-modes/normalChatMode.ts`;
  - the capture response type in `apps/packages/ui/src/services/` (the `native_completion_v1` shape; exact file [U]).
- **Red tests:**
  - **Backend unit,** next to the existing formatter tests:
    - an error envelope in a selection is not sent;
    - a saved system row is;
    - placeholder and tool rules are unchanged;
    - a selection whose only answer is an error row still sends its question.
  - **Vitest** (a new file): with the flag, history holding system or error rows builds `nativeCurrentInput`; without it, the turn stays client-settled.
- **Depends on** 12b-A's flag name, agreed up front: `saved_context_rows_supported`.

**12b-C: CM-04 (3) design note (S).** Docs only: `Docs/Design/2026-12-xx-cm04-sources-at-server-settlement.md`. It must cover:
- the field: allow-listed, with a shape for web sources, which have no `mediaId`;
- where it is written: the settlement closure (B5) and `completion_save_message`;
- its caps;
- lifting B18 and B19;
- D7 §6.4, which lists sources only for P8;
- Sync: sources are message metadata, which `message_sync_payload` doesn't publish, so devices don't get them (decision 34);
- privacy: source URLs.

Then the owner approves it before any work (decision 45).

### 12b.5 Risks

- **Every Sync owner's WebUI send moves to the new path at once** (the flag flips server-side). Mitigation: land only after Wave 12 has run on dev, as decision 37 says, and keep the e2e native case on both backends.
- **Drain classification:**
  - Native inputs and replies are `chat.message` creates in a found chat, so the existing rules apply: a message never goes ahead of its chat; `PARENT_NOT_PUBLISHED_CODE` rows are reopened once the chat's create is listed (`outbox.py:250-306`).
  - If the found-chat record runs after admission (B4 not fixed), the inputs get lower seqs than the chat. `_chats_before_their_messages` reorders only when the chat's create is in the same pass, so get B4 right.
- **Parents devices never had.** An input's parent may be a message saved before the profile. Its envelope names a parent the device lacks (sync doc §4.3, enrollment). This is the same as client-managed turns today.
- **Error rows dropped from the model context** can leave two user messages in a row. Whether every provider adapter accepts that is [U]. The unversioned path already does it (B13).
- **Saved system rows plus the current system prompt.** The server may send a composed system row from an earlier unversioned save and the current one. Check that this matches what the client-settled path sends today [U].
- **Lookup cost.** One bounded profile lookup per native turn: at most 2 s, on its own four-thread pool, the same as Wave 12. It is a Q8 "slows" exposure, accepted in Wave 12.

---

## Wave 12c: the other writers, and routing conversation updates (decision 33)

### 12c.1 Inventory: chat writers

| # | Writer | file:function (line) | Writes, scope, transaction, DB | Proposed change |
|---|---|---|---|---|
| C1 | `PATCH /chat/conversations/{id}` and the alias `/chats/conversations/{id}` | `api/v1/endpoints/chat.py:update_chat_conversation` (routes :2386, :2396; writes :2457 keyword branch, :2464 plain; clustering :2472) [V] | `state`, `topic_label`, `topic_label_source`, `topic_last_tagged_*`, `cluster_id`, `source`, `external_ref`. Version becomes expected + 1. Global or workspace (query parameters). Each write commits alone. The keyword branch is one transaction in `core/Notes/organization_capture.py:conversation_keyword_update` (:294, :395, `update_conversation` :417) [I]. Owner database. | Arm (global only). Enqueue a `chat.conversation` **update** in the write's transaction, per Q12c-1. Start the drain afterwards. |
| C2 | Clustering | `core/Chat/conversation_enrichment.py:cluster_conversations_for_user` (:240; transaction :285; `assign_cluster_to_conversations` :287) → `conversation_store.py:1686` [V] | `cluster_id`. Version + 1 on **every** chat of the owner, global and workspace, in bulk. Daemon thread (:384) [I]. | In the same transaction, enqueue an update for each **global** id passed. The arming lookup needs a synchronous variant for the thread. Drain after the pass. |
| C3 | Auto-tag | `conversation_enrichment.py:auto_tag_conversation` (:160; writes :208, :225) [I] | `topic_label`, `topic_label_source`, watermark. Reached from `character_chat.post_message_to_conversation` (:1383), whose route callers are Sync-gated [I]. The Workflows step (C10) may reach it [U]. | Same helper as C1, in each write's transaction. |
| C4 | Speech chat turn | `core/Streaming/speech_chat_service.py:run_speech_chat_turn` (:489; `get_or_create_conversation` :612; `add_message` :822 user, :830 assistant, :844 tool) [V]. Route `POST /api/v1/audio/chat` (`audio_streaming.py:audio_chat_turn` :960) [I] | May create a chat (global). An existing session can be a workspace chat. Each message commits alone. Owner database [I]. | Arm per call. Pass `sync_outbox=` to `get_or_create_conversation`, which already enqueues the create (`chat_helpers.py:526-531` [V]). Record a found chat. Put each `add_message` in a transaction with `enqueue_messages`. Skip workspace chats. Start the drain. |
| C5 | Voice WebSocket chat | `api/v1/endpoints/audio/audio_streaming.py:websocket_audio_chat_stream` (:1774); `_ensure_persistence_context` (:2225; chat :2257; settings :810); `_persist_turn`/`_persist_sync` (:2310/:2321; `add_message` :2322/:2330/:2344) [I] | As C4; one session, many turns. | Arm **once per session** in `_ensure_persistence_context`, so no turn waits on a lookup (Q8). Then as C4. |
| C6 | Chat workflows | `api/v1/endpoints/chat_workflows.py:_materialize_workflow_conversation` (:777; `add_conversation` :805, global; `add_message` :831; metadata :842); `POST /api/v1/chat-workflows/runs/{run_id}/continue-chat` (:869) [I] | Creates a chat and its messages, with no transaction. The rows' `client_id` is "web" or the header value (:802 [V]). | Set the rows' `client_id` to the owner (Q12c-7). Create and messages in one transaction, enqueue the chat and then the messages, start the drain. |
| C7 | Chat macros | `core/Chat_Macros/jobs.py:post_chat_macro_final_output` (:186; transaction :199; `add_message` :220; metadata :248) [I]; the row's `client_id` is `chat_macro:<id>` (:225 [V]) | Assistant row into an existing chat (global or workspace). Background job. The handle's `client_id` is the owner [I]. | Arm in the job. Enqueue the message, and the found chat, inside the existing transaction. Skip workspace runs. Start the drain. The payload already publishes the owner as `client_id` (`chat_payloads.py:62`). |
| C8 | Research hand-off | `core/Research/chat_handoff.py:deliver_research_chat_handoff` (:62; `add_message` :95; metadata :105); its database is built directly (:39 [V]) | Assistant row into an existing chat. No scope check, so possibly a workspace chat. Each write commits alone. Background job [I]. | One transaction with the enqueue. Skip workspace. Arm in the job. Start the drain. Whether the directly built `CharactersRAGDB(path, …)` works on a PostgreSQL deployment is [U]. |
| C9 | Legacy regenerate re-parent | `core/Chat/history_context.py:1149-1156`, `update_message(parent_message_id)` [V] | Only for a reply with **no** parent (`chat_service.py:3328` [V]). Version + 1. Its own transaction. | Q12c-4. Recommended: stays server-local. |
| C10 | Workflows `character_chat` step (**not in the scope**) | `Workflows/adapters/integration/messaging.py:run_character_chat_adapter` (:762) → `start_new_chat_session` → `character_conversation_factory.create_character_conversation` (transaction; `add_conversation`, greeting) and `character_chat.post_character_turn` (:1227; transaction; `lock_owned_global_conversation` :1239; `post_message_to_conversation` :1263; `_bump_conversation_metadata` :1174) [V/I] | A global chat, its greeting and its turns. No Sync. | Pass an arming **explicitly as a parameter**, not through the ContextVar, since `create_character_conversation` also serves the routed `POST /chats/`. Enqueue in those transactions. The `_bump_conversation_metadata` version bump changes no payload field and enqueues nothing. |
| C11 | Settings-only writes | `upsert_conversation_settings` (`conversation_store.py:351`) from share links (`chat.py:2723`, `:2887`), `PUT /chats/{id}/settings` (`character_chat_sessions.py:8494`/`:8612`) and voice settings (`audio_streaming.py:810`); message-metadata writes (`message_store.py:1404`) [I] | No `chat.conversation` payload field. They bump `version` and `last_modified`. | Not published. Known limit: row version drift (12c.6). |
| C12 | Data-subject erasure | `services/admin_data_subject_requests_service.py:_erase_chat_messages` (:490; raw DELETE :501-502) [I] | Hard-deletes messages; no tombstone. | Q12c-6. |
| C13 | Chatbooks and OpenWebUI import | `core/Chatbooks/chatbook_service.py` (:4557, :4743, :7269, :7177) [I] | Chats and messages, global. | None. This is enrollment (sync doc §4.3, scope). |
| C14 | Native forks | `api/v1/endpoints/native_forks.py` → `chacha/native_fork_store.py` [I] | | None. Outside Sync by design (`_sync_cannot_carry_conversation`, `conversation_store.py:98`). |
| C15 | Dead or test-only | `chat_history.save_chat_history_to_db_wrapper` (:45); `conversation_enrichment._update_conversation_with_retry` (:137); `character_chat.update_conversation_metadata` (:1063) and others [I] | | Not wired. Deleting them is optional cleanup. |

**`PUT /chats/{id}`** is the routed reference: `character_chat_sessions.py:update_chat_session` (:8285) [I].
- It calls `capture_server_origin_mutation(..., domain="chat.conversation", operation="upsert", payload=_conversation_sync_payload(projected))` (:8338-8345). The materializer then writes the row, so the version becomes the object revision and the `topic_*` bookkeeping fields are never written.
- `_chat_sync_http_error` maps Sync failures to 503.
- It is **not** reused for C1. See Q12c-1.

### 12c.2 Inventory: notes

| # | Writer | file:function (line) | Today | Proposed |
|---|---|---|---|---|
| N1 | Agent lessons apply | `core/Agent_Orchestration/agent_lessons_service.py:apply_proposal` (:118; `update_note` :182 with `expected_version`; `add_note` :195; proposal UPDATE and commit :202-212) [V]. Route `POST /api/v1/agent-lessons/proposals/{id}/apply` [I] | No Sync. The note and the proposal are separate commits. Owner database. | Q12c-3. Also make the apply idempotent: a stable note id from the proposal and its idempotency key. |
| N2 | MCP notes, Workflows notes adapter, Notes Studio, Chatbooks notes, `Notes_Tasks`, WebClipper, ingestion notes sink, chat knowledge save | see §0, point 1 [I, MCP V] | Routed through Notes Sync (`active_coordinator`, `capture_note_upsert`). | None, except the Workflows nested-path bug (Q12c-7). |
| N3 | Keyword link and unlink under Sync | `api/v1/endpoints/notes.py:link_note_to_keyword_endpoint` (:9079; `plan_relationship` :9110) and `unlink_note_from_keyword_endpoint` (:9147; :9175) [I] | Under Sync only a `notes.keyword_link` upsert or tombstone is recorded, and the note's version doesn't move (`organization_sync_store.apply_relationship` :1269 [I]). Outside Sync, `_relink_one_note_keyword` (:2068) → `advance_note_version` (:2090; `note_store.py:2916`) [I]. | Q12c-5. |
| N4 | The Sync apply path and the semantic index | `core/Sync/v2/materializers/notes.py:NotesMaterializer.project_product` (:278) → `chacha/note_store.py:upsert_note_from_sync` (:513). It calls `_mark_note_semantic_dirty` (:701) only when the title or content changed (:698-708). The version becomes the object revision [I]. | A same-text upsert moves the version but leaves the semantic record behind, so the note drops out of semantic results (Wave 14 log, "Synced metadata"). | Add the else-branch: `_mark_note_semantic_changed(..., content_version=object_revision)` (`note_store.py:258`, Wave 14 `9bf95d51de`) in the same transaction. No decision needed. |
| N5 | dev's `SyncNoteAlreadyExistsError` (`85357a118a`) | On dev: `Sync_Contracts/errors.py` (`error_code = "notes_note_already_exists"`), raised for create-only server note creates (routing key `notes_create_only`) at append or projection. The route answers 409 "Note ID already exists." [I, `git show`] | On dev since before Wave 12 landed. | 12c starts from dev. If note creates go through the outbox (Q12c-3 (a)), the drain maps that code, or `NoteAlreadyExistsError`, to `already_published` and drops the row: never retried, never failed. Note: drain envelopes carry no `notes_create_only` key, so the create-only check shouldn't fire on that path [U]. The mapping is the defensive half. |

### 12c.3 Proposed core change: an outbox update kind (if Q12c-1 is (a))

1. **Migration**, ChaChaNotes SQLite v93→v94 and PostgreSQL v99→v100.
   - Widen the CHECK to `kind IN ('create', 'update', 'tombstone')`. On SQLite that is a table rebuild; on PostgreSQL, drop and re-add the constraint.
   - The structure pins change.
   - v93/v99 are unreleased but will be on dev, so add a step; don't edit them in place.
2. **Store rules** (`chacha/sync_outbox_store.py`):
   - `enqueue(..., kind="update")`. The tombstone path keeps its payload argument.
   - An update over a pending create or update does nothing: the create publishes the row's current state.
   - A tombstone replaces a create or an update under a new seq.
   - An update over a pending tombstone does nothing.
   - `delete` and `record_attempt` accept `kind="update"`.
3. **Drain** (`Sync/v2/outbox.py`, `server_origin.py`):
   - `UnpublishedServerOriginObject` gains `update: bool`.
   - In `_publish_one_unpublished_object`, an update whose object has applied history (`head.apply_status == "applied"` and the head's cursor equals the state's):
     - `describe` builds the upsert from the stored row;
     - if its payload hash equals `head.payload_hash`, the outcome is `already_published`;
     - otherwise `_record_applied_object(..., base=state)` records revision + 1. Base support exists: `server_origin.py:1119`, `:1140` [V].
   - History that hasn't applied: `blocked` with `HISTORY_NOT_APPLIED_CODE`.
   - No history: `withheld`, the row is dropped (Q12c-2).
   - `_delete_settled` also loops over `update`.
   - The chat-create cascades (`_fail_chat_messages`, `_reopen_messages_of_listed_chats`, `_chats_before_their_messages`) stay keyed on `kind == "create"`.
4. **Notes builder** (needed only if Q12c-3 is (a)):
   - `Sync/v2/notes_payloads.py:note_sync_payload(row)`, moved from `notes.py:_note_payload_from_row` (:538 [I]) with an alias kept: `{title, content, conversation_id, message_id}`, the shape of `NotesNoteUpsertPayload`.
   - `_StoredRowReader._note` builds note creates and updates.
   - `_split_unpublishable` stops failing note creates (`_CREATE_UNSUPPORTED`, `outbox.py:107`, `:326-327` [V]).
   - The N5 mapping.
5. **Writer helpers** (`core/Chat/sync_outbox_arming.py`, or a sibling module):
   - `arm_owner_save` (async) and `arm_owner_save_blocking` (for threads and jobs), factored from `arm_completion_save`: the bounded lookup on its own pool, the tenant guard, the transient/permanent classification and the dataset check.
   - `SyncOutboxArming.enqueue_update(db, conn, domain, object_id)`.
   - `start_owner_drain(db, arming)`, generalized from `drain_after_completion_save`.
   - Jobs and the Workflows step pass the arming explicitly. Only request-scoped code uses the ContextVar.

### 12c.4 Owner questions

**Q12c-1. How conversation updates (C1–C3) reach Sync.**
- (a) An outbox `update` kind, as in 12c.3. Needs the v94/v100 migration.
- (b) Route through `capture_server_origin_mutation` as `PUT /chats/{id}` does. Decision 33 option C's wording. A blocked dataset, busy fence or outage returns 503 to the PATCH, and the materializer drops the `topic_*` fields.
- (c) A hybrid: route when Sync can take the write now, fall back to (a) otherwise.
- **Recommend (a).**
  - (b) breaks Q8: `_require_claims_publishable` and the predecessor check refuse before the write, and the fence wait can reach 10 s on PostgreSQL (log §8). That is acceptable for an interactive PUT, but for clustering it would put hundreds of fenced captures in a background pass.
  - (c) still takes the fence inline, and is (a) plus (b) in size.
  - (a) reuses Wave 12's drain, claims, backoff and escalation.
  - **Cost:** a migration, and the lost-update limit in 12c.6.
  - This refines decision 33's "routes".

**Q12c-2. An update of an object Sync never published.**
- (a) Drop it.
- (b) Publish the stored row as the object's first revision.
- **Recommend (a).** Clustering bumps every chat the owner has (C2). Under (b), the first pass after 12c would publish every chat that predates the profile, as an empty chat without its messages. That is enrollment (§4.3) by side effect.

**Q12c-3. Agent lessons (N1).**
- (a) Through the outbox: a note create, or an update, with the 12c.3 notes builder.
- (b) Through Notes Sync, like every other note writer (`active_coordinator` + `capture_note_upsert`). A blocked dataset then refuses the apply, as `POST /notes` does today.
- **Recommend (a), if Q12c-1 is (a).** It keeps Q8, and the update case can't go log-first without (b)'s refusal anyway.
- If Q12c-1 is (b), recommend (b) here too, and drop the notes builder from 12c.
- Either way, make the apply idempotent (N1).

**Q12c-4. The legacy regenerate re-parent (C9).**
- (a) Keep it server-local, and record it as an M1 limit.
- (b) For armed requests, skip the re-parent.
- (c) Refuse legacy regenerate under Sync.
- **Recommend (a).**
  - `chat.message` has no update in the v2 log: re-appending an id with a different hash is `message_hash_mismatch` (`Sync/v2/domain_adapters/chat.py:38-58` [V]).
  - The H4 `edit` lives in a separate service (`Sync/v2/chat_h4_continuity.py`, `api/v1/endpoints/sync_chat_h4.py` [V]), not in the envelope log.
  - It only fills a missing parent on a legacy reply.
  - After 12b, a WebUI regenerate on a server chat is native (`reuse_selected_history_admission`, no write) wherever the capture says `supported`. That part is [U] for the frontend.
  - (b) changes the server's history shape; (c) breaks Q8.

**Q12c-5. The link/unlink revision under Sync (N3).**
- (a) Add a `notes.note` upsert step (same text, revision + 1) to the link/unlink plan, only when the link set changes, mirroring Wave 14 outside Sync.
- (b) Leave it.
- **Recommend (a).** Under Sync the #3157 loss is still possible: an editor holding version v saves its keywords after a single-tag link without a 409, and its compound plan unlinks the new tag.
- **Land N4 first,** or every relinked note leaves semantic results.
- Whether the notes adapter accepts a same-hash upsert at a new revision is [U].

**Q12c-6. Data-subject erasure (C12).**
- (a) Enqueue an id-only tombstone for each erased message of a Sync owner, in the erasure's transaction.
- (b) Leave it.
- **Recommend (a).** Devices delete their copies, and #3198 tombstones carry no content.
- Note: content already in the append-only Sync log isn't erased by this. That is a separate retention question for the owner.

**Q12c-7. Bugs found on the way.**
- (a) Fix them in 12c:
  - chat workflows' row `client_id` (needed before C6 publishes);
  - the Workflows notes adapter's nested path;
  - agent lessons atomicity.
- (b) File issues.
- **Recommend (a).** Each one sits in a file a 12c lane already edits, and decision 33 says no follow-up issue is left behind.

### 12c.5 Lanes

**Order.**
- 12c-A (the contract) goes first, from 12b's head so that `sync_outbox_arming.py` doesn't conflict.
- Then 12c-B and 12c-C in parallel.
- 12c-D's N4 and N3 parts can start beside 12b, since they don't overlap. Its N1 part waits for 12c-A.

**12c-A: outbox core (M–L).**
- **Files:**
  - `core/DB_Management/chacha/sync_outbox_store.py`;
  - `chacha/migrations/sqlite_steps.py` and `postgres_steps.py`;
  - `ChaChaNotes_DB.py` (versions);
  - `core/Sync/v2/outbox.py` and `server_origin.py` (the update path in `publish_unpublished_server_origin_objects`);
  - `core/Sync/v2/notes_payloads.py` (new), with an alias import line in `notes.py`;
  - `core/Chat/sync_outbox_arming.py` (generic helpers);
  - Env docs, if a setting is added (none planned).
- **Red tests:**
  - **`T/DB_Management/test_chacha_migration_v94_sync_outbox_update.py`,** SQLite and PostgreSQL:
    - the upgrade keeps existing rows and their seqs;
    - an interrupted run rolls back;
    - RLS is still forced.
  - `T/DB_Management/test_chacha_structure_pins.py`.
  - **`T/ChaChaNotesDB/test_chacha_sync_outbox_store.py`:** the update rules (over a create, an update and a tombstone; a tombstone over an update).
  - **`T/Sync/test_sync_v2_outbox_updates.py`,** plus `_postgres_contract`:
    - an update publishes revision + 1 on an applied head;
    - an equal payload is dropped;
    - no history: dropped;
    - unapplied history: pending, with the backoff code;
    - a blocked dataset: pending, then published (Q8);
    - a lost outbox delete;
    - two drains;
    - a device upsert landing between the write and the drain (pins the limit);
    - a note create and a note update publish;
    - `notes_note_already_exists` is dropped.

**12c-B: conversation updates (M).**
- **Files:**
  - `api/v1/endpoints/chat.py` (`update_chat_conversation` only);
  - `core/Notes/organization_capture.py` (`conversation_keyword_update`);
  - `core/Chat/conversation_enrichment.py`;
  - `core/DB_Management/chacha/conversation_store.py` (only if `assign_cluster_to_conversations` must return the ids it updated);
  - the sync doc §4.2 and §4.5 (the re-parent, Q12c-4).
- **Check first [U]:** that `update_conversation` (no `conn=`, `conversation_store.py:1786` [V]) joins the caller's `db.transaction()` on PostgreSQL.
- **Red tests:** `T/Sync/test_sync_v2_conversation_update_outbox.py`, SQLite and PostgreSQL:
  - a PATCH under Sync leaves an update row, and a second device receives the upsert;
  - the keyword branch;
  - a blocked dataset: PATCH 200, published later;
  - a workspace chat: none;
  - no profile: none;
  - clustering enqueues global chats only, and a pass over chats that predate the profile publishes nothing (Q12c-2).
- **Unchanged:** the existing `T/Chat_NEW` PATCH tests.

**12c-C: other chat-turn writers (L).**
- **Files:**
  - `core/Streaming/speech_chat_service.py`;
  - `api/v1/endpoints/audio/audio_streaming.py`;
  - `api/v1/endpoints/chat_workflows.py` (and its deps, for `client_id`);
  - `core/Chat_Macros/jobs.py`;
  - `core/Research/chat_handoff.py`;
  - `core/Workflows/adapters/integration/messaging.py`;
  - `core/Character_Chat/modules/character_chat.py` (`post_character_turn`);
  - `core/Character_Chat/character_conversation_factory.py` (an explicit arming parameter).
- **Red tests:** `T/Sync/test_sync_v2_chat_writers_outbox.py`, one class per writer. Each writer:
  - enqueues in its own transaction;
  - skips workspace chats and owners without a profile;
  - is published by the drain in order;
  - never fails because of Sync.
  - PostgreSQL for C4 and C7.
- **The writers' existing suites still pass.**
- **The voice session:** one lookup per session.

**12c-D: notes (M).**
- **Files:**
  - `core/DB_Management/chacha/note_store.py` (N4);
  - `core/Sync/v2/materializers/notes.py` (if needed);
  - `api/v1/endpoints/notes.py` (link/unlink, Q12c-5; dev's `85357a118a` rewrote 453 lines of this file);
  - the Notes organization coordinator plan;
  - `core/Agent_Orchestration/agent_lessons_service.py` (N1);
  - `core/Workflows/adapters/knowledge/crud.py` (Q12c-7).
- **Red tests:**
  - `T/Sync/test_sync_v2_notes_semantic_apply.py`: a same-text synced upsert keeps the vectors and advances the version; a changed text re-embeds;
  - Sync cases in `T/Notes/test_note_relink_version_backends.py`;
  - `T/Sync/test_sync_v2_agent_lessons_outbox.py`;
  - an agent lessons apply retried after a lost proposal update makes no second note.

**OpenAPI.** Regenerate the fingerprint once per wave. 12c-B's PATCH description and 12b-A's capture parameter change it.

### 12c.6 Risks

- **Lost update with the update kind.**
  - While an update row is pending, a device's whole-object `chat.conversation` upsert can be projected over the row. The drain then finds row = head, publishes nothing, and the server's change is gone.
  - The window is the drain latency. A blocked dataset or an outage also stops device pushes, so the long windows are mostly the claimed owner, a lookup that failed, a crash, or a sweep interval.
  - Routing (Q12c-1 (b)) would turn this into a push conflict instead. Document it and pin it with a test.
- **Version drift.**
  - Settings-only writes (C11), the `topic_*` bookkeeping, and an update the drain drops as equal all move the row's `version` without a revision.
  - A later device upsert sets `version = object_revision` (`upsert_conversation_from_sync`), which can lower it. A WebUI holding the higher version then gets a 409 and reloads.
  - The same review note already exists for tombstones (sync doc §6).
- **Equality against a head a device wrote.**
  - The server's payload builder may serialize fields differently from a device, so `payload_hash` can differ even when nothing changed. That gives one extra revision per such chat.
  - It is also a whole-object upsert built from the stored row, the same as the routed PUT.
- **Clustering bursts.**
  - Hundreds of update rows in one transaction. They drain at `SYNC_V2_OUTBOX_DRAIN_BATCH` (200) per drain, and each drain holds the projection fence.
  - Device exchanges can wait up to their 2-second bound. Measure on PostgreSQL.
- **Drain classification and ordering.**
  - Update rows must never enter the create-only cascades. Those test `kind == "create"`, so lane A adds tests that keep it so.
  - An update blocked on its own unapplied history counts toward `SYNC_OUTBOX_WAITING_ON_HISTORY_CODES`, so it also triggers the exchange's 60-second backoff (`outbox_drainer.py:WAITING_ROW_BACKOFF_SEC`).
  - The 10-attempt and 1-hour escalation applies to update rows too.
  - An update enqueued while the object's create row is still pending folds into the create. If that create had in fact been published (its outbox delete lost), the update waits for the next one.
- **Background processes.**
  - Job workers (macros, research, workflows) start the lookup and drain pools in their own processes.
  - Whether those processes run the executor registry's shutdown is [U]. A non-daemon pool thread blocked on the fence could delay a worker's exit by up to the 10-second lock timeout.
- **ContextVar leakage.** C10 and the jobs take the arming as a parameter. Otherwise a routed `POST /chats/` running in the same context could enqueue rows. The drain would drop them, but it is noise.
- **Migrations.**
  - v94/v100 renumber any other in-flight ChaChaNotes migration. The historical catalog work in #4766 already uses v93/v99 for other changes (Wave 12 log §10), so the numbers follow whatever lands first.
  - Local databases migrated by an early Wave 12 build without `error_since` still fail (log §6).
- **Erasure tombstones** (Q12c-6) tell devices to delete. Content published earlier stays in the append-only log.

---

## Owner decisions (answered 2026-12-13)

The owner accepted every recommendation.

| Id | Decision | Question | Answer |
|---|---|---|---|
| Q12b-1 | 48 | Publish server-settled turns by the outbox only, or by applied capture plus the outbox? | Outbox only (Q8) |
| Q12b-2 | 49 | Images in server-settled turns under Sync | Publish as stored text (decision 34) |
| Q12b-3 | 50 | Lift the capture refusals for character chats and saved-question Retry | Yes |
| Q12c-1 | 51 | Conversation updates: outbox `update` kind (migration v94/v100), routing, or a hybrid | Outbox `update` kind |
| Q12c-2 | 52 | An update of an object never published | Drop it (not enrollment) |
| Q12c-3 | 53 | Agent lessons through the outbox or through Notes Sync | Outbox |
| Q12c-4 | 54 | The legacy regenerate re-parent | Server-local, documented |
| Q12c-5 | 55 | Link/unlink advances the note's revision under Sync | Yes, after the semantic fix |
| Q12c-6 | 56 | Erasure publishes id-only tombstones | Yes |
| Q12c-7 | 57 | Fix the three bugs found (workflows `client_id`, notes adapter path, agent lessons atomicity) in 12c | Yes |
