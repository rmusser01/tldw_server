# Keyword Publication Writer And Authority Ledger

Checkpoint: 2026-09-27, Task 1, TASK-12020.50.2. Worktree: `/Users/macbook-dev/.codex/worktrees/shared-workspace-dev-integration/tldw_server2`, branch `codex/shared-workspace-dev-integration`.

## Reading This Ledger

This is a bounded implementation handoff, not a claim that publication admission already exists. Task 1 changes only PostgreSQL error classification. Categories below specify **required future membership**: **owner** = fresh owning publication transaction; **join** = helper joining an explicitly admitted owner; **projection** = product admission after existing Sync authority; **lifecycle** = subject mutation/cascade sharing the graph; **isolated** = verified different data, not an excuse for live imports to bypass admission. An ordinary transaction, checkout, native connection, or savepoint is not an admitted join.

Source paths in the tables are relative to `tldw_Server_API/app/`; test paths are relative to `tldw_Server_API/tests/`. Line anchors identify the inspected checkpoint, not a permanent API. No full Sync/clustering certification, historical mirror backfill, route enablement, generic retry framework, or authority redesign is included.

Required searches executed:

```bash
rg -n '(_manage_link|link_.*_to_keyword|unlink_.*_from_keyword|add_keyword|merge_keywords|set_flashcard_tags|_sync_flashcard_keyword_links)\(' tldw_Server_API/app
rg -n '(INSERT INTO|DELETE FROM|UPDATE).*(note_keywords|conversation_keywords|collection_keywords|flashcard_keywords|chacha_keywords)' tldw_Server_API/app
rg -n 'with .*transaction|db_transaction\(' tldw_Server_API/app/core/Chatbooks/openwebui_folders.py tldw_Server_API/app/core/Notes_Graph/suggestion_local_mutations.py tldw_Server_API/app/core/WebClipper/service.py tldw_Server_API/app/api/v1/endpoints/notes.py tldw_Server_API/app/api/v1/endpoints/chat.py
```

These were supplemented by table references, generic/dynamic SQL, FK definitions, composed callers, and authority/binder call sites. Literal SQL searches alone miss the main writers. The method families below classify the direct-search hits, including aliases, examples, fake stores and non-keyword `_manage_link` uses; no participating hit remains deliberately unclassified. Arbitrary external SQL/maintenance and future callers are not certified by this inventory.

## Participating Product Writers

| Verified entrypoint | Membership and actual current behavior | Action for next implementer / existing tests |
| --- | --- | --- |
| `core/DB_Management/chacha/keyword_store.py`: `add_keyword:46`, `soft_delete_keyword:181`, `rename_keyword:208`, `merge_keywords:514`, collection add/update/delete `:748/:834/:867`; `ChaChaNotes_DB.py` generic add/update/delete `:32744/:32976/:33106` | Owner standalone; join when composed. Generic helpers use ordinary transactions and mapped tables. Keyword creation/restore currently clears `merged_into_sync_id`. Rename owns its lookup/update; merge locks keyword IDs in sorted order then migrates all four link tables and tombstones source. | Admission must precede identity/product locks. Retain sorted keyword-first **merge exception**, do not describe merge as subject-first. Apply approved merged-source rejection in later task, not here. `ChaChaNotesDB/test_chacha_keyword_store.py::test_keyword_store_rename_merge_and_link_helpers`, `::test_sync_merge_snapshot_is_read_only_unique_and_covers_all_sync_links`; `DB_Management/test_local_keyword_merge_survivor.py::test_four_membership_families_and_redirect_are_atomic`, `::test_opposite_merges_serialize_without_deadlock`, `::test_selected_owner_and_sqlite_device_labels`. |
| `ChaChaNotes_DB.py::_manage_link:34538`; `keyword_store.py` conversation `:903/:907`, collection `:983/:987/:991`, note `:1043/:1046`; `chacha/note_store.py` note aliases `:2696/:2699/:2702` | Owner/join for keyword relationships. PG `_require_selected_owner_row:32710` locks/checks parent before keyword; generic link SQL and legacy `sync_log` append are inside ordinary transaction. | Guard above first parent lock, not after link SQL. Preserve owner/RLS predicates and legacy changelog; it is not a Sync v2 authority envelope. Existing merge/survivor and keyword-store tests cover aliases/links. `_manage_link` calls for `link_note_to_moodboard:34108` / unlink `:34234` are **isolated relationship family**, not keyword writers; their note lifecycle overlap remains relevant below. |
| `ChaChaNotes_DB.py::set_flashcard_tags:38122`, `_sync_flashcard_keyword_links:38148`, `_flashcard_owned_keyword_id:38182`, `update_flashcard:37958` | Owner/join. Setter reads card before diff; update can mutate card before helper. Direct inserts/deletes of `flashcard_keywords`, PG `chacha_keywords` insert/restore/redirect clearing, and `tags_json` mirror are one logical writer family. | Owner before card lookup/update; resolve survivors before diff and mirror canonical identities/names atomically. `DB_Management/test_flashcard_tag_rows_backends.py::test_http_tag_replacement_updates_links_and_json_mirror`, `::test_tag_mutation_remains_owned_by_outer_transaction`, `::test_tag_setter_rejects_missing_or_deleted_card`. |
| `api/v1/endpoints/flashcards.py`: create `:1058`, bulk create `:1125`, set tags `:1437`, text/JSON/APKG imports `:1696/:1847/:1971` | Owner callers. Core `add_flashcard:36145` / `add_flashcards_bulk:36257` currently store `tags_json` only; HTTP calls setter separately, sometimes catching per-card/tag errors. | Tag-writing compound creation needs owner before deck/card mutation, helpers join it. Do not label import isolated. Existing `test_http_create_with_tags_populates_actual_keyword_links`, `test_http_patch_replaces_existing_keyword_links` in the same flashcard regression file. |
| `core/MCP_unified/modules/implementations/flashcards_module.py::_set_tags_sync:788`, `_create_card_sync:609`, `_create_cards_bulk_sync:646`; `core/StudyPacks/generation_service.py::_persist_generated_cards:259`; `ChaChaNotes_DB.py::convert_quiz_remediation_questions:42456`; `api/v1/endpoints/study_suggestions.py` bulk creation call `:380` | Owner/join for tag payloads. MCP create, StudyPacks, quiz remediation and study suggestions can create cards carrying `tags_json` without calling the relationship setter. StudyPacks/quiz remediation already have outer ordinary transactions before deck/card writes. | Concrete mirror-bypass risk for later writer coverage, **not fixed/certified here**. Decide authoritative tag behavior under approved scope before adding admission after these outer transactions. `core/MCP_unified/tests/test_flashcards_module.py` contains a setter fake, not proof these real create paths populate links. |
| `api/v1/endpoints/notes.py`: `_get_or_create_keyword_row:1678`, `_sync_note_keywords:1699`, `_sync_collection_keywords:1848`; create note `:2070`, import notes `:2934`, update/patch `:5994/:6263`, bulk create `:6759`, collection create/update `:3385/:3528`, create/merge keyword `:7047/:7343`, collection link/unlink `:3816/:3878`, conversation link/unlink `:4072/:4135`, note link/unlink `:7518/:7582` | Owner local, projection on active Sync path. Replacement helpers compute removals before separate writes and may swallow tag errors; note/import loops can publish after note creation. | Establish replacement boundary before fresh relationship read; preserve documented partial note-save behavior but do not turn strict publication failure into false success. Active Sync plans/captures before product projection. `Notes/test_notes_organization_sync_surfaces.py` active authority tests below; keyword-store/merge tests exercise backing stores. |
| `api/v1/endpoints/chat.py::_replace_conversation_keywords:6422`, `update_chat_conversation:7182`, `save_chat_knowledge:6749` | Owner local / projection active Sync. Knowledge save has outer `db_transaction:6848` before note and keyword writes. Conversation patch changes metadata before replacement; some errors are caught inside outer transaction. | Acquire at owning entry, not first late keyword helper. Nested strict failure must poison owner success; do not upgrade this existing ordinary transaction. `Notes/test_notes_organization_sync_surfaces.py::test_conversation_patch_preflights_sync_before_product_update`, `::test_knowledge_save_captures_note_and_tags_before_product_projection`. |
| `core/Chat/conversation_enrichment.py::_replace_conversation_keywords:140`, `_publish_local_workspace_tags:247`, `auto_tag_conversation:301`, independent background `chacha_operation` calls `:477/:503` | Owner local workspace / projection active Sync. Unpublished transaction `:267` fences workspace and conversation before touching keywords: real subject-to-keyword edge opposed to merge. `auto_tag_conversation` detects borrowing but still has preflight reads. | **Preserve unpublished code.** Admission before parent/conversation locks; close owned preflight snapshot before compute, reject borrowing before reads, keep optional clustering postcommit. `DB_Management/test_workspace_auto_tagging.py::test_workspace_tagging_and_keyword_merge_finish_without_deadlock` is the preserved failing gate; also `::test_workspace_tagging_does_not_settle_borrowed_transaction`, `::test_workspace_tagging_compute_precedes_parent_and_conversation_locks`. |
| `core/Chatbooks/openwebui_folders.py::mirror_openwebui_folder_for_conversation:72`, `_get_or_create_keyword_id:478`, `_mirror_openwebui_folder_with_sync:159`; `core/Chatbooks/chatbook_service.py::import_openwebui_db:4635` call `:4838` | Owner local / projection active Sync. Local flow upserts collection hierarchy then keyword and collection/conversation links, with no single outer transaction. Imports target a live product DB. | Owner before collection hierarchy mutation; helpers join. Keep Sync capture ahead of product guard. `Chatbooks/test_openwebui_folder_mirroring.py::test_mirror_openwebui_folder_creates_namespace_path_and_links_conversation`, `::test_mirror_openwebui_folder_reuses_keyword_across_chats_in_same_folder`; Sync-surface append-failure test below. |
| `core/WebClipper/service.py::WebClipperService.save_clip:99`, `_sync_keywords:829`, `_sync_note_folder:874` | Owner local / projection active Sync. Canonical note/sidecar transaction `:192` closes before keyword synchronization `:272`; folder transaction is separate. Keyword loop catches errors. | Replacement needs fresh owner (or explicit admitted outer supplied by compound caller), not retroactive admission to canonical note transaction. Do not broaden clip atomicity contract in Task 1. `Notes_NEW/unit/test_web_clipper_service.py::test_save_clip_rechecks_clipper_document_inside_transaction`, `::test_save_clip_resyncs_existing_workspace_note_and_keywords`. |
| `core/MCP_unified/modules/implementations/notes_module.py::_tags_add_sync:2044`, `_tags_remove_sync:2076`, `_tags_set_sync:2106`, `_ensure_keyword:2238`, `_apply_tags:2248`, create/update `:1919/:1965`; `core/Notes/Notes_Library.py` note keyword link/unlink `:398/:400/:426/:428`, keyword create/add `:462/:464` | Owner local / projection active Sync. Library aliases delegate; tag-set computes removals and loops over helpers, not an admitted batch. | Same owner-before-read rule as REST; preserve active coordinator rather than treating wrappers as bypasses. `Notes/test_notes_organization_sync_surfaces.py::test_mcp_note_create_and_tag_set_use_active_sync_authority`, `::test_notes_interop_keyword_create_wrappers_use_active_sync`, `::test_notes_interop_keyword_link_wrappers_use_active_sync`, `::test_notes_interop_keyword_delete_uses_active_sync`. |

## Direct SQL, Cascades And Lifecycle

The literal SQL search also hits graph invalidation trigger DDL (`ChaChaNotes_DB.py:11618/:17661`), not standalone keyword publication. Dynamic `_manage_link`, generic keyword restore/delete, `keyword_store._merge_keyword_links_for_table:298`, and organization materialization below are real DML missed by that search. PostgreSQL maps SQLite `keywords` to `chacha_keywords` (`_map_table_for_backend:26010`). Policy definitions in `backends/pg_rls_policies.py` are schema, not runtime writers.

FK definitions at `ChaChaNotes_DB.py:1393/:1401/:1409/:1873` cascade deletion of conversation, collection, note, flashcard or keyword parents into respective link tables (some also cascade updates). Hard deletes therefore participate even without literal link SQL. No current public hard-keyword purge DML was found; external purge/DDL requires separately coordinated/drained maintenance, not an invented exemption.

| Lifecycle entrypoint | Required boundary / tests |
| --- | --- |
| `chacha/conversation_store.py::upsert_conversation_from_sync:518`, `tombstone_conversation_from_sync:627`, `update_conversation:1025`, `soft_delete_conversation:1253`, `restore_conversation:1323`, `hard_delete_conversation:1412` | Lifecycle or projection; owner before subject availability/scope mutation and child cleanup. `ChaChaNotesDB/test_chacha_conversation_store.py::test_conversation_store_sync_helpers_upsert_and_tombstone_include_deleted`, `::test_conversation_store_roundtrip_preserves_scope_and_settings`. |
| `chacha/note_store.py::upsert_note_from_sync:170`, `tombstone_note_from_sync:416`, `update_note:2094`, `soft_delete_note:2223`, `delete_note:2286`, `restore_note:2331`; `_advance_studio_lifecycle:1049` | Lifecycle/projection: owning entry must take the early authority-table fence below before admission or any note access/lock, then compose studio lifecycle and suggestion invalidation. Ordinary borrowed callers reject/separate; no late upgrade. `ChaChaNotesDB/test_note_studio_db.py::test_sync_note_tombstone_and_restore_advance_studio_lifecycle` is existing lifecycle evidence, not binder-concurrency coverage. |
| `ChaChaNotes_DB.py::delete_workspace:27874`, `hard_delete_workspace:27941` | Lifecycle owner before workspace claim/child scan. Soft delete claims parent before children; hard delete currently deletes child conversations before final workspace transaction, so there is **not** already one admitted atomic cascade. `Workspaces/test_workspaces_api.py::test_pre_admitted_content_writer_waits_for_deletion_outcome`, `::test_workspace_chat_metadata_waits_for_deletion_outcome`, `::test_workspace_chat_restore_rejects_deleted_parent_without_side_effects`; preserved workspace tagging commit/rollback tests. |
| `chacha/message_store.py::update_message:1290`, `soft_delete_message:1434`; `chat.py::_persist_with_transaction:3206` | Lifecycle/history dependency for tagging snapshots, not direct keyword DML. Existing message owner checks may lock message before conversation; do not promise universal subject ordering. `Workspaces/test_workspaces_api.py::test_message_edit_waits_for_workspace_deletion`. |
| `ChaChaNotes_DB.py::soft_delete_flashcard:38036`, `soft_delete_deck_by_id:39375`; collection soft delete above | Lifecycle: visibility/deletion plus FK effects must share publication admission; do not cover only setter. Existing tag missing/deleted-card regression and merge four-family atomicity tests. |

## Sync Projection And Lock Order

`core/Sync/v2/notes_organization_coordinator.py::capture:151` plans/captures authority before product work. `server_origin_batch.py::_materialize_group:700` uses `SyncV2Store.materialization_guard` (`store.py:120`), backed by `SyncDatabase.materialization_transaction` (`Sync_DB.py:2578`): sorted dataset row locks, then materialization sentinel, then projection. Replay uses the same guard (`replay.py:252`). Existing Sync sentinel timeout is ten seconds; it is not the new product admission budget.

`core/DB_Management/chacha/organization_sync_store.py::apply_resource:645` enters ordinary product transaction `:664`, can lock existing identity before callback, then identity serialization/dynamic insert/update. `apply_relationship:1267` enters transaction `:1289`, currently can lock keyword before subject and relationship, with `before` callback only at `:1380`. It uses direct `insert_link:818` / deletes, not `_manage_link`. **Projection membership must start before these product locks**, after Sync authority; callback placement alone is not sufficient. Notes/chat Sync subject upsert/tombstone methods also change participating availability and must join. Materializer (`core/Sync/v2/materializers/notes_organization.py::NotesOrganizationMaterializer.apply:135`) commits product SQL before apply status/object-state recording; preserve failure rollback before retryable status and immutable accepted envelopes.

Required future order: existing Sync or graph authority -> publication admission -> ordinary subject/keyword/link locks; sorted keyword-first bulk locks are the explicit merge exception. Never append Sync envelopes while holding product admission. Stable namespace is `tldw:chacha:keyword-publication`; five-second PG admission budget preserves stricter caller deadlines. Existing raw/native/unadmitted transactions reject before reads/writes without settling pending work. SQLite `client_id` remains a device label, not an owner.

Existing tests (inventory only unless listed in Task 1 report):

- `Sync/test_sync_v2_notes_organization_postgres_contract.py::test_postgres_materialization_transaction_locks_dataset_before_projection_sentinel`, `::test_materialization_transaction_locks_each_dataset_once`, `::test_projection_apply_methods_use_one_transaction_and_snapshot_all_domains`, `::test_postgres_materializer_commits_product_sql_before_sync_apply_state`, `::test_postgres_materializer_product_failure_rolls_back_before_retryable_status`.
- `Sync/test_sync_v2_notes_organization_materializer.py::test_keyword_exact_replay_executes_guard_without_finalizing_acceptance`, `::test_each_domain_rolls_back_product_failure_and_records_retryable_apply_error`, `::test_resource_tombstones_preserve_relationships_source_rows_and_child_parent_pointers`.
- `Notes/test_notes_organization_sync_surfaces.py::test_conversation_keyword_replace_uses_active_sync_authority`, `::test_auto_tag_preflights_sync_before_conversation_update`, `::test_web_clipper_save_captures_note_keywords_and_folder`, `::test_openwebui_folder_import_uses_active_sync_authority`, `::test_openwebui_folder_import_append_failure_writes_no_product_state`, `::test_chatbook_note_import_uses_active_sync_authority`. This unpublished test file is untouched.

### Task 5 Projection Checkpoint

- Core Note upsert and held/unheld tombstones now own publication before
  querying product rows. A paired Note/provenance group has one owner for both
  writes; its Note helpers verify and join that same generation. Existing Sync
  guards remain outside product publication. A confirmed product commit with
  checkout cleanup failure still advances the Sync checkpoint; a product
  rollback does not. Replaying an already applied pair does not open a
  product publication.
- A top-level projection must settle its own product transaction. Server-origin
  capture refuses a live publication on its projection DB before taking Sync
  authority; Sync materializers also refuse an already-admitted product owner.
  This avoids marking an envelope applied while its product work can still
  roll back. Admitted joins remain available to internal product delegates.
- Ordinary borrowed Note projection connections fail before product work and
  retain the caller's pending writes. The same rule does not authorize or
  migrate local Notes Tasks, WebClipper, or graph-suggestion outer transactions.
- Global auto-tagging still uses the personal Notes organization coordinator.
  Workspace capture uses an explicitly provisioned owner/Workspace dataset
  ([proposed ADR-320](../ADR/320-workspace-tag-capture.md)). A durable group
  records the native conversation witness, missing keyword parents and link
  changes in dependency order. Chat projection only verifies the locked native
  parent; each link rechecks the incarnation and versions before mutation.
  The worker compares actual and desired identities before advancing the
  watermark. No client enrollment, personal fallback or route activation.
- Typed merge conflict classification requires a persisted product redirect.
  The current canonical merge planner submits a plain source tombstone with a
  trusted relationship-set precondition. Local integer receipt IDs do not
  supply a portable redirect; neither stored envelopes nor legacy merge
  receipts are rewritten.

## Graph Authority And Binders

### Reservation Versus Local Acceptance

`chacha/note_graph_suggestion_store.py::_require_dataset_scope:272` takes PG `note_task_scope_authority` **SHARE** (`:278`) for legacy local graph scope before suggestion/note/keyword locks. Local authority is absence of a canonical binding, not a fake legacy authority row. `_with_dataset_scope:259` owns and closes its transaction when called standalone.

`reserve_canonical_scope:344` uses an ordinary transaction and PG **SHARE ROW EXCLUSIVE** (`:352`), checks owner binding, then inserts canonical reservation with all graph-bound flags false (`:362`). `core/Sync/v2/service.py::prepare_notes_suggestion_authority:2472` validates real personal canonical owner/dataset and calls reservation `:2492`; callers include profile bootstrap/binding and organization/link bootstrappers. Reservation can currently join caller-owned transaction; it is not publication admission.

`Notes_Graph/suggestion_decisions.py::accept:177` uses claim/renew/finalize fences; `_before:78` supplies `guard_acceptance_in_transaction`. `_accept_local_tag:465` passes a membership callback that checks fence then locks/resolves keyword survivor. `LocalSuggestionMutations.create_keyword:72` / `link_keyword:105` open ordinary transactions and invoke the callback before resource/relationship application. The PG relationship store may invoke it again after product locks. `_require_acceptance_fence_locked:3141` first takes local authority SHARE (`:3152`), then suggestion and fingerprint note locks. `create_related_link:37` is not a keyword writer but shares this note/acceptance fence.

**Concrete placement hazard, raised to controller:** putting admission before the existing callback reverses authority -> admission; calling the entire callback before admission instead takes note locks too early. Next implementation needs an authority-only prefix on the fresh owning connection before admission, followed by acceptance/suggestion/fingerprint checks inside admission. Do not upgrade the ordinary transaction or add a late helper guard. This is an integration boundary to test, not evidence that authority schema must be redesigned.

`invalidate_for_note_change:4635`, composed after note mutation, intentionally avoids local SHARE after note lock (`:4651`) and only sets scope GUCs for local invalidation. It nevertheless reads `note_task_scope_authority` (`:4644`), acquiring implicit ACCESS SHARE. Avoiding explicit SHARE does **not** remove the binder inversion; the owning entry policy below is mandatory, not a late lock inside invalidation. `finalize_existing_acceptance:3459` reads exact keyword/link postconditions but locks suggestion/fingerprint notes and writes review state: it is not a safely owned read-only snapshot or keyword publication itself.

### Mandatory Lifecycle Authority Prefix

Verified concrete path: `core/DB_Management/chacha/note_store.py::update_note:2094` enters its own transaction at `:2198` when `conn is None`; `_execute` updates `notes` at `:2168`, replaces graph projection, and for changed title/content calls `invalidate_for_note_change:2190` on that same connection. Local REST `api/v1/endpoints/notes.py::update_note:5994` calls `db.update_note:6205` without a supplied connection; patch has the corresponding call `:6461`. `core/WebClipper/service.py::save_clip` instead opens its outer ordinary transaction at `:192` and supplies it to `db.update_note:228`. Thus both standalone lifecycle ownership and real composed caller ownership need placement; a guard added only to the inner helper is insufficient.

Established opposing lock edges, with a realizable but **not yet reproduced in this task** deadlock schedule:

1. Session A's content-changing note update holds a `notes` ROW EXCLUSIVE table lock (and changed row lock), then requests authority ACCESS SHARE during invalidation.
2. Session B's actual `TaskStore.bind_local_task_graph_to_dataset` enters `_prepare_postgres:3988`; `LOCK TABLE` at `:3999` lists authority first, then notes in ACCESS EXCLUSIVE mode. B can hold authority ACCESS EXCLUSIVE while waiting for A's notes table lock.
3. A waits for B's authority lock, B waits for A's notes lock. This is a concrete possible PostgreSQL lock cycle, not just a generic DDL warning. The analogous moodboard/studio binder lists authority then notes at `moodboard_sync_store.py:261` and requires the same lifecycle policy. Backend error-classification tests do not prove either cycle absent.

**Required later-task policy:** on the fresh PostgreSQL owning lifecycle transaction, acquire the approved `LOCK TABLE note_task_scope_authority IN SHARE MODE` authority-only prefix before publication advisory admission and before subject access/locks (including notes reads in that transaction). Hold it through owner commit/rollback. ACCESS SHARE is only the minimum binder-exclusion analysis: it would prevent a binder from acquiring authority ACCESS EXCLUSIVE and then waiting on notes already held by that owner. **Runtime implementation must use the approved early SHARE prefix for all publication, which also satisfies that minimum ACCESS SHARE exclusion; do not downgrade to ACCESS SHARE or perform a late upgrade for acceptance.** The table fence does not itself authorize legacy graph acceptance or replace its scope checks. Preserve existing Sync authority before this product entry. The late invalidation SELECT stays a lookup; it is not the admission/authorization point. Apply this entry rule to named lifecycle/projection owners above and sidecar compatibility compositions, not only keyword setters.

For `update_note(conn=...)` and ordinary nested `db.transaction` callers, reject unadmitted borrowing **before preflight reads or writes**, without committing, rolling back or adding authority locks to pending caller work. In particular, WebClipper must select its fresh authority-aware lifecycle owner at its outer entry before `_document_for_save` / `_fetch_note_row`, or separate that phase after the ordinary owner closes. An explicitly admitted join is valid only if its owner already acquired this prefix before product access. No savepoint, late table lock or depth check may turn an ordinary caller into that owner. Previously owned read-only snapshots may close safely before fresh entry, but an early lookup in a different transaction is not a retained fence.

**Required targeted two-session test in the later lifecycle/admission task:** use the existing PostgreSQL fixture and two independent product sessions, an actual title/content `NoteStore.update_note` that reaches invalidation, and the actual `TaskStore.bind_local_task_graph_to_dataset` (not a mock binder or only a manually locked authority table). Coordinate at the verified notes-update / binder lock points with barriers and inspect `pg_locks`/blockers. Cover lifecycle-first and binder-first schedules and owner commit/rollback. With the prefix, lifecycle-first must make the binder wait on authority **before** holding authority against lifecycle; binder-first must make lifecycle wait before touching notes. Both must settle without SQLSTATE 40P01, preserve note/version/invalidation and bind rekey/FORCE-RLS invariants, and honor bounded refusal/rollback where applicable. Include rejection of the supplied ordinary connection with pending work intact. Suggested new test: `Notes_NEW/integration/test_notes_tasks_postgres_compatibility.py::test_postgres_note_lifecycle_and_actual_task_bind_use_authority_first` (required future coverage, does not yet exist). For moodboard/studio, add equivalent actual-binder coverage if that composed lifecycle family is certified; TaskStore evidence alone is not sufficient.

This early-entry policy and test are prerequisites for claiming lifecycle/binder coordination complete. The source establishes the potential cycle; it does **not** establish that an authority schema redesign is unavoidable. If existing entry APIs cannot retain this prefix with their required caller ownership, stop and escalate those exact callers to controller rather than adopting a late upgrade or changing authority design in Task 1.

Evidence tests: `Notes_Graph/integration/test_suggestion_legacy_transition.py::test_pg_authority_lock_serializes_local_work_with_enrollment`, `::test_default_creation_reserves_only_real_canonical_authority`, `::test_reservation_preserves_existing_authority_and_caller_rollback`; `Notes_Graph/integration/test_suggestion_local_keyword_merge.py::test_inflight_local_tag_snapshot_survives_merge_before_publication`, `::test_pending_local_tag_follows_real_merge_at_acceptance`, `::test_prior_device_keyword_membership_and_finalizer_roll_back_together`.

### Task 4 Dev Reconciliation: Existing Notes And Composed Callers

- Task 6 migrated local Notes Graph tag decisions. Publication starts before
  resolving the keyword or locking the suggestion and note. The PostgreSQL
  authority prefix precedes admission, so repeated dataset checks use the
  same owner. A new keyword, when needed, its membership, the accepted
  suggestion and completed receipt settle together. The earlier lease claim
  remains durable and resumable; a product conflict releases it only after
  rollback. Active Sync and related-note-only decisions are unchanged.
- `NoteStore.bump_note_version` also writes the note before reading authority:
  `_mark_note_semantic_dirty` calls
  `NoteSemanticStore.resolve_enabled_dataset_for_local_mutation` if no dataset
  was supplied. Task 4 covers this existing-note write as well as
  `update_note`, both soft-delete forms, hard delete and restore. The standalone
  WikiLink rename save calls `update_note` without borrowing a transaction.
- Task 6 migrated local WebClipper capture, recapture, and inline enrichment.
  The publication starts before the authoritative clip and note reads. The
  note, clip document, and enabled semantic indexing outbox use the same
  checkout. Active Sync capture keeps its own authority. Keywords, folders,
  attachments, and workspace promotion remain post-commit effects; local
  enrichment cannot replace the capture budget, and a superseded capture
  cannot publish its old outcome. WikiLink's default save already uses the
  standalone entry.
- Task 6 migrated local OpenWebUI folder mirroring. One admitted checkout
  owns collection hierarchy resolution, the canonical folder keyword, and
  collection and conversation links. An admitted caller can join and roll
  back the entire mirror. The imported chat and its messages stay separate,
  and active Sync still plans and captures before product projection. The
  worker's source-reference read uses the owner-bound checkout and closes
  only a newly owned read, so a native retry finds and skips the same chat.
  Native PostgreSQL publication start normalizes driver errors for this
  optional mirror; the owner still rolls back a transaction that started.
- Task 6 migrated the local organization-only Notes PATCH caller. Entry now
  precedes the note lock and version check; tags, folders, and the version
  settle together. Separate note saves and canonical Sync capture retain
  their existing boundaries.
- Task 6 migrated local Notes Tasks checklist create, projected update/delete
  and REST status batches. The note, task record, projection, activity and
  reconciliation writes settle in one local publication. The scope preflight
  closes its owned read; standalone reconciliation checks authority before
  locking the note. Record-only edits keep ordinary transactions, MCP remains
  per item, and Sync capture is outside the product transaction.
- Task 6 migrated local Notes Studio regeneration. The publication starts
  before reading the note and its scoped Studio document; native row locks
  protect the note version and the sidecar snapshot in that order. The note,
  Studio document, and response snapshot use the same checkout. Active Sync
  replay and capture and local derived-note creation keep their own paths.
- Task 6 migrated local Notes provenance saves. One publication owns the
  receipt claim, note, independent provenance child, requested tag and folder
  replacement, and acknowledgment. Local sourced PUT/PATCH checks the parent
  version after a competing same-key receipt can be replayed. Message-link
  validation closes only its own standalone PostgreSQL read. Active Sync and
  unkeyed plain-note organization keep their existing boundaries.
- Task 6 migrated local bulk Notes creation with keywords. Each item owns
  one publication for its note, canonical keywords and links, any supplied
  folders, and the validated acknowledgment. A failed item rolls back without
  undoing successful siblings or blocking later items. Checklist reconciliation
  and Companion activity stay post-commit. Plain unkeyed items without tags,
  active Sync, and the separate literal-import path keep their existing boundaries.
- Task 6 migrated HTTP flashcard text import. One validated row owns deck
  creation and card insertion; tagged rows publish JSON and links through the
  card writer without a second setter. Cache deck IDs only after commit.
  Earlier rows survive a later database failure.
- Task 6 migrated HTTP JSON and JSONL flashcard imports to the same row
  writer. Existing workspace decks remain discoverable; the default deck is
  created only when a valid row needs it.
- Task 6 migrated APKG imports to the shared row writer. Deck creation, card,
  canonical tags and managed asset attachments commit together. The parser
  stages media before row publication; rollback leaves those assets unattached,
  available for retry or the existing stale-asset cleanup.
- Task 6 migrated Study Suggestions follow-up flashcards. Each candidate deck
  gets a fresh publication covering creation, generated cards, canonical topic
  and model tags, and link rows. A short batch or late insert failure rolls
  back instead of soft-deleting the deck. Only deck-name collisions retry.
  A known committed cleanup failure returns the deck ID. Subsequent generation
  link finalization remains separate and retains its own target cleanup.
- Task 6 migrated quiz remediation conversion. Quiz and attempt preflight reads
  are read-only. Publication covers active-conversion lookup, optional deck
  creation, deduplicated tagged cards and conversion history. The prepared
  response survives a known post-commit cleanup failure. A late insert fault
  rolls back the receipt, deck, card and new keyword on both engines.
- Task 6 migrated StudyPacks tagged generation and regeneration. Each deck-name
  attempt starts publication before deck creation; untagged packs still use an
  ordinary transaction. The preflight pack read is read-only. SQLite binds
  integer deletion flags for deck, pack, membership and citation inserts;
  PostgreSQL keeps booleans. Cards, canonical keyword links and tag JSON,
  memberships, citation summaries and prior-pack supersession share one commit.
  Returned tags reflect stored canonical names. A known committed cleanup
  failure returns the prepared result rather than inviting a duplicate retry.
- Task 6 migrated MCP `flashcards.tags.set`. The workspace check, card
  version, ordered JSON mirror, canonical links and acknowledgment share
  one publication. Return the stored order and survivor names, not input
  aliases.
- Task 6 migrated MCP flashcard creation. Both tools check decks and
  prepare their results before commit. One tagged card admits the entire
  batch, including untagged siblings. Plain batches use ordinary transactions.
- Task 6 migrated local MCP `notes.tags.add`, `remove` and `set`. Each
  command reads the note and current membership, writes the canonical
  difference and prepares its response under one publication. Removal
  resolves merged aliases but never creates or restores a keyword.
  Active Sync keeps its own replacement and capture path.
- Task 6 migrated tagged local MCP `notes.create`. The compound note writer
  owns note creation, keyword resolution, links and the canonical tag response.
  Untagged creation and active Sync keep their existing paths.
- Task 6 migrated local conversation PATCH with keywords. The latest-message
  lookup closes only its own read. The versioned metadata edit, canonical
  membership replacement and response snapshot share one publication.
  Clustering follows commit. Active Sync capture remains separate.
- Task 6 migrated local chat knowledge save. Message and image preflight
  reads close only their own snapshots. One publication owns the snippet
  note, canonical tag links and optional card. A rejected link or a late
  card failure rolls back the save. Active Sync retains its separate capture.
- Task 6 migrated local Notes import. Each tagged create, copy or overwrite
  uses the compound note writer for the note and canonical links. An omitted
  keyword field preserves membership; an explicit empty list clears it.
  A compound conflict cannot retry as a plain copy. Companion activity
  uses the committed snapshot; active Sync retains its own authority.
- `NoteStore.add_note` also reaches the semantic authority read after its
  insert. It is not an existing-subject transition; certify creation and its
  standalone/borrowed owners together in Task 6. Sync lifecycle projection
  remains Task 5. No raw-transaction upgrade is implied by this handoff.

### Task / Moodboard / Studio Authority Writers

| Binder | Verified lock/write/savepoint order and caller | Handoff boundary / tests |
| --- | --- | --- |
| `chacha/task_store.py::bind_local_task_graph_to_dataset:3819` | `_prepare_postgres:3988` locks schema-version row FOR UPDATE, then ACCESS EXCLUSIVE on authority, notes, tasks, projections, events, event-read state, reconciliation and drift tables (`:3999`); temporarily removes FORCE RLS after verification; authority row FOR UPDATE (`:4031`), authority insert/update (`:4098/:4106/:4113`), six-table rekey/cascades. `_execute_bind:4161` uses SAVEPOINT `bind_local_task_graph`, rollback-to/release and FORCE verification on failure, release on success. Optional supplied connection preserves caller ownership. `SyncV2Service._activate_notes_task_sync:3614` takes Sync retention-domain guard then binds `:3643` in its owning product transaction, before activation/bootstrap. | Schema coordination, **not** an ordinary admitted keyword helper. Keep current authority-first activation phase separate from runtime publication. `ChaChaNotesDB/test_note_task_sync_postgres_tenancy.py::test_postgres_bind_caught_collision_restores_force_in_caller_transaction`, `::test_postgres_bind_caught_hash_failure_rolls_back_rekey_and_restores_force`, `::test_postgres_bind_local_task_graph_rekeys_complete_six_table_scope`. |
| `chacha/moodboard_sync_store.py::bind_local_moodboard_graph_to_dataset:651`, `bind_local_studio_graph_to_dataset:731` -> `_bind_graph:200` | Schema-version row lock, ACCESS EXCLUSIVE on `note_task_scope_authority`, `notes`, `moodboards`, `moodboard_notes`, `note_studio_documents` (`:261`), temporary FORCE RLS changes, authority row FOR UPDATE (`:288`), insert all graph flags (`:347`) or update selected flag (`:362`), rekey/hash validation. SAVEPOINT `bind_local_moodboard_studio_graph` (`:373`), rollback-to/release/verify (`:377/:378`), release success (`:381`). Supplied connection reused; otherwise ordinary owner transaction (`:386`). ChaCha delegates expose both; **no additional production caller found** for these two binders. | Share authority and note/studio lifecycle tables, although no keyword DML. Caller binder + later keyword/note publication inside the same ordinary transaction is **raw unadmitted composition**, not automatically safe. Preserve existing savepoints; no generic wrapper/retry/DDL inside runtime guard. `ChaChaNotesDB/test_notes_moodboard_studio_sync_postgres_tenancy.py::test_postgres_v61_moodboard_bind_failure_rolls_back_rekey_and_force_rls`, `::test_postgres_v61_binders_rekey_local_unbound_under_force_rls_without_dataset_guc`; migration-v61 `::test_every_new_binder_insert_supplies_all_graph_flags_explicitly`, `::test_empty_moodboard_and_studio_graph_binding_is_transactional_and_immutable`. |

`MoodboardSyncStore._resolve_graph_dataset:79` is a plain authority SELECT, no explicit graph lock/DDL/authority write. Note studio fetch/lifecycle composes this compatibility resolver with supplied connection, so implicit table locks still require the lifecycle prefix. `Notes_NEW/integration/test_notes_tasks_postgres_compatibility.py::test_postgres_compatibility_resolver_performs_no_graph_lock_or_ddl` instruments **TaskStore._read/_execute** (`:478`), not MoodboardSyncStore: it is analogous TaskStore evidence only, **not direct Moodboard coverage**. `::test_postgres_projected_update_serializes_before_same_target_bind` is also task compatibility evidence, not proof of the note invalidation cycle being fixed. Studio lifecycle test above covers studio behavior but not this resolver's lock absence or actual binder concurrency. Direct Moodboard compatibility/concurrency coverage was not established in this audit. Do not confuse lookup with an authority write, or absence of explicit locks with absence of table-lock conflicts.

**No unavoidable authority redesign demonstrated; a concrete lifecycle/binder coordination prerequisite is established.** The mandatory early prefix and actual-binder concurrency test above must be implemented/verified in the later task before certification; this is not harmless incidental DDL. No verified production flow requires binder plus keyword publication to succeed inside one pre-existing ordinary transaction. If that requirement emerges, reject/separate and ask controller for a separately approved entry contract. Runtime advisory admission alone does not certify ACCESS EXCLUSIVE migrations or FORCE RLS transitions. Task 1 delivers this policy, not a production fix or passing concurrency gate.

## Owned Reads Versus Unadmitted Composition

`ChaChaNotes_DB.py::execute_query:8234` with `read_only=True` owns a short PG backend transaction only when the driver is IDLE and DB/backend transaction depth is zero (`:8284`), then closes it. With existing caller work it does not commit/rollback that work. `_owned_database_call:489` and `chacha_operation` pin/check out a connection; neither grants publication admission.

| Verified read family | Consequence |
| --- | --- |
| `conversation_store.get_conversation_by_id:501`, `note_store.get_note_by_id:574`, workspace getter queries `ChaChaNotes_DB.py:27636/:27643`, `_generic_list_items:32940`, note keyword list/batch/count queries `note_store.py:2706/:2742/:2807` | Explicit read-only query path can close its own snapshot safely when fresh; do not reject later fresh publication merely because these reads occurred. Borrowed caller transaction remains borrowed. |
| `LocalSuggestionMutations.find_keyword_identity:89`; organization snapshot methods; `keyword_store.synchronized_merge_snapshot:346` / `synchronized_relationship_set_hash:486`; `TaskStore._with_scoped_read:106` | Standalone explicit owning read transactions close on exit. Supplied connection branch is a joined read, **not proof of admission**. `resolve_merge_survivor(for_update=True)` requires supplied connection but does not admit it. |
| `_get_generic_item_by_id:32875`, `_get_generic_item_by_unique_text:32900`; `message_store.get_latest_message_for_conversation:2100`, message counts `:2019/:2123`; graph compatibility resolver when no connection supplied | These, the other plain reads in `ChaChaNotes_DB.py` and `chacha/`, and the notes-database reads in Chatbooks, feedback, VN, visual identity, Buddy, voice, Sync and slide retrieval pass `read_only=True` (2026-12-22), so a finished PostgreSQL read leaves its connection idle. A raw `execute_query` without it, or a cursor or writing command, may still leave an implicit PG transaction. Do not call a new read fresh merely from its name. Close a genuinely owned complete preflight snapshot; never roll back caller work to manufacture admission. |
| Native/raw connection, ordinary `db.transaction`, binder optional connection, `chat.save_chat_knowledge`, StudyPacks/quiz remediation outer transactions | Unadmitted composition unless fresh owner was explicitly entered before work. Preserve pending work and reject at participating entry. A savepoint or nonzero depth is not permission to join. |

## Committed-Cleanup Consumer Handoff (2026-09-29)

Read-only search for `_keyword_publication(` across production finds only the
ChaCha wrapper and coordinator definitions: domain owners have not yet been
activated. Do not certify current broad exception consumers as already safe.
The later writer checkpoint must recognize
`KeywordPublicationCommittedCleanupError` before broad `CharactersRAGDBError`
handling, retain the confirmed durable result, surface the sanitized cleanup
diagnostic, and avoid replay or a false rollback/failure label.
Unconfirmed native settlement must likewise remain explicitly uncertain:
generic failure handling cannot claim verified rollback or blindly replay the
operation. Preserve the fixed uncertainty diagnostic and reconcile durable
state before any retry; this does not add a transaction-result API here.

Verified first consumer risk: `conversation_enrichment._publish_local_workspace_tags`
currently catches `CharactersRAGDBError` and returns `skipped("publication_failed")`
after its ordinary transaction. Once moved to the fresh publication owner this
would misreport confirmed committed-cleanup failure unless handled separately.
Keep the unpublished enrichment slice unchanged during SQLite mechanics work;
add real consumer-result/optional-postcommit tests in the parent writer stage.
Keyword-store wrappers, REST replacement helpers, WebClipper/OpenWebUI and MCP
owners above must preserve the subtype at their activated owner boundaries too.
Their current ordinary-transaction catches are not evidence of publication
handling. This is an explicit activation gate, not a new generic retry/result API.

## Task 6 Acceptance Audit

2026-12-13. This updates the historical inventory above. No ADR change:
ADR-319 and ADR-080 govern owner entry and checkout. Task 6 is **complete
locally**. Observations below distinguish new fault injection from prior
suite evidence. Do not treat an endpoint returning an error as rollback.

| Caller | Evidence and disposition |
|---|---|
| `flashcards.py:create_flashcard`, `create_flashcards_bulk` | **Verified.** Previously persisted cards after attachment failure and bumped new cards to version 2. Both routes now use one scope through attachment and response lookup; only the insert publishes tags. HTTP fault after the final attachment, independent rollback checks and retry passed on SQLite and restricted native PostgreSQL. |
| `flashcards.py:update_flashcard`, `update_flashcards_bulk` | **Verified.** Both routes call `_patch_flashcard` once per item. Tagged updates own publication; untagged updates own an ordinary transaction. Both include attachment reconciliation and final lookup. SQLite and restricted PostgreSQL passed faults after replacement and last-image detachment, successful retry, sibling isolation and acknowledgment after committed cleanup. |
| `notes.py:create_keyword_collection_endpoint`, `update_keyword_collection_endpoint` | **Verified.** Local collection writes use one publication through canonical link replacement and final readback. SQLite and restricted PostgreSQL rollback checks include late link/unlink faults, rename and reparent. Membership-only changes advance the version once; equivalent aliases preserve it. Empty lists clear membership; omitted keywords preserve it. Active Sync stays on its coordinator. |
| Previously migrated groups | Prior successful JUnit artifacts include `task6-graph-tag-regression-01`, `task6-openwebui-after-review-02`, `task6-webclip-after-review-01`, `task6-notes-organization-regression-02`, `task6-checklist-acceptance-04`, `task6-studio-atomic-final-03`, `task6-provenance-after-review-04`, `task6-bulk-notes-final-02`, `task6-study-final`, `quiz-green`, `suggest-all`, `apkg-import-green` and `apkg-import-asset`. These are checkpoint results, not a combined head rerun. |

Initial audit (2026-12-12): 24 SQLite tests passed in the local keyword merge and
OpenWebUI folder suites (12 PostgreSQL cases deselected). The temporary fault
probe called the real create handlers with tagged cards and a staged image,
raising CharactersRAGDBError at reconcile_flashcard_asset_refs. For collections,
it selected local mode and raised the same error at link_collection_to_keyword
on create and rename with inline keywords. Native probe timed out in
PostgreSQL schema initialization at 300 seconds, before caller execution.
The mixed rerun was interrupted after a fixture error.

Exit verification (2026-12-13, Python 3.12): the focused SQLite cross-caller
selection (`exit6-cross`) passed 50 cases. The SQLite/restricted PostgreSQL
matrix (`exit6-matrix`) passed 14 cases for HTTP flashcard create/PATCH,
Notes collection create/update, graph membership and receipts, and folder
link and outer rollback. All eight remaining native graph and folder cases
passed (`exit6-remaining`), completing the 12 native cases omitted above.
Five cases overlapped by JUnit class and name: 67 distinct passes including
15 native PostgreSQL cases. This was not a full repository rerun.

Repeated the inventory's method and literal-DML searches and checked dynamic
table references under ChaCha. The flashcard link DML belongs to the store;
generic links, semantic invalidation, migration/schema setup and Sync projection
remain distinct from new product composition. Rechecked clone note JSON,
Media/Prompt stores and Sync_Client example exclusions below. Local conversation
enrichment remains the explicit Task 7 boundary. WebClipper keyword and folder
updates remain separate postcommit effects, outside note/outbox settlement.
The exit scan found no unclassified Task 6 writer or new unadmitted fallback.
Task 5's subsequent Workspace capture follow-up is recorded above.

### Integration follow-up: linked Quick Notes

`core/DB_Management/chacha/research_quick_notes.py::update` is a composed
local caller of `update_note(conn=...)`. For a body edit, acquire publication
before the Workspace fence, check both versions, and finalize association
tags and the returned projection before commit. Read-only lookups cannot
leave an implicit PostgreSQL transaction for the next edit. Keep the
active Sync path on its existing guarded product mutation.
`test_linked_quick_note_edit_rolls_back_body_and_tags_together` injects a
failure after projection, retries the original version and tests admission
closure on both backends. See also `test_research_quick_note_editor.py` for
browser conflicts and checkpoint replay.

## Task 7 Local Workspace Tagging

2026-12-14. Supersedes the historical enrichment inventory and first-consumer
warning above. No new ADR: ADR-080 governs checkout lifetime and ADR-319
governs settlement. The worker retains its existing operation. A short deferred
SQLite read or read-only PostgreSQL repeatable-read transaction ends before
keyword extraction. Caller-owned work is rejected, not settled.

Local Workspace publication rechecks the checkout, acquires admission, locks
the visible parent and rejects closed native chat admission before locking
the conversation. Compare trusted owner, row identity (including immutable
incarnation), scope, history, version and manual source before writing.
SQLite client labels are not account credentials. Resolve all canonical IDs
before computing link differences. Manual watermark-only publication never
replaces links. A confirmed commit with checkout discard is not a rollback;
only durable automatic updates trigger optional clustering.

Active Sync never falls back to a local tag write for a rejected plan.
See Task 5 for the separate capture profile. Aggregate clustering and
cross-process contention are not certified by this caller migration.

## Task 9 Review Corrections

2026-12-14. These corrections supersede the affected Task 1 inventory and
the Task 6 exit scan. See [writer fencing](workspace-content-writer-fencing-2026-09-25.md)
for rollout and [the plan](../superpowers/plans/2026-09-27-keyword-publication-coordination.md)
for evidence. ADR-080 and ADR-319 still govern.

| Entry | Current local ownership and evidence |
| --- | --- |
| Chat history replacement | Owner before reading existing messages. Deletes, inserts and metadata share settlement; schedule auto-tagging afterwards. A forced post-update fault preserves the original version and messages. |
| Global automatic enrichment | Same local metadata, watermark and keyword unit as Workspace tagging without the Workspace parent lock. Failed survivor resolution rolls the unit back. Active Sync stays separate. |
| Saved note and clip optional tags | Fresh owner after note save, not part of the canonical write. Resolve desired sets to IDs before pruning. An empty initial clip needs no follow-up; an empty update clears links. |
| Local Notes, collection and conversation link endpoints | Resolve live owner-visible targets and merged IDs inside publication. Active Sync continues to require the original active identity. |
| MCP card update and HTTP tag PUT | Tagged MCP updates authorize inside admission and use the inspected workspace card version. HTTP tag readback belongs to the write unit, including rollback on read failure. |
| Native PostgreSQL controls | Ordinary dispatch reserves the checkout against admission through return. Verify the physical owner at entry and before commit. SQLite deletion tests require the competing operation itself to hit busy; PostgreSQL requires an observed blocker. |


## Proven Isolated Hits And Remaining Concerns

- `DB_Manager.add_keyword`, `media_db/runtime/keyword_access_ops.add_keyword`, `Prompts_DB.add_keyword` / `update_keywords_for_prompt`, `Prompt_Management/Prompts_Interop.add_keyword`, and `api/v1/endpoints/prompts.create_keyword` use separate Media/Prompt databases/tables. Sync_Client `__main__` keyword example is MediaDatabase; Notes_Library commented examples and Sync/Issues.md text are non-runtime. No publication membership for those hits.
- `core/MCP_unified/tests/test_notes_crud_tags.py` fake add/link/unlink and `test_flashcards_module.py` fake setter are test doubles, not live product writers.
- `Sharing/clone_service.py::_copy_notes:620` / `_decode_note_keywords:724` copies **workspace_notes.keywords_json**, not ChaCha keyword identity/link tables. Workspace-note CRUD is isolated from this keyword graph; live Chatbook/OpenWebUI note/conversation imports are not. `Workspaces/test_workspace_clone_target_lifecycle.py::test_workspace_clone_snapshot_does_not_mix_concurrent_collection_versions` covers the distinct clone snapshot.
- `chat.py::_persist_knowledge_qa_share_links:6609` transaction stores share metadata, not keyword DML. It does not authorize later keyword composition.
- Existing `DB_Management/test_local_keyword_merge_survivor.py::test_all_restore_writers_clear_redirect_before_later_delete` expects restoration behavior that later approved merged-identity rejection will deliberately change. Do not weaken/modify it in Task 1.
- Concrete later-task work: mandatory lifecycle authority-table prefix and actual-binder two-session test; graph acceptance authority-only prefix; early Sync projection entry; tag-payload/mirror bypasses named above; hard workspace delete outer boundary; ordinary callers currently composing before keyword helpers. No unrelated store refactor is proposed.
- Task 1 has no deliberately unclassified participating search hit. The verified `NoteStore.update_note -> invalidate_for_note_change` / actual task-binder cycle is an unresolved **production coordination prerequisite**, with policy and future test assigned above, not evidence of unavoidable redesign. Existing tests cited here are evidence locations, **not claimed passing** unless explicitly run in `task-1-report.md`. The preserved workspace deadlock gate also remains failing and blocks commit/push/certification.
