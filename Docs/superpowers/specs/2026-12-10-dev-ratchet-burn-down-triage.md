# Dev ratchet drift: triage (read-only, origin/dev dce61a70cb, 2026-12-10)

## How this was measured

No pytest and nothing materialised on disk. A scratch harness served git blobs as an in-memory
filesystem: it patched `pathlib.Path` and added an import finder for `tldw_Server_API.*` and
`Helper_Scripts.*`. Each ratchet's own measure function then ran against that tree. At origin/dev
it reproduces the log exactly: the same keys, counts and messages for all 21 failures.
Measurements were also taken at 16 first-parent checkpoints: FP 720 = #3680, the ADR-106 merge
that switched these steps off for dev PRs, then 630, 540, 450, 360, 270, 180, 90, 60, 45, 30, 15,
4, 3 and 2. Each offender was then pinned to the first-parent merges in its window that touch its
file. "FP n" = the n-th first-parent commit back from origin/dev.

**Every offender is post-ADR-106.** At FP 720 (#3680, 2026-11-28 09:01) all ceiling, pair and pin
ratchets passed against that commit's own baselines. Every PR named below merged into dev after
that point, so its CI ran with `github.base_ref == 'dev'` and these steps never ran on it.

## First question: pass/fail on the dev→main release PR

* **All 21 failing tests are base-independent.** Each compares HEAD's measurement with the
  baseline or pin committed at HEAD: `_ceilings.violations`, the layering and dbm `violations`,
  the keyword `KEYWORD_NORMALIZATION_BASELINE`, the scope `diff_against_baseline`, the env-docs
  baseline and ALLOWLIST, and the RAG pins. They fail the same way locally and on the release PR.
  None of them is local-only.
* **The base only feeds the separate `*_carry_a_new_reason` tests** (`_ceilings.reasonless_bumps`;
  for layering and dbm, `unreasoned_bumps`) and the backlog task-format ratchet. A local run uses
  base = origin/dev, so the merge base is HEAD and these tests are vacuous. That is why the log
  shows them green. On the release PR, `BACKLOG_TASK_FORMAT_BASE` = main's tip c786f6fdd8, which
  is also the merge base. The job checks out with `fetch-depth: 0`, so the merge base resolves.
  With the variable set, a failure to resolve would raise, not skip.
* **Result at the release base** (computed from the baselines at c786f6fdd8 vs dev):
  * Reason text: 0 violations in the 9 baselines that exist at main. There are 14 baselines in
    all; 5 did not exist at main (delegated_callers, endpoint_monkeypatch, env_read, owner_scope,
    unmoderated), so no reason check applies to them.
  * **Hidden release-only failure:** `test_raised_function_ceilings_carry_a_new_reason` fails the
    headroom rule ("a bump raises a ceiling to the code's size, never above") on 10 function_size
    entries. Each was raised since 0.1.47 and the code has since shrunk. In each case the ceiling
    is higher than the size measured on dev:
    `llm_providers:get_configured_providers` (664>648), `AuthNZ.migrations:get_authnz_migrations`
    (444>440), `Chat.history_context:build_context_and_messages` (805>795),
    `ACP_Sessions_DB._upgrade_schema` (336>324), `chacha.schema_bootstrap:_initialize_schema_postgres`
    (414>413), `PostGenerationVerifier.verify_and_maybe_fix` (417>412),
    `config:_build_and_log_configs` (1981>1913), `http_client:_afetch_aiohttp` (357>351),
    `_afetch_httpx` (428>422), `_fetch_httpx_response` (376>370). Fix: class (a), `--tighten`.
  * Backlog task-format ratchet: all 1,751 task files changed since main are canonical under dev's
    backlog-py, so it passes.
* **The other steps, and files the log did not run.** The log run covered all of `tests/lint`
  (v1-L2.sh EXTRA), so `test_route_auth_ratchet`, `test_rg_route_map_lint` and
  `test_auth_token_parsing_ratchet` passed there. Checked in memory against dev:
  * `tests/CI/test_rls_coverage_ratchet.py` passes: 475 owned tables, 134 policied, 0 newly
    uncovered, 0 newly covered, 0 stale baseline rows.
  * `tests/CI/test_test_quality_ratchet.py` passes: 6,174 files and 0 regressions. 156 baseline
    rows are now clean and 18 could be lowered; this is optional and does not fail.
  * Fixture-free tests all pass: the require_admin, get_current_user, backend_detection and
    guardrail_sql_audit guardrails, `test_chacha_structure_pins` (22 of 24; the other 2 need
    fixtures), the license-first and frontend license-gate contracts, merge_queue
    rules/workflow/gate_workflows/frontend_required/single_gate/batch_plan/batch_guards/
    batch_workflows, and license_gate_batch.
  * **Not verifiable read-only.** These depend on fixtures, autouse fixtures, pytester or real
    git: `test_merge_queue_actions` and `test_merge_queue_batch_actions` (autouse fixtures make my
    harness fail them spuriously, and Helper_Scripts/ci had 79 commits since ADR-106), the
    outbound_* tests (inventory source paths all exist), `test_config_precedence_contract`,
    `test_chacha_split`, `test_rag_split` (manifest verification), `test_owner_isolation_skip_fails`,
    the runtime guards, and `test_websocket_route_auth_matrix`. For the matrix: #4395 added a
    terminals WebSocket route and also added its matrix rows. `tools/backlog-py/tests` has had no
    change since ADR-106. Recommend one local pytest pass over these, roughly seconds and no
    Postgres, before the release PR.
* **Adjacent blockers, not code ratchets but also in release-only lanes.** The rag-pipeline job
  (backend-required.yml:378-488) runs `test_rag_pipeline_types` (3 failures, same root cause as the
  RAG pin below, #4103), `test_post_verifier` (7), `test_knowledge_qa_live_regressions` (6) and
  `test_restricted_postgres_media_retrieval` (2). All of them fail in the same log, and all will
  block the release PR as well.

## Per ratchet

Classes: (a) baseline or pin edit the ratchet itself asks for; (b) fix the code; (c) candidate for a
reasoned entry, for ruling; (d) the test itself is at fault.

### 1. charactersragdb_delegated_callers: 13 offenders, all (b)
Fix: `db.<method>` → `db.<store>.<method>`. Growth is about 70 call sites. Landing PR in brackets.
* api/v1/endpoints/character_messages.py 33>31 [#4395]: get_message_images, append_message_image
* api/v1/endpoints/chat_workflows.py 5, new [#4395]: get_conversation_by_id ×2, add_conversation, add_message, add_message_metadata
* api/v1/endpoints/citations_verify.py 4, new [#4396]: get_note/conversation/message_by_id, get_messages_for_conversation
* core/Agent_Orchestration/agent_lessons_service.py 5, new [#4395]: get_note_by_id ×3, update_note, add_note
* core/Character_Chat/modules/character_memory_extraction.py 1, new [#4119]: add_persona_memory_entries
* core/Chatbooks/chatbook_service.py 53>37 [#4396]: get_conversation_by_id ×6, conversation_settings and message_metadata calls, plus 5 `hasattr`/`getattr` capability probes
* core/MCP_unified/tests/test_persona_visuals_module.py 23>18 [#4111, #4128]: visual-pack calls in an in-app test
* core/Notes/organization_capture.py 12>5 [#4132]: conversation/keyword link calls
* core/Persona/memory_integration.py 10>9 [#4057]: get_persona_memory_entry_by_id, set_persona_memory_archived
* core/Persona/visual_conversion_worker.py 5, new [#4392]; core/Persona/visual_service.py 36>34 [#4392]
* core/Sync/v2/chat_h4_continuity.py 14, new [#4396]; core/Sync/v2/materializers/notes_organization.py 3, new [#4132]

Size: 13 files, about 75 lines, low risk. Each touched module needs its tests (Chatbooks, Sync v2 H4,
Persona visuals and memory, Notes organization, character_messages, chat_workflows,
citations_verify, agent lessons). The chatbook capability probes need care: probe the store, not
the db.

### 2. charactersragdb_surface: 3 counts, (b)
* methods 299>294: class body 290→296. Six new methods: savepoint_transaction and
  lock_note_clipper_state [#3949]; create_quiz_with_questions and _insert_question_row [#4125];
  append_study_assistant_turn [#3902]; get_writing_sessions_by_ids [#4043]. About 200 lines in all.
  Fix: move at least 5 of them, ideally all 6, into their chacha stores.
* delegated_methods 303>298: ten new delegations [#3958, #3949, #4043 window FP 540..450, plus
  later]. conversation_store: get_conversation_settings_for_ids, count_conversations_grouped.
  message_store: get_recent_tagging_messages, get_recent_memory_messages. note_store:
  get_notes_by_ids, lock_note_studio_document. keyword_store: list_conversation_keyword_links_for_ids,
  count_conversation_keyword_links_for_ids. persona_state_store: accept_persona_visual_candidate,
  add_persona_memory_entries. Fix: delete at least 5, ideally all 10, and repoint their callers;
  this overlaps §1.
* private_member_reaches 300>294 [#4396]: native_chat_asset_store 9→14 and native_fork_store 9→11
  (persona fell by 1). All are `self._db._generate_uuid()` / `self._db._get_current_utc_timestamp_iso()`.
  Fix: `str(uuid4())` and a public UTC-ISO timestamp helper (check chacha/context.py for one), 7 one-line edits.

Size: about 8 files and 250 lines moved; medium risk (study/quiz, notes clipper, chat import/fork).

### 3. core_to_api_import_boundary: 1, (b)
* core.Agent_Client_Protocol.runner_client → api.v1.endpoints.agent_client_protocol
  (`get_or_create_session_event_bus`) [#4395]. Fix: move the session event-bus registry (the
  function and its dict) into core/Agent_Client_Protocol and have the endpoint import it from
  there. About 3 files and 30 lines. This also clears the same layering pair (§10).

### 4. db_management_logic_imports: 11, (b), two root causes
* **10 of 11 come from one line** [#4040]. core/AuthNZ/profile_user_write_guard.py imports
  `core.DB_Management.evaluation_ledger_schema`, which is 2.7 KB of SQL string constants, at module
  level. So every AuthNZ profile module that imports the guard (profile_version,
  postgres_/sqlite_profile_version_schema, profile_candidate_schema, profile_user_sync_boundary)
  "loads DB code". That turns the existing imports from UserDatabase_v2, Users_DB and
  user_profile_writes into cycle edges. Fix: move the three constants to a module that loads no DB
  code and that both layers may import, and repoint both importers. About 3 files and 15 lines, low
  risk. Check `rule()` before choosing where it goes: an AuthNZ home would add a
  DB_Management→AuthNZ layering statement.
* core.DB_Management.Collections_DB → core.Watchlists.template_store [#4124]. This is a
  function-level import at Collections_DB.py:3404. Fix: inject the template lister from the caller.
  About 2 files and 20 lines.

### 5. endpoint_monkeypatch: 36 growth (b) + 1 stale (a)
107 patch sites over their ceilings across about 45 test files. Each one changes from patching the
endpoint module to patching the collaborator's home module or using `dependency_overrides`. If the
endpoint does `from x import y`, it also needs a module-attribute lookup or an injected dependency.
Format: endpoint module, now/ceiling, test files, PR.
* admin_rbac 12/11: Services/test_admin_roles_permissions_service_backend_selection [#4426]
* agent_client_protocol 73/70: ACP/test_acp_transport_lifecycle +3 [#4234]
* characters_endpoint mp 4/0: test_character_exemplars_api +3, test_character_exemplar_search_backends +1 [#4127]
* chat_videos 1, new: test_video_tombstones_and_speculative_voice [#4396]
* connectors 10/9: test_connector_routes_write_lock_sqlite [#4415]
* embeddings_v5_production_enhanced 7/3: test_orchestrator_sse_lifecycle +5 [#3891]; token_arrays and sse_unified_flag 1 each (both fell)
* evaluations_embeddings_abtest 9/5: test_embeddings_abtest_definition +4 [#4268]
* evaluations_recipes 2, new: test_embedding_apply_audit [#4294], test_recipe_runs_api [#4286/#4288/#4289/#4292]
* evaluations_unified 26/18: test_rag_judge_outcomes +5 [#4247], test_ocr_scoring_contract +2 [#4254], test_evaluation_admission +1 [#4303]
* feedback 14/12: RAG/test_feedback_endpoint_sanitization +2 [#4280, #4281]
* flashcards 3/2: test_flashcard_export_pages [#3910]
* media/document_references mp 10/6, other 36/33: Media/test_document_references [#3928, #4223, #4257]
* media/ingest_jobs 4/3: test_media_ingest_job_dispositions [#4063]
* media/listing 6/2: test_media_listing_page_contract +4 [#4252]
* media/navigation 50/39: test_navigation_snapshots +9, test_media_navigation_db_error_contracts +2 [#4259, #3927]
* media_embeddings 20/17: VectorStores/test_existing_media_embedding_imports +2 [#3915], test_media_ux_contracts_adr143 +1 [#4406 and follow-ups]
* monitoring 10/9: test_topic_monitoring [#3913]
* notes 12/10: test_web_clipper_api +1 [#4029/#4086/#4315/#4320], test_sync_v2_server_origin_capture +1 [#3879/#4379]
* notifications 6/5: test_notification_snooze_transactions [#3908/#4212]
* paper_search 3/1: Research/test_doi_document_storage +2 [#4049]. The ceiling was drained to 1 earlier.
* persona 168/165: test_persona_visuals_api +3 [#4128/#4348/#4392]
* prompt_studio_evaluations 9/4: test_evaluation_persistence_api +5 [#3955]
* prompt_studio_optimization 16/15: test_optimizer_case_comparisons [#4381]
* prompts 9/5: test_prompt_export_files +4 [#3887]
* rag_unified 95/94: test_rag_doc_researcher_api +1 [#4239/#4249], test_rag_provider_credentials +1 [#4331]
* research 18/17: WebSearch/test_websearch_endpoint +1 [#4190]
* research_runs 1, new: test_research_run_io [#3886]
* setup 176/175: test_embedding_install_selections [#3971]
* storage 24/23 and storage_user_files 2, new: VN_Assets/test_portability_api [#3644/#3646]
* vector_stores_openai 60/50: test_vector_stores_chunk_methods_stubbed +5, test_vector_stores_api_unit +3 [#4436, our own TASK-13950.28 follow-up J], test_existing_media_embedding_imports +2 [#3915]
* vn_assets 9/5: test_portability_api +4 [#3644/#3646]
* vn_scripts 2, new: test_vn_scripts_api [#3871/#3872/#3876]
* voice_assistant 18/16: test_ws_integration +2 [#3993]
* watchlists 32/28: test_watchlist_reports_api +2 [#3944], test_starter_lists_api +1 [#4417], test_watchlists_ux_audit_contracts +1 [#4397/#4425]
* workspaces 3/1: test_scratch_diff_pty_worktree_horizon3 +2 [#4395]
* **(a)** audio/audio_presets: stale; no test patches it since #4093. Delete the entry.

Size: about 45 test files and 250-300 lines, plus a few endpoint lookup changes. Low to medium risk:
the edits are test-only, but every touched test file has to be run.

### 6. env_read: 13 offenders (11 (b), 2 partly (c)) + moved-key test (b)
Fix pattern: read through the typed section in core/config_sections, or the settings object that
owns the setting. Sections exist for jobs, watchlists, chat, auth and a few others. There is none
for workspaces, persona, voice, research, workflows, reminders, evaluations or sandbox, so some
fixes add one.
* media/file.py 2, new [#4406, #4424]: `os.getenv("JWT_SECRET_KEY")` and `os.getenv("SINGLE_USER_API_KEY")`
  are fallbacks after the auth settings in `_get_stream_token_secret`. These are also the 2
  failures in `test_moved_shared_keys_are_read_only_in_config_sections`. Fix: use config_sections.auth
  (its env-layer helper at auth.py:82), or drop the redundant fallbacks. About 5 lines. It is the
  signing-secret path, so cover it with the media streaming-token tests.
* persona.py 7>6 [#4392]: PERSONA_VISUAL_PORTABILITY_WORKER_ENABLED.
* research_runs.py 3>2 [#3886]: STREAM_QUEUE_MAXSIZE.
* voice_assistant.py 1, new [#3993]: VOICE_ASSISTANT_MAX_AUDIO_BYTES.
* workspaces.py 2, new [#4395]: WORKSPACE_PTY_ENABLED / TLDW_WORKSPACE_PTY_ENABLED.
* Workflows_DB.py 5>3 [#3882]: WORKFLOWS_ARTIFACT_GC_ENABLED, WORKFLOWS_ARTIFACT_RETENTION_DAYS.
* Evaluations/recipes/persona_dialogue_tree_robustness.py 1, new [#4288]: EVALUATIONS_PERSONA_DIALOGUE_MAX_WORK.
* Jobs/manager.py 125>124 and services/ingestion_sources_worker.py 3>2 [#4216]: both read
  JOBS_LEASE_MAX_SECONDS, so one Jobs-section field fixes both.
* Reminders/reminder_jobs.py 1, new [#4212]: REMINDERS_SCHEDULER_TZ.
* Sandbox/runtime_capabilities.py 4>3 [#3398]: TLDW_SANDBOX_FIRECRACKER_FAKE_EXEC. This is a fake-exec
  seam; consider GUARDED_TEST_SEAM_KEYS.
* Sandbox/service.py 27>25 [#3398]: DOCKER_HOST and DOCKER_CONTEXT in `_backend_host_identity`. **(c)**, see the ruling list.
* Workspaces/pty_terminal_manager.py 6, new [#4395]: WORKSPACE_PTY_MAX_PER_USER and _TOTAL (via a
  helper, plus the helper's nameless read) are (b). SHELL plus the allowlisted safe-env copy
  (`os.environ[k]` ×2) are **(c)**.

Size: 13 modules, 3-6 config_sections files and docs; about 250 lines; medium risk (settings
precedence). The tests are config precedence plus each module's own tests.

### 7. env_vars_docs: 10 undocumented (b) + 3 stale (a)
* (a) Delete TLDW_SANDBOX_LIMA_ENFORCER_ALLOWLIST_READY and _DENY_ALL_READY [#3398], and
  TLDW_USER_DB_DIR [#4397]. Run `--tighten`.
* (b) Document in Docs/Operations/Env_Vars.md and run refresh_docs_published.sh, with the
  Docs/Published diff in the same PR: EVALUATIONS_PERSONA_DIALOGUE_MAX_WORK [#4288],
  NOTES_ATTACHMENT_MAX_BYTES [#4320], VOICE_ASSISTANT_MAX_AUDIO_BYTES [#3993], and
  WORKSPACE_PTY_ENABLED, TLDW_WORKSPACE_PTY_ENABLED, WORKSPACE_PTY_MAX_PER_USER,
  WORKSPACE_PTY_MAX_TOTAL [#4395].
* (b, sanctioned ALLOWLIST category, with PATH and APPDATA as precedent): DOCKER_HOST and
  DOCKER_CONTEXT, which the Docker CLI sets [#3398], and SHELL, which the OS sets [#4395].
  Each needs a reason that cites a task.

Overlaps §6: do both in the same PR so documented names match whatever the typed sections end up using.

### 8. function_size: 10 (b) + 1 stale (a) + 10 headroom (a, release-only)
`test_route_handlers_stay_under_their_ceilings` lists the same 3 route handlers.
* audio_transcriptions:create_transcription 947>946 [#4436, our J PR]: trim 1 line.
* notes:import_notes 412>410 [#4320/#4173/#4086/#4379]: trim 2 lines or extract a helper.
* watchlists:create_output 907>905 [#3944/#4043]: extract a helper.
* Collections_DB._create_schema_tables 1251>1231: about 15 PRs each added DDL (#3882, #3901,
  #3909, #3960, #3972, #4025, #4212, then #3974, #4406, #4425, #4431, #4216, #3938, #4433). Fix:
  extract the new tables' DDL into `_create_<feature>_tables` helpers called in the same order.
  About 30 lines moved; schema-order risk; covered by the Collections bootstrap tests.
* Watchlists_DB.ensure_schema 773>772 [#3925/#4043]: trim 1 line.
* Watchlists_DB.get_overview_summary 308, no ceiling [#4397]: get it to 300 or below.
* eval_runner._execute_rag_pipeline_run 475>460 [#4247]: extract about 15 lines.
* MCP_unified/tests/test_watchlists_module:test_sources_…_isolation 323, no ceiling [#4417]: split the test.
* agentic_chunker:agentic_rag_pipeline 874>857 [#3734 crossed the ceiling (+7, owner-binding security fix); #4225/#4287/#4331/#4384 later moved it between 864 and 892]: extract about 17 lines.
* enhanced_web_scraping_service.process_web_scraping_task 302, no ceiling [#4251]: trim 2 lines.
* (a) HybridClaimVerifier.verify: stale (now 300 lines or fewer). `--tighten` drops it and also
  lowers the 10 headroom entries above.

Size: 8 files and about 120 lines; low to medium risk.

### 9. keyword_identity: 4 (a) + 4 modules (b) + self-test (d)
* (a) Lower the entries: chat_dictionary_schemas 1→0, chat_dictionary 1→0, conversation_enrichment
  4→2 [#4132], media_repository 1→0 [#3978].
* (b) dictionary_metadata.py:58 `tags.setdefault(tag.lower(), tag)` [#3920]. This is the same dedupe
  moved out of chat_dictionary and its schemas; use `normalize_keyword_identity(tag)`.
* (b) starter_lists.py:401,409 `query_lower in tag.lower()` [#4417]: compare normalized identities.
* (b) Vixra.py:249 [#4221]: a false positive; `tag` is a BeautifulSoup `<meta>` element. Rename the variable.
* (b) MCP_unified/tests/test_watchlists_module.py:376 [#4417]: a false positive; the function name
  contains "tags". Rename `dup_exc` → `exc`, which the exception-name rule exempts.
* (d) `test_the_ratchet_rejects_a_seeded_violation` is not broken. It adds a seeded hit to the
  live repo counts and asserts exactly one problem, so it fails whenever the main test fails (9 =
  8 real + 1 seeded). It clears with the main test, so no change is needed. Optional hardening:
  assert against `ratchet_violations(repo counts) + seeded`.

Size: 4 files and about 10 lines, plus the baseline dict; low risk.

### 10. layering_contract: 18, (b)
Format: pair, statements now vs baseline, new statements, PR.
* api.v1.endpoints.agent_lessons → endpoints.skills (new) [#4395]: `get_skills_service`; move it to api/v1/utils or a core service.
* api.v1.endpoints.media_embeddings → endpoints.media (new, function-level) [#4424]:
  `media.listing.resolve_collection_media_ids`; move it to utils or core.
* core.Admin_Webhooks → services 6/2 [#2855]: incident_reconciler has 4 function-level imports of
  `admin_system_ops_service`. Inject the ops, or move the needed functions into core.
* core.Agent_Client_Protocol → endpoints.agent_client_protocol (new) [#4395]: same as §3.
* core.DB_Management → core.Evaluations 6/3 [#4313, #4268, plus one of #3897/#3745/#4294]:
  Evaluations_DB ×2 and synthetic_eval_repository ×1 import schemas. Move the schemas/models down
  into the DB layer or a contract module.
* → core.Flashcards 10/8 [#3910 csv_chunks, #4110 validate_cloze_front]: in flashcard_store.
* → core.Persona 3/2 [one of #3975/#3979/#4128]: persona_state_store, probably visual_candidate_provenance.
* → core.Prompt_Management 8/7 [#3887]: Prompts_DB imports `prompt_export_files`.
* → core.VN_Assets 3/1 [#3665 models, #4364 constants]: VNAssetPacks_DB.
* → core.VN_Platform (new) [#3872]: VNScripts_DB imports `generation_profiles`.
* → core.claims_pagination (new, 3) [#4022] and → core.reminder_schedule (new) [#3807]: both are
  new top-level `core/*.py` helpers. Move each module under a package DB_Management may import.
  This is the cheapest of the persistence fixes.
* core.File_Artifacts → services (new, 2) [#3974]: `storage_quota_service.get_storage_service`.
* core.LLM_Calls → core.Chat (new, sibling ban) [#4024]: `streaming_utils.close_unstarted_sync_stream_bounded`;
  move it into LLM_Calls or a foundation module.
* core.MCP_unified → services 12/11 [#2421]: lsp_module imports `mcp_hub_workspace_root_resolver`.
* core.VN_Assets → services 3/2 [#3648]: preflight imports `worker_startup_policy`.
* services → api.v1.API_Deps 19/18 [#4408]: study_pack_jobs_worker imports usage_quota_deps / DB_Deps.
* services → api.v1.schemas 34/33 [#4063 added the media_ingest_jobs_worker import of
  `positive_quick_ingest_media_id`; #3019 had lowered the baseline to 33 at the same time, a merge
  race]: move the validator into core.

Every layering fix must also lower `layering_baseline.txt`, because a fallen count fails as stale.
So layering PRs touch one shared file and should land in sequence. Size: about 30 files and
300 lines; medium risk (import cycles, startup).

### 11. rag_pipeline_structure_pins: 3 [all #4103, except the allow-list entry from #4330]
* (b) `test_mutated_parameters_are_never_read_from_rcfg`: retrieval.py:715 reads
  `rcfg.retrieval.top_k` and `rcfg.retrieval.hybrid_alpha` in the new evaluation-corpus branch.
  Fix: use `state.top_k` / `state.hybrid_alpha`, 2 tokens.
* (a, pin catch-up) `test_every_rcfg_read_names_a_config_field`: the field-count pin is 246, and
  #4103 deliberately added `evaluation_fixed_base` and `evaluation_corpus_index`. Update the pin to
  248. The same root cause fails 3 tests in `RAG_NEW/unit/test_rag_pipeline_types.py` (rag-pipeline lane).
* (a, pin catch-up) `test_pipeline_entry_patches_are_allow_listed`: a new batch-path test,
  test_rag_batch_checkpoint_api.py::test_batch_billing_decision_precedes_query_execution [#4330],
  patches the kwargs shim. Add a "batch" allow-list row like its 4 neighbours.

### 12. scope_predicate: 1 added (b) + 2 stale (a)
* (b) rag_security_audit.py `RagSecurityAuditStore.read if user_id` [#4291]. This code moved here
  from security_filters. Fix: `if user_id is not None:`, a one-line change that keeps the None =
  all rows behaviour. Covered by RAG_NEW/unit/test_security_audit_store.py.
* (a) Delete the stale rows `SecurityAuditor.get_audit_trail if user_id` [#4291 move] and
  `pipeline/query_prep.py::run_query_expansion if user_id` [#4274]. The test asserts `added`
  first, so the log did not show these.

### 13. service_singleton[getters]: 6 growth + 1 stale
* agent_client_protocol 70>49 [#4395 mostly; also #3847/#4234]: `get_acp_interactive_control_hub()` ×13
  and `get_runner_client()` ×8. Fix (b): use `Depends(...)` in routes and pass it as an argument to
  helpers. About 21 sites in one file, and the ACP tests that patch these getters must change too
  (§5 ACP).
* flashcards 5>4 `get_scope` [#4408], llamacpp 3>2 `get_metrics` [#4365], vn_assets 3>2
  `get_storage_service` [#3646 and nearby]: (b), one site each.
* api/v1/utils/cache.py 5>3 (`get_cache_client` +2) and media/navigation.py 2>1 (+1)
  [#4223/#4259]. **This is a move:** document_references fell from 3 to 0 (its stale entry), so
  the total is unchanged. (a-move: delete the stale row and raise both with "moved from …
  (#4223/#4259)"), or (b): take the cache client by `Depends` and pass it to the utils.
* (a) media/document_references: stale entry.

### 14. test_mode_branch: 2 new + 1 stale
* (a) core/Sandbox/runners/lima_enforcer.py: stale [#3398].
* (a-move) core/Watchlists/source_preview.py 2, new [#4417]: the fake-items `is_test_mode()`
  branch moved out of api/v1/endpoints/watchlists.py, which fell from 5 to 3. Lower watchlists.py
  to 3 and add source_preview with "moved from api/v1/endpoints/watchlists.py (#4417)"; there is
  precedent in the TASK-13950.26 chat moves. The proper (b), deleting the branch and having tests
  inject the fetcher (`_resolve_fetch_rss_feed` exists), is larger; optional.
* **(c)** core/Admin_Webhooks/config.py 2, new [#2855]: see the ruling list. It also fails §15.

### 15. test_seam_env_reads_guarded: 2
* (a, the designed false-positive remedy) chacha/flashcard_store.py: SQL `GREATEST` contains TEST
  [#4408]. Allowlist `('GREATEST', 'core/DB_Management/chacha/flashcard_store.py')` with `_NOT_A_SEAM`.
* **(c)** core/Admin_Webhooks/config.py reads PYTEST_CURRENT_TEST [#2855]: same item as §14.

### 16. unmoderated_llm_calls: 1, (b)
* core/Claims_Extraction/provider_adapter.py [#4275]: the surface is passed, but inside the
  `**call` dict, so the guard sees a bare splat. Fix: `perform_chat_api_call(**call,
  llm_surface=surface)` and drop the dict key. 2 lines; covered by the Claims tests.

## Overlaps (one fix clears several)
* **ACP** (#4395): the core_to_api pair (§3), its layering pair (§10), getters +21 (§13), and
  ACP monkeypatch +3 (§5). Make this one ACP PR.
* **Admin_Webhooks/config.py** (#2855): test_mode (§14) and test_seam (§15) share one decision.
* **PTY / workspaces** (#4395): env_read for workspaces.py and pty_terminal_manager (§6), env-docs
  for 5 names (§7), and the workspaces monkeypatch +2 (§5).
* **Sandbox DOCKER_*** (#3398): env_read Sandbox/service.py (§6) and env-docs ALLOWLIST ×2 (§7).
* **JOBS_LEASE_MAX_SECONDS** (#4216): the Jobs/manager.py and ingestion_sources_worker.py env reads (§6).
* **Surface delegations vs callers** (§1/§2): removing the 10 new delegations repoints callers that
  §1 changes anyway (add_persona_memory_entries, accept_persona_visual_candidate, …).
* **#4103** (RAG evaluation corpus): 2 RAG pins (§11) plus 3 `test_rag_pipeline_types` failures in the rag-pipeline lane.
* **#4417** (watchlists starter lists): test_mode move (§14), keyword ×2 modules (§9), function_size
  test (§8), and monkeypatch +1 (§5).
* **#4291**: scope added + stale (§12). **dbm**: 10 of 11 come from the one #4040 import (§4).
* **media/file.py**: env_read (§6) and the moved-keys test (§6) are one 5-line fix.

## Proposed PR grouping
Ceiling JSON ratchets pass when the code shrinks without any baseline edit. Layering, dbm,
keyword, scope, env-docs and the pins fail when a count falls, so fixes there must edit their
baseline. Keep each fix PR's baseline edits to its own rows. All TASK-13950.28 follow-ups target dev.

| PR | Contents | Size | Risk | Order |
|---|---|---|---|---|
| R0 baseline catch-up | function_size `--tighten` (1 stale, plus the 10 release-only headroom entries), monkeypatch audio_presets, getters document_references, test_mode lima_enforcer and the source_preview move, env-docs 3 stale, keyword 4 lowered, scope 2 stale, RAG pins (248, batch row), test_seam GREATEST | ~10 files, ~40 lines, no code | nil | first |
| R1 one-liners | provider_adapter llm_surface, scope `is not None`, retrieval state.top_k/hybrid_alpha, keyword ×4 modules, native_*_store reaches ×7, function trims (create_transcription, ensure_schema, process_web_scraping_task, import_notes, create_output) | ~14 files, ~60 lines | low | after R0; parallel |
| R2 ChaCha surface | move the 6 new methods into stores; drop the 10 new delegations and repoint their callers | ~8 files, ~250 lines | med | parallel |
| R3 ChaCha callers | §1 remainder: chat/chatbook/sync/citations in R3a, persona/notes/agent in R3b | ~13 files, ~80 lines | low-med | after R2 (shared callers) |
| R4 DB import cycles | evaluation_ledger_schema move (dbm ×10), template_store inject, claims_pagination and reminder_schedule moves | ~8 files, ~60 lines | low-med | layering-baseline chain 1 |
| R5 persistence→domain | DB_Management → Evaluations/Flashcards/Persona/Prompt_Management/VN_* | ~12 files, ~150 lines | med | chain 2, after R4 |
| R6 ACP | event-bus move, getters → Depends, ACP test patches | ~5 files, ~150 lines | med | chain 3 |
| R7 upward edges | Admin_Webhooks/File_Artifacts/MCP/VN_Assets → services, services → API_Deps/schemas, LLM_Calls→Chat, the 2 endpoint→endpoint pairs | ~12 files, ~120 lines | med | chain 4 |
| R8 env reads + docs | typed-section fields (jobs, plus new workspaces/persona/…), media/file.py secrets, Env_Vars.md, ALLOWLIST, Docs/Published refresh, and any (c) entries as ruled | ~20 files, ~300 lines | med | parallel |
| R9a-c monkeypatch drain | §5 by area: (a) media/notes/notifications/flashcards/prompts/monitoring/research/storage/vn; (b) evaluations/prompt_studio/rag/vector_stores/embeddings/feedback/setup; (c) persona/characters/chat_videos/workspaces/voice/watchlists/admin/connectors | ~15 test files, ~90 lines each | low | parallel, after R6 for ACP |
| R10 function splits | Collections DDL helper, eval_runner, agentic_rag_pipeline, get_overview_summary, in-app watchlists test | ~5 files, ~120 lines | low-med | parallel |
| R11 getters + test-mode (c) | flashcards/llamacpp/vn_assets getters, cache-client Depends (if b), Admin_Webhooks per the ruling | ~6 files, ~60 lines | low-med | after ruling |

R4→R5→R6→R7 share `layering_baseline.txt`, so land them in sequence. Everything else can go in
parallel once R0 lands. Finish with a final `--tighten` sweep across all baselines, and the
optional test-quality baseline shrink.

**Total:** about 13 PRs, about 125 files and about 1,700 changed lines. By class: 27 (a), about
126 (b), 3 (c), 1 (d).

## (c) list for ruling
1. **core/Admin_Webhooks/config.py** (test_mode lines 2, new; test_seam PYTEST_CURRENT_TEST)
   [#2855]. The E2E loopback override is gated by ENABLE_ADMIN_E2E_TEST_MODE + TEST_MODE +
   PYTEST_CURRENT_TEST == "admin-ui-real-backend-e2e". It is a fail-closed guard, and the real-backend
   Playwright run has no fixture seam to inject through. **Recommend (b):** add
   TLDW_ADMIN_WEBHOOKS_E2E_LOOPBACK to GUARDED_TEST_SEAM_KEYS (the startup guard refuses it in a
   production-like runtime) and delete the three test-signal conditions. That clears both ratchets.
   It does reduce the guard from four checks to the startup refusal, which is why it needs a ruling.
   Fallback (c): an entry `{"lines": 2}` with that reason, plus a seam allowlist row.
2. **core/Sandbox/service.py** env_read 25→27 (DOCKER_HOST, DOCKER_CONTEXT) [#3398]. These are
   Docker's own client variables, hashed into a host fingerprint; they are not tldw settings. No
   sandbox typed section exists, and the env-docs ALLOWLIST already holds this category (PATH,
   APPDATA). **The case for (c) is moderate.** The alternative (b) is to fingerprint the Docker
   client's resolved `base_url` instead of the raw env, if the service already holds a client.
3. **core/Workspaces/pty_terminal_manager.py** env_read, new [#4395]: 3 of its 6 reads (SHELL and
   the allowlisted safe-env copy) build the child shell's environment. That copy is a security
   control that keeps server secrets out of user terminals, and it cannot be a typed setting. **The
   case for (c) is strong:** an entry `{"reads": 3}` after the PTY limits and the enable flag move
   to a typed section.
