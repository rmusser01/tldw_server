# Prompt Studio compare-and-save and held-out scoring implementation plan

> **For implementers:** Use `superpowers:executing-plans` to execute one stage at a time. Check off a step after its verification passes.

**Goal** — Give a Chatbook user a working compare → save → rerun journey and a separate measured bootstrap comparison they can reproduce.

**Architecture** — Chatbook owns the transient comparison and review draft. Studio owns saved versions, reviewed cases, snapshots and reports. The existing Jobs worker runs bootstrap. Stage 1 → 2 delivers the first journey. Stage 3 → 4 can start alongside it. Stage 5 verifies both together.

**Tech stack** — Textual and Pydantic in `rmusser01/tldw_chatbook`, FastAPI, Studio’s database repositories, SQLite/PostgreSQL, Jobs and pytest in `rmusser01/tldw_server`.

**Spec** — [Compare, save and score](../../Design/2026-12-10-prompt-studio-compare-save-and-held-out-scoring.md). The reviewed source baselines are server `dce61a70cb` and Chatbook `dd2ef076d9`. Paths below are relative to the named repository. All implementation stages are **Not Started**.

## Global constraints

Use saved Studio identities and resolve the project on the server for every action. Use the existing provider path and explicitly captured provider/model. Keep raw inputs/outputs out of events and logs. New client fields must survive validation in Chatbook’s typed client, and old records must still open. Start each stage with a failing behavioral test, run checks from each repo’s activated virtual environment, and commit each green reviewable change. Use mocked model calls in automated tests.

**ADR assessment.** Proposed [ADR-153](../../ADR/153-prompt-studio-reviewed-case-provenance.md) governs family identity and reviewed case storage. Proposed [ADR-154](../../ADR/154-prompt-studio-held-out-bootstrap-scoring.md) governs split and report semantics. Review these decisions with the spec before migrating storage. Use [ADR-055](../../ADR/055-prompt-studio-db-single-implementation.md) for both database backends. The four-variant experiment is tracked in TASK-16155 and has no implementation stage here.

## Stage 1 · Run the two saved versions and open the case draft

**TASK-16152 · Not Started · Can start immediately.** A reviewer in Library → Prompts can open a server-backed Studio project, choose a candidate and its parent, try both and open a draft with evidence from one side.

- [ ] **Red, server.** In new `tldw_Server_API/tests/prompt_studio/test_reviewed_case_lineage.py`, create a parent, a renamed child, a sibling, an unrelated same-name version and a second project. Assert the authorized lineage read returns only the live relatives, with stable pagination and parent IDs. Exercise a soft-deleted intermediate and malformed/cross-project ancestry.
- [ ] **Green, server.** Add a project-scoped resolver to `tldw_Server_API/app/core/DB_Management/prompt_studio_db/repositories/prompt_versions.py`, expose it through `PromptStudioDatabase.py`, and wire `GET /prompts/{prompt_id}/lineage` in `prompt_studio_prompts.py`. Walk parent links to the root, enumerate descendants inside the same project, then paginate in a stable order. Keep the old name-based history endpoint. Return the root UUID for reuse in Stage 2. Advertise reviewed-save support only once Stage 2 is available.
- [ ] **Red, client.** Extend `Tests/tldw_api/test_prompt_studio_client.py` and `Tests/Prompt_Studio/test_prompt_studio_scope_service.py` for the new read and existing execute wire shapes. In new `Tests/UI/test_studio_version_compare.py` drive the real entry with a fake Studio scope service. Resolve the second answer first, fail the first, edit the form, retry, then switch accounts before completion. Assert the captured parameters and visible result for each side. Verify IDs from the Library catalog never reach execute.
- [ ] **Green, client.** Add the entry in `tldw_chatbook/Widgets/Library/library_prompts_canvas.py` and route through `tldw_chatbook/UI/Screens/library_screen.py`. Keep the new session UI in `tldw_chatbook/Widgets/Library/studio_compare_modal.py`. Add typed lineage reads to `tldw_chatbook/tldw_api/{client,prompt_studio_schemas}.py` and the two services in `tldw_chatbook/Prompt_Studio_Interop/`. Use the runtime policy registry for the authorized Studio read. Use the existing project-list, prompt-list and two execute calls. The previous Console improvement editor has no dependency on this change.
- [ ] **Compare state.** Give each new run a generation and each side its own loading, success or error state. Keep a copy of the captured JSON input across retries. Drop results whose generation, account, project or active view has changed. Opening the editable draft uses the *selected* successful side, including an empty answer.

```python
# In the UI test, inspect the payloads recorded by the fake Studio service.
assert [call["prompt_id"] for call in calls] == [parent_id, child_id, parent_id]
assert all(call["inputs"] == {"transcript": "We should follow up."} for call in calls)
assert all((call["provider"], call["model"]) == target for call in calls)
```

**Verify and commit.** Server: `python -m pytest -q tldw_Server_API/tests/prompt_studio/test_reviewed_case_lineage.py`. Client: `python -m pytest -q Tests/UI/test_studio_version_compare.py Tests/tldw_api/test_prompt_studio_client.py Tests/Prompt_Studio/test_prompt_studio_scope_service.py`. Commit the lineage read and the client comparison independently.

## Stage 2 · Save reviewed evidence once and rerun it on a descendant

**TASK-16154 · Not Started · Follows Stage 1.** Confirm in the comparison draft, reopen the family’s cases from a renamed descendant, and rerun the saved input through Studio.

- [ ] **Red.** Add `tldw_Server_API/tests/prompt_studio/test_reviewed_case_capture.py`. Cover an existing pre-migration case, save with an edited input, concurrent duplicate confirmation, conflicting content under the same capture UUID, access from another project, and a lost response replay at quota. Check both SQLite and PostgreSQL using the existing parity fixtures.
- [ ] **Persist.** In `tldw_Server_API/app/core/DB_Management/PromptStudioDatabase.py` and `prompt_studio_db/repositories/test_cases.py`, extend the existing case row with nullable source version/family identity, private capture evidence, creator, capture UUID and digest. Register the additive migration for existing and fresh SQLite/PostgreSQL installs. Enforce uniqueness on project, creator and capture UUID, and index the family lookup. Ordinary case creation, export and import keep their current behavior. Restrict source evidence to authorized detail reads. Exports must opt in separately before they can carry original observed content.
- [ ] **Create and retrieve.** Extend `prompt_studio_test.py`, `prompt_studio_test_cases.py` and `test_case_manager.py`. Recognize `review_capture` on `/test-cases/create`, authorize the source and resolve the family on the server. In one transaction, handle authorized replay before quota admission, then validate and insert. A changed payload under the same key returns 409. Add `family_prompt_id` to `GET /test-cases/list/{project_id}`. Set the `reviewed_case_capture_v1` capability on lineage metadata only when the atomic create and family list are supported.
- [ ] **Grade.** Apply `exact_response` after normal rendering, with trimming and case-sensitive equality. Mark `human_review` as unscored through `test_runner.py`, evaluation aggregation and response/history schemas. Keep ordinary unmarked cases on the existing grader. Cover both test execution entry points and an aggregate consisting entirely of manual cases.
- [ ] **Finish the client journey.** Extend the client schemas and adapter, show the original input separately from the editable case input, and retain one capture UUID through retry. Add a family-cases view and a Run action for a selected later version. Send the chosen provider as well as model through the Chatbook run-test-cases schema. Test cancel, a dropped save response, a server without reviewed-save support, and a manual-only case. The golden expected answer always comes from the reviewer.

```python
assert replay["id"] == first_save["id"]
assert captured["inputs"] == edited_test_input
assert captured["review_capture"]["run_inputs"] == original_comparison_input
assert captured["expected_outputs"]["response"] == "Unassigned"
```

**Verify and commit.** Run Stage 1 tests plus `python -m pytest -q tldw_Server_API/tests/prompt_studio/test_reviewed_case_capture.py tldw_Server_API/tests/prompt_studio/test_bulk_test_case_transactions.py tldw_Server_API/tests/DB_Management/test_prompt_studio_backend_parity.py`. In Chatbook run `python -m pytest -q Tests/UI/test_studio_version_compare.py Tests/Prompt_Studio/test_server_prompt_studio_service.py`. Commit the server contract before the client save/rerun path.

## Stage 3 · Preview the split and freeze it at admission

**TASK-16153 · Not Started · Server work can start alongside Stage 1.** The Chatbook preview control mounts in the Stage 1 Studio view once that view exists. Identical eligible inputs and settings produce the same preview. Launch can detect a stale preview before provider work.

- [ ] **Red.** Create `tldw_Server_API/tests/prompt_studio/unit/test_bootstrap_holdout.py`. Use six unique groups, a duplicate input under another case ID, missing expectations and a manual case. Assert coverage, disjoint inputs and stability across reordered selections. Exercise two groups, a changed expected answer, inconsistent project membership and a revoked permission.
- [ ] **Pure split.** Add `tldw_Server_API/app/core/Prompt_Management/prompt_studio/bootstrap_holdout.py`. Implement `build_bootstrap_preview` over already-authorized rows. Deduplicate IDs, group equal canonical inputs, order groups with the versioned hash rule in the spec, then publish membership and exclusions. The preview digest binds scope, input rows, prompt, grader and model configuration. Avoid hashing a Python container’s repr or DB-specific serialization.
- [ ] **Wire admission.** Add preview response/request schemas and `preview_digest` to the detailed bootstrap launch in `prompt_studio_optimization.py` / `prompt_studio_optimization_requests.py` under `app/api/v1/schemas/`. Add `POST /optimizations/bootstrap/preview` to the optimization endpoint module. Use the same selection/validation code for preview, full create, simple create and the bootstrap leg of strategy compare. Enforce existing limits and project access prior to returning membership or a conflict.
- [ ] **Capture atomically.** Add a private versioned snapshot field on the optimization row through `prompt_studio_db/repositories/optimizations.py` and both schema initializers. Recompute and verify the digest under a consistent database read, store snapshot and optimization together, then use the existing Jobs dispatch. On a dispatch retry reuse the same optimization and snapshot. Honor the existing scoped idempotency mechanism. Scrub the private snapshot from generic optimization/list projections, job payloads, logs and events.
- [ ] **Expose the preview in Chatbook.** Add preview and detailed launch methods/fields through both Studio adapters and `tldw_api`. In the server Studio view, show eligible/excluded rows, both set sizes, metric and target, with Launch enabled only for a ready preview. A 409 offers **Refresh preview**. Test that a changed selection or account invalidates the old digest and that opening preview makes zero model calls.

```python
assert preview_a.digest == preview_for_reversed_ids.digest
assert set(train_input_hashes).isdisjoint(held_out_input_hashes)
assert stale_launch.status_code == 409
assert provider_calls == []
```

**Verify and commit.** Add `tldw_Server_API/tests/prompt_studio/integration/test_bootstrap_holdout_admission.py` for preview, idempotent launch, stale preview, compatibility routes and tenant boundaries. Run it with the new split tests and `tldw_Server_API/tests/prompt_studio/unit/test_optimization_input_contract.py`. Commit split/admission independently of the compare-and-save UI. Enable end-user launch once Stage 4 consumes the snapshot.

## Stage 4 · Execute one fixed candidate and report paired results

**TASK-16153 · Not Started · Follows Stage 3.** The queued job scores exactly what the reviewer previewed; redelivery or edited source cases cannot silently change the evidence.

- [ ] **Red.** Extend `tldw_Server_API/tests/prompt_studio/integration/test_optimization_job_engine_wiring.py`. Run the real job processor and engine with a deterministic provider double. Exercise the structured prompt renderer as well as a legacy saved prompt. Capture the training rows given to selection, both model targets, held-out inputs, and which prompt ID the finished job recommends. Change a case after enqueue. Exercise lease loss after candidate creation, changed permissions, a provider failure and no accepted examples.
- [ ] **Run the snapshot.** Change `job_processor.py`, `optimization_engine.py` and `test_runner.py` in the server’s Studio core. Load the snapshot from the authoritative optimization, retain live access and credential checks, and pass immutable cases through rendering, scoring and runner-spec lookup. Guard acquisition/creation of one candidate per optimization using the existing transaction/lease boundaries. On retry reuse its ID. Preserve structured prompt fields and rendering semantics when adding examples.
- [ ] **Pair scores by held-out case ID.** Accumulate each side’s validated score or failure reason using `comparison_scores.py`. Compute the two means only for a fully scored comparison. Keep a paired case entry and the original denominator even on error. Persist protocol, counts, candidate ID, recommended ID and decision reason in durable final metrics through the existing guarded completion path. Link authorized detail outputs to the run. Keep ordinary job progress summaries compact.
- [ ] **Display evidence.** In Chatbook use existing optimization detail/status APIs and extend the typed models for the additive report. Show counts, per-case changes and errors, the selected model/metric and the recommendation reason. Display old runs as unverified in-sample history when split provenance is absent. Cover cancellation, old responses, and an incomplete paired run. A job failure cannot appear as a successful recommendation.

```python
# Baseline [1, 0] vs candidate [1, 1] on the same two held-out IDs.
assert (report.gained, report.regressed, report.unchanged, report.failed) == (1, 0, 1, 0)
assert report.recommended_prompt_id == candidate_id
# Separate fixtures cover a tie, a lower candidate mean, and a missing side.
```

**Verify and commit.** Run `python -m pytest -q tldw_Server_API/tests/prompt_studio/unit/test_bootstrap_holdout.py tldw_Server_API/tests/prompt_studio/unit/test_optimizers_smoke.py tldw_Server_API/tests/prompt_studio/unit/test_optimization_atomic_transitions.py tldw_Server_API/tests/prompt_studio/integration/test_optimization_job_engine_wiring.py`. Check existing non-bootstrap strategies and historical response shapes. Commit worker/report and client rendering as reviewable changes.

**Report boundary.** In `GET /optimizations/get/{optimization_id}` read `final_metrics.held_out`. Use `case_id` to pair the sides and `baseline_test_run_id` / `candidate_test_run_id` to drill into existing authorized test-run detail. Preserve failed cases that have no run ID. Test the list and progress projections separately to ensure they omit case text.

## Stage 5 · Verify both journeys together

**TASK-16152, TASK-16154, TASK-16153 · Not Started · Follows Stages 2 and 4.**

- [ ] Drive a Textual Pilot test from Library → Prompts through a real server-backed Studio adapter and a fixture server with a fake model. Compare “Unassigned” and “Sam”, explicitly save the failure, rerun from a renamed descendant and assert one persisted case. Open the same flow at 80×24 and a wider size. Verify keyboard focus can reach both results and return to the source version.
- [ ] Use the captured case in an eligible dataset. Inspect both partitions before launch, verify that the IDs and content used by the worker match the preview, reopen the report, then repeat the stale-preview and manual-only scenarios. Use a second account to exercise denied lineage, capture replay and report detail.
- [ ] Run the targeted suites above plus `tldw_Server_API/tests/prompt_studio/test_backend_behaviour_parity.py`, `tldw_Server_API/tests/DB/integration/test_prompt_studio_fresh_rls.py` and `tldw_Server_API/tests/AuthNZ/integration/test_prompt_studio_run_history.py`. Use the repo PostgreSQL fixture and record any fixture-reported skip. Run each repo’s lint checks and Bandit on changed production Python from its virtual environment.
- [ ] Update `Docs/API-related/Prompt_Studio_API.md` in the server and `Docs/User_Guide/library.md` in Chatbook with the verified example and compatibility behavior. Link verification evidence and the implementation commits from the three tasks. The Stage 5 exit is a passing user journey and a reproducible held-out report.
