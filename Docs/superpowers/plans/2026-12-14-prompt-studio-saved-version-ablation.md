# Prompt Studio saved-version ablation implementation plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [x]`) syntax for tracking.

**Goal:** Show what a saved rewrite and one common set of approved examples each contributed on the same held-out cases.

**Architecture:** Add one opt-in protocol to the existing Studio bootstrap repository and Jobs worker. Two saved versions supply the controls, two saved children add the same demonstrations, and a fenced four-cell checkpoint supplies the report. Chatbook previews, launches, reopens and inspects it through the existing server adapters.

**Tech Stack:** Python 3.12+, FastAPI, Pydantic, existing SQLite/PostgreSQL repositories, Jobs, pytest, Hypothesis, Textual Pilot and the shared OpenAPI generator.

**Spec:** [Which change improved my prompt?](../../Design/2026-12-14-prompt-studio-saved-version-ablation.md) · [TASK-16162](<../../../backlog/tasks/task-16162 - Measure-the-contribution-of-rewrites-and-few-shot-examples-in-Studio.md>) · [Proposed ADR-332](../../ADR/332-prompt-studio-four-variant-scoring.md)

## Global Constraints

- Both repositories require Python 3.12+. Use each repository's environment. Add no dependencies. Mock only provider/transport and external job dispatch where practical.
- Preserve `bootstrap_holdout_v1`. Add `studio_ablation_v1` using one Jobs identity and the same backend-neutral repository. Never infer a protocol from row count.
- Two distinct saved, example-free versions from the same project and family. One provider/model, one `aggregate_score` contract, one automatic preview, one ordered list of 1–20 training demonstrations (default limit 3).
- Require N ≥ 3 eligible groups and H = max(2, ceil(N / 5)). The evaluation count is 4H. Use four finite grades per comparable row. Publish a unique strictly better winner only at successful authorized completion.
- Keep frozen inputs and individual evidence private. Review before launch, inspect before choice, never auto-apply. Preserve existing limits, policy actions, terminal sizes 60×20 and 170×48 and keyboard access.
- **Review constraints.** Require explicit launch-scoped approval of the displayed examples. Names of experimental children must leave ordinary version counters intact. Bind runs to the experiment. Use 8 MiB frozen and 1 MiB each checkpoint/report as provisional byte limits. Gate rollout on measured database behavior. Sample labels, resource use and interaction prose never affect the winner.
- **ADR assessment.** ADR required: yes. ADR-332 is proposed because the durable checkpoint, preview and recommendation contract changes. Follow ADR-003, ADR-055 and ADR-069. Preserve the separate proposed ADR-153 and ADR-154 contracts.

---

## Working map and verification setup

Use the **server** checkout for stages 1–3, **Chatbook** for stage 4 and both for stage 5. The table defines path prefixes used below. Tests and paths in shell commands are relative to the named repository root. The stages are a single feature with a server-first release boundary.

| Prefix | Repository path | Responsibility |
| --- | --- | --- |
| PS | `tldw_Server_API/app/core/Prompt_Management/prompt_studio/` | Snapshot, scoring, execution and Jobs |
| DB | `tldw_Server_API/app/core/DB_Management/prompt_studio_db/repositories/` | Transactional admission, child identities, checkpoint and status |
| API | `tldw_Server_API/app/api/v1/` | Strict schemas and authorized endpoints |
| ST | `tldw_Server_API/tests/prompt_studio/` | Server unit and database-backed tests |
| CB | `tldw_chatbook/` | API client, policy adapters and Textual dialogs |
| UI | `tldw_chatbook/Widgets/Library/` | Comparison, launch and report views |

Run in the server checkout with its project environment. In an isolated worktree set `SERVER_VENV` to the parent checkout's environment when needed. Check the interpreter before installing or running anything. The original investigation on `ca13393d725` recorded 35 passes. The planning recheck on Python 3.12.13 passed the same 35 tests with 2,542 warnings. Re-establish this baseline on the implementation branch.

```bash
source "${SERVER_VENV:-.venv}/bin/activate"
python -V
export ST=tldw_Server_API/tests/prompt_studio
export PS=tldw_Server_API/app/core/Prompt_Management/prompt_studio
export DB=tldw_Server_API/app/core/DB_Management/prompt_studio_db/repositories
export API=tldw_Server_API/app/api/v1
python -m pytest -q "$ST/unit/test_bootstrap_holdout.py" \
  "$ST/integration/test_bootstrap_holdout_admission.py" \
  "$ST/integration/test_reviewed_bootstrap_worker.py"
```

Use the repository's `prompt_studio_dual_backend_db` fixture for persistence. Record both backend results and any fixture-reported skips. Keep TASK-16162 current through backlog-py. Each commit below includes only its reviewed files and related tracking updates. Before each commit inspect the staged diff, run applicable format, lint and Bandit checks on the changed scope, and run `git diff --cached --check`. Each listed test invocation runs first against the new tests to observe the named failure and again after implementation. Confirm existing tests still pass.

## Stage 1. Freeze a fair experiment and define its decision

**Status:** Complete
**Goal:** Establish the experiment's pure domain contracts before creating a job.
**Success criteria:** Identical inputs yield identical partitions and demonstrations. Hand-computed outcomes agree with the report, including incomplete runs.
**Tests:** Tasks 1 and 2.

### Task 1. Build the snapshot and preview

**Files.** Create PS `ablation.py` and ST `unit/test_ablation_preview.py`. Reuse PS `bootstrap_holdout.py`, `prompt_executor.py` and `../structured_prompts/assembler.py`. Extract small shared helpers there only where existing behavior is covered.

**Interfaces.** Consume live authorized prompt dictionaries, their signatures, case rows and normalized config. Produce `freeze_ablation(*, original: dict, rewrite: dict, signatures: dict[int, dict], cases: list[dict], actor: str, config: dict, program_enabled: bool) -> dict`. Snapshot keys include `protocol`, `renderer_version`, `actor`, `config`, `sources`, `signatures`, `cases`, `graders`, `request_digests`, `demonstrations` and `preview`. Serialize ID keys as strings. Keep role keys stable.

- [x] Write a test with six distinct approved cases and an unused field. Build the two source dicts with IDs 18/35, project 8, one family UUID, no signature or examples, and user templates `Assign {{q}}` and `Name the owner for {{q}}`. Each case has `inputs={"q": str(i), "internal": "hidden"}`, grading mode `exact_response` and expected response `Sam`. Set the same `family_uuid` on the six captures and both prompts. Assert the following using the same arguments in reversed case order.

```python
first = freeze_ablation(**args)
second = freeze_ablation(**{**args, "cases": list(reversed(args["cases"]))})
p = first["preview"]
assert p == second["preview"]
assert p["ready"] and p["evaluation_count"] == 8
assert len(p["held_out_ids"]) == 2
assert p["example_ids"] == p["training_ids"][:3]
assert set(p["training_ids"]).isdisjoint(p["held_out_ids"])
assert all(set(d["inputs"]) == {"q"} for d in first["demonstrations"])
```

- [x] Add permutations and generated duplicate IDs with Hypothesis. Exercise equal requests with conflicting answers, a chain of pairs (A,B), (A,C), (D,C), a known demo under the rewrite only, disabled Python grading, unused fields, NaN and overlong questions. Assert no overlap by rendered key, no cherry-picked replacement when training has no approved examples, and stable membership but changed digest when roles swap.
- [x] Test edits to both inputs and answers, even for an unchanged capture ID. Build a separate examples digest from ordered IDs, frozen inputs and expectations, resolved example content and provenance. Include it in the preview digest. No implicit approval based on grading mode. For every case compare consumed values after resolving structured defaults and optional variables. Test different defaults, equal explicit overrides, disabled blocks, recipes ignoring demonstrations and legacy/structured parity.
- [x] Add PS `ablation_config.py` with `effective_model_config(value: dict) -> dict`. Allowlist provider, model and nested temperature, max_tokens and timeout_seconds per spec §3 before calling the existing model normalizer. Reject boolean, nonfinite and coercible strings, unknown keys and seed/top_p. Test omitted and explicit defaults yield identical digests. Verify actual dispatch in Task 4.
- [x] Store the two task fingerprints per demo and later add the appropriate parent’s singular fingerprint on save. Read both formats in PS `bootstrap_holdout.py` for new paired splits. Pass previous evidence through the authorized source lookup from Task 3. Test a renamed descendant with removed examples, a duplicate under another ID, partial history and an old singular digest. Leave previously admitted membership unchanged.
- [x] Bound work incrementally while rendering. Store digests instead of repeated message text. Test a 1,000-case fixture and a single oversize input. Verify the snapshot is finite UTF-8 JSON and fits 8 MiB.
- [x] Run `python -m pytest -q "$ST/unit/test_ablation_preview.py"`. Expect the missing ablation module or unimplemented preview to fail.
- [x] Validate source compatibility and empty explicit demo collections. Reuse the grading contract and finite canonical encoding. Render both controls before truncation. Build connected components with a request-key-to-first-case map and union on a repeated key. Apply the spec's exclusion order before choosing the smallest ID per identical pair.
- [x] Rank with the order-independent key below. Use typed finite JSON for revision digests, preserving the distinction between 1 and 1.0. Retain native input order during rendering and storage. Use the paired fingerprint for request equivalence only. Preserve ordered source roles separately in the snapshot. Select approved exact answers only from same-family training captures. Verify the IDs and frozen grading metadata using DB `test_cases.py` without reading private reviewer notes into the preview. Reuse `render_example_messages` and check each augmented assembly against its full control plus the common insert. Stop preview on clipping. Return both model-visible and display data without exposing hidden fields.

```python
protocol = "studio_ablation_v1"
rank = fingerprint([protocol, project_id, sorted((original_key, rewrite_key))])
held_count = max(2, (len(ranked) + 4) // 5) if len(ranked) >= 3 else 0
held_ids = ranked[:held_count]
training_ids = ranked[held_count:] if held_count else []
# Compute before attaching preview to the snapshot or adding its own digest.
preview["digest"] = _revision_digest([snapshot, preview])
```

- [x] Re-run the preview tests plus `"$ST/unit/test_bootstrap_holdout.py"`. Check legacy/structured parity and digest sensitivity to either signature, answers, settings, renderer and example IDs. Commit `Freeze both saved versions and one demonstration set (TASK-16162)`.

Run `python -m pytest -q "$ST/integration/test_ablation_freeze.py" "$ST/integration/test_bootstrap_holdout_admission.py"` to check SQLite and PostgreSQL freeze/reload and 422 `incomplete_training_provenance` on new paired previews.

### Task 2. Compute four-way evidence and recommendations

**Files.** Create PS `ablation_scores.py`, ST `unit/test_ablation_scores.py`. Reuse `side_outcome` in PS `comparison_scores.py`. The existing pair computation stays intact.

**Interfaces.** Export `VARIANTS: tuple[str, ...]`, `choose_variant(totals: dict[str, float], *, complete: bool) -> tuple[str, str]` and `ablation_report(snapshot: dict, sides: dict, variant_ids: dict, *, reason: str | None) -> dict`. The last function returns the spec's detail block. An explicit reason overrides selection for non-final states.

- [x] Write a table test for four strict winners, every tied lead, a tie below the winner and one missing grade. Include a real zero, invalid numbers, provider timeout and an unattempted side. Assert contrasts by hand for the five-case example in the spec.

```python
totals = dict(zip(VARIANTS, (2, 3, 3, 5)))
assert choose_variant(totals, complete=True) == ("rewrite_examples", "variant_improved")
assert choose_variant(totals, complete=False) == ("original", "incomplete_evidence")
assert choose_variant({**totals, "rewrite": 5}, complete=True) == ("original", "tie")
```

- [x] Run `python -m pytest -q "$ST/unit/test_ablation_scores.py"`. Confirm the expected missing decision function.
- [x] Implement the comparison using stable sums over the same complete rows, preserving raw counts for every row. Reject malformed cells and reconstruct all missing cells explicitly from the frozen held-out IDs. Use this selection rule after checking reasons and evidence.

```python
VARIANTS = ("original", "rewrite", "original_examples", "rewrite_examples")

def choose_variant(totals: dict[str, float], *, complete: bool) -> tuple[str, str]:
    """Choose only from complete validated totals in canonical role order."""
    if not complete:
        return "original", "incomplete_evidence"
    best = max(totals.values())
    leaders = [role for role in VARIANTS if totals[role] == best]
    if len(leaders) != 1:
        return "original", "tie"
    role = leaders[0]
    return role, "original_best" if role == "original" else "variant_improved"
```

- [x] Add per-variant `usage` with `mean` and `observed` per quantity on complete rows. Cover missing, mixed currencies, zero, total-only token reports and failed rows. Ensure usage cannot change the winning role. Carry denominators and all six contrasts for Task 7.
- [x] Emit the same comparable denominator for all four means and six contrasts from the spec. Suppress means at zero coverage. Check `graded + failed + not_run == H`, `gained + regressed + unchanged == complete_count` and invariance under row ordering. Run both stage 1 files. Commit `Report effects and require a unique fully measured winner (TASK-16162)`.

**Stage 1 verification.** On Python 3.12, 224 focused tests passed including real SQLite and PostgreSQL freeze/reload, preview, provider-free request replay, arithmetic, paired regression and backlog checks. The in-memory synthetic run exercised 1,000 cases and 800 terminal outcomes. This does not measure concurrent database writes. The API, durable admission, provider execution and interface checks remain in subsequent stages.

## Stage 2. Admit one recoverable experiment

**Status:** Complete
**Goal:** Provide two strict routes and durable, scoped replay.
**Success criteria:** No side effects on preview, no duplicate work on retry, and no launch against changed data.
**Tests:** Task 3 against both database backends.

### Task 3. Add protocol-aware admission behind a disabled rollout switch

**Files.** Modify API `schemas/prompt_studio_optimization.py`, `endpoints/prompt_studio/prompt_studio_optimization.py` near `_bootstrap_submission`, DB `bootstrap.py` and `optimizations.py`. Create ST `integration/test_ablation_admission.py`. Use PS `jobs_adapter.py` for dispatch and the existing optimization model normalizer in `tldw_Server_API/app/core/Prompt_Management/optimization_model_config.py`.

- [x] Test strict input, approval and replay identity with `python -m pytest -q "$ST/unit/test_ablation_contracts.py"`. PS `ablation_admission.py` provides `launch_identity` and `validate_approval` for the fresh admission path. Route wiring follows below.

**Interfaces.** Add `AblationPreviewRequest`, `AblationCreateRequest`, `AblationPreviewResponse`, `preview_ablation` and `create_ablation`. Use the existing `StandardResponse` envelope. Extend `BootstrapRepository.selection(project_id, prompt_id, case_ids, *, rewrite_prompt_id: int | None = None)` and route `admit` by frozen protocol. The existing paired call signature still works.

- [x] Seed both prompts and six exact-response rows with the database fixture, using the reviewed capture pattern in ST `integration/test_reviewed_bootstrap_worker.py`. Exercise the real handlers with the same dependency overrides used in ST `integration/test_bootstrap_holdout_admission.py`. Test disabled admission, invalid IDs, same ID twice, mismatched project/family/signature, user without write access, conflicting idempotency key, two simultaneous identical submits and a lost response after enqueue. Capture Jobs UUIDs and count stored optimizations. Validate the input schema independently.

```python
request = dict(project_id=8, initial_prompt_id=18, rewrite_prompt_id=35,
               test_case_ids=[10, 11, 12], target_metric="aggregate_score",
               model_config={"provider": "local", "model": "fixture"})
assert AblationPreviewRequest(**request).max_examples == 3
with pytest.raises(ValidationError):
    AblationCreateRequest(**request)
with pytest.raises(ValidationError):
    AblationPreviewRequest(**{**request, "test_case_ids": [10, 10, 12]})
```

- [x] Run `python -m pytest -q "$ST/integration/test_ablation_admission.py"`. Expect missing models/routes. Keep new admissions disabled by default with a server-side `TLDW_PS_ABLATION_ENABLED` boolean read through project configuration. A disabled preview or fresh launch returns 503 `ablation_disabled`. Tests opt in explicitly. Existing detail, cancellation and replay of an accepted receipt must survive disabling new work.
- [x] Use the validated request schema with positive signed 64-bit IDs, 1–1,000 unique cases and normalized finite sampling values. Use the same field aliases in both clients. Exclude `preview_digest` from the preview body. Require it and the existing idempotency header on creation. Register both static routes on the Studio optimization router with existing auth and rate limits.

```python
class AblationCreateRequest(AblationPreviewRequest):
    """Bind one launch to its reviewed selection."""
    preview_digest: str = Field(pattern=r"^[0-9a-f]{64}$")
    approved_examples_digest: str = Field(pattern=r"^[0-9a-f]{64}$")

# Use canonical, normalized settings and sorted unique case IDs.
identity = fingerprint(["studio_ablation_v1", project_id, initial_prompt_id,
                        rewrite_prompt_id, sorted(case_ids), config, max_examples, preview_digest, approved_examples_digest])
```

- [x] Authorize and lock both prompts and signatures in numeric order under the existing project transaction. Resolve receipts under the actor, project and key before freezing a new preview. On fresh admission require readiness and exact digest match. Test that editing a signature, case or source after preview gives 409 and no job, while an authorized identical replay after acceptance recovers the original receipt.
- [x] Resolve prior training through DB `prompt_versions.py` and the paired admission path after authorization and receipt lookup. Run `python -m pytest -q "$ST/integration/test_ablation_ancestry.py"` on SQLite and PostgreSQL for rename, removal, alias, detached root, missing intermediate, compact UUID and valid family checks.
- [x] Use the same authorized history lookup for both four-way sources. Test missing ancestry and cross-project denial. Reject stale or missing examples approval before admission, and record actor plus confirmed digest alongside the frozen pairs. Exercise edited answers before preview, between preview and create and after acceptance. Confirm immutable capture evidence survives all three.
- [x] Enforce the 8 MiB frozen and 1 MiB each report/checkpoint limits using encoded bytes with worst-case terminal fields reserved. Test 413 `experiment_too_large` with zero writes. Check snapshot-free mutable reads and project running reports on demand. Keep completed reports durable.
- [x] In DB `bootstrap.py` branch on the **server-created** snapshot. Persist a versioned checkpoint with attempt, lease, `variant_ids` (O and R populated, OE and RE null), a reference to frozen demonstrations, `provider_succeeded=False` and `sides[str(case_id)][role]` initialized to not-run for all four roles. Replace the two-side assumption only in the new branch. Use the stage 1 report with reason `pending`. Keep the existing transaction, private columns and post-commit dispatch/recovery path. Serialize without sorting nested inputs. Omit the duplicate preview examples from storage and reconstruct from demonstrations on read. Enqueue references and normalized settings only.
- [x] Implement the new report summary allowlist now, including list and sync paths. Verify serialized Jobs/list/sync payloads lack a sentinel input, answer, raw signature, snapshot, example list, case rows, run IDs and secrets. Validate authorized detail and cross-project denial. Re-run admission tests and the existing admission suite. Run the OpenAPI generation step from Task 8 as soon as the routes are stable. Include the contract artifacts in this server change. Commit `Bind a four-way preview to one recoverable Studio job (TASK-16162)`.

## Stage 3. Execute, resume and publish safely

**Status:** Complete
**Goal:** Persist truthful outputs and recover after failures without fabricating a winner.
**Success criteria:** Four executions per intact row, one child per enhanced role and no uncommitted promotion.
**Tests:** Tasks 4 and 5 with provider fakes and real Studio storage.

### Task 4. Save both children and checkpoint each cell

**Files.** Modify DB `bootstrap.py`, `tldw_Server_API/app/core/DB_Management/PromptStudioDatabase.py`, PS `held_out_worker.py` and `optimization_engine.py`. Create PS `ablation_worker.py` and ST `integration/test_ablation_worker.py`. Reuse DB `prompt_versions.py` and PS `test_runner.py` for real child creation and run persistence.

**Interfaces.** Add `BootstrapRepository.ensure_ablation_children(optimization_id: int, *, attempt: int, lease: str, create: Callable[[str], dict], validate_lease: Callable[[], bool]) -> dict[str, int]` and a matching facade method. Add `run_ablation` with the keyword arguments and return envelope of `run_held_out`. Route by snapshot protocol at the existing measured bootstrap branch. Unknown protocols fail closed.

- [x] Extend the real processor scenario in ST `integration/test_reviewed_bootstrap_worker.py` as a new independent suite. Use the existing structured prompt payload factory and a legacy template. Stub the provider boundary and collect the actual messages, input case, prompt ID and normalized model settings. Inject an exception on the second child creation and a worker loss after the first durable cell.
- [x] Run `python -m pytest -q "$ST/integration/test_ablation_worker.py"`. Confirm the existing worker cannot build two children or produce the required four role IDs.
- [x] Claim the lease, reread the durable state, check current authorization and validate renderer version. Create both children under the same owning transaction. For each use `create_prompt_version` with the corresponding historical parent, frozen fields and signature, common demonstrations and an experimental label. Roll back the entire operation on either failure. Verify nested writes and sync records participate in rollback on both backends.
- [x] In DB `prompt_versions.py` use `name=f"Experiment {optimization_uuid} {role}"` for children, preserve family and historical parents and persist the role in provenance. Test normal source editing both before and after cancellation, retention on failure, selection and explicit deletion. Ensure the ordinary name’s next number is untouched.
- [x] Extend PS `test_runner.py` and DB `test_runs.py` with server-owned run metadata. Carry it through both exact and generic persistence paths. Store the following fields and reject any externally supplied substitute. Record output truncation before cutting at 4,000 characters and collect only observed usage. Assert adapter settings match preview including expanded defaults. Confirm no total-token fallback.

```python
binding = dict(optimization_uuid=optimization_uuid, protocol=snapshot["protocol"],
               variant=role, case_id=case_id, prompt_id=variant_ids[role],
               preview_digest=snapshot["preview"]["digest"])
```

- [x] Bind every stored run to the expected project, six fields, score and unique ID before saving a cell. Have the provider callback persist success under lease independently of the grade, including before grader failure. A failed grade retains the run when available. Reject stale callbacks and a foreign experiment with identical case, prompt and model.
- [x] Support per-source frozen signatures in the execution adapter. Compare each augmented request to the previewed rendering before dispatch. Reuse `TestRunner.run_single_test`, live provider credentials, strict errors, existing budget scope and `side_outcome`. Validate lease and permissions before and after calls. Never regenerate examples. Extract the existing local `check_authority() -> None` and `execute(version: int, case_id: int) -> dict` coroutines from the paired worker for shared use. Iterate as follows on the normal path after populating the four-role matrix.

```python
for index, case_id in enumerate(snapshot["preview"]["held_out_ids"]):
    offset = index % len(VARIANTS)
    for role in VARIANTS[offset:] + VARIANTS[:offset]:
        cell = sides[str(case_id)][role]
        if cell["outcome"] in {"graded", "failed"}:
            continue
        await check_authority()
        raw = await execute(variant_ids[role], case_id)
        await check_authority()
        outcome = side_outcome(raw, metric="aggregate_score")
        if not db.checkpoint_bootstrap_side(
            optimization_id, attempt=attempt, lease=lease, case_id=case_id,
            side=role, outcome=outcome, validate_lease=validate_lease,
        ):
            raise RuntimeError("Ablation checkpoint lost its lease")
        sides[str(case_id)][role] = outcome
```

- [x] Persist failed provider/length cases with bounded reasons. Stop on authority loss, budget exhaustion or a stale lease. Guard role/ID membership and valid state transitions in `checkpoint_bootstrap_side`. Reject writes for foreign cases and stale attempts. Persist compact mutable state only in DB `_save`. Build the running report from the snapshot and checkpoint at detail read with reason `running`. Never project four-way state through the old candidate-only key list.
- [x] Verify no duplicated durable children or completed cells after redelivery. In a clean six-case fixture assert eight evaluation calls, no training calls, exactly two saved child IDs and identical demonstration inserts. Simulate changed live answers after launch and inspect the frozen grades. Run the new worker suite and existing reviewed bootstrap worker suite. Commit `Execute four saved variants with fenced cell checkpoints (TASK-16162)`.

### Task 5. Fence the decision, recover the result and preserve compatibility

**Files.** Modify PS `comparison_scores.py`, `optimization_engine.py`, `job_processor.py`, `services/jobs_worker.py`, DB `optimizations.py`, `bootstrap.py` and API `endpoints/prompt_studio/prompt_studio_optimization.py`. Add ST `integration/test_ablation_publication.py`. Extend ST `unit/test_jobs_worker_completion_callbacks.py`.

**Interfaces.** Dispatch `matches_checkpointed_report(state, report) -> bool` and `summary_metrics(metrics) -> dict` by protocol. Provide `final_metrics.held_out` and per-version availability on authorized detail. Retain the accepted optimization ID for report reopening.

- [x] Write competing-cancellation and revoked-access tests at the last grade and immediately before commit. Copy the real lease/worker entry pattern from `test_final_checkpoint_cannot_publish_a_stopped_candidate`. On the stored record assert the following for a cancelled run with a high-scoring RE.

```python
held = record["final_metrics"]["held_out"]
assert held["recommended_prompt_id"] == original_id
assert held["decision_reason"] == "cancelled"
assert record["optimized_prompt_id"] in (None, original_id)
assert held["complete_count"] == held["held_out_count"]
```

- [x] Run the publication suite. Confirm it detects any candidate-only checkpoint access, early promotion or missing lease validation. Add a completed retry with no new provider marker, a tampered run ID, a missing cell and a changed signature.
- [x] Update the Jobs worker's explicit paired-protocol test, no-provider recovery proof and completion callback. Preserve the existing pair branch. Under the current lease derive the four-way report from durable state and compare the entire report. Refuse unknown roles, missing cells or tampered identities. Use the same decision function for finalization, stopped jobs and replay. First verify the complete frozen case and variant key sets and all persisted run-to-case and run-to-version links. Verify each successful grade has a durable run ID. A failed side may lack a run ID. A checkpoint with no provider success ever recorded cannot satisfy the provider check just by containing failures.

```python
if snapshot["protocol"] == "studio_ablation_v1":
    expected = ablation_report(snapshot, state["sides"], state["variant_ids"], reason=None)
    verified = report == expected and state["provider_succeeded"] is True and all(
        row["cells"][role]["outcome"] in {"graded", "failed"}
        for row in expected["rows"] for role in VARIANTS
    )
```

- [x] Verify all six binding fields, persisted scores, project and uniqueness at recovery and publication even if fresh inference also occurred. Exercise all-provider-failed, provider success with every grade failed, marker-only partial state and same-case wrong-job replay. Require an identical terminal state after restart. Test that neither failure path can recommend a change.
- [x] Modify API `schemas/prompt_studio_test.py` and `endpoints/prompt_studio/prompt_studio_test_cases.py` for authorized run detail and redacted experiment histories. Test sentinels across list, sync, exports, events and logs. Preserve ordinary history. Detail exposes verified identity, output state and limit. Test a literal truncation suffix, 4,000 and 4,001 characters, inaccessible output, and changed run binding. Redact inherited fields on nested summaries too.
- [x] Recheck source and child digests, liveness, actor and Jobs lease within the publication path. Preserve O for stale sources. Guard `optimized_prompt_id`, scores and terminal metrics in one transaction. Branch DB `OptimizationsRepository.update` on snapshot protocol when rebuilding cancelled/failed evidence. Return null relative improvement for a zero original. On authorized reads compute current availability separately from the frozen decision.
- [x] Run `python -m pytest -q "$ST/integration/test_ablation_publication.py" "$ST/unit/test_jobs_worker_completion_callbacks.py" "$ST/integration/test_reviewed_bootstrap_worker.py" "$ST/unit/test_optimization_atomic_transitions.py"`. Expect both complete recovery without fresh inference and refusal of forged evidence. Commit `Publish four-way evidence only under an authorized Jobs lease (TASK-16162)`.

## Stage 4. Make the experiment usable in Chatbook

**Chatbook ADR assessment.** No additional ADR required. Server ADR-332 governs the protocol. Chatbook `backlog/decisions/040-profile-owned-state-and-shared-asset-paths.md` governs pending state in active-user data, using existing private-file helpers. ADR-150 and ADR-161 govern the existing shared modal tier. Keep the preview and create policy gates.

**Status:** Complete
**Goal:** Let a reviewer preview, launch, inspect and choose from the Library.
**Success criteria:** Losing a launch response never creates a different request on retry. Reopening a report preserves case and version identity.
**Tests:** Tasks 6 and 7. Start in the Chatbook repository.

```bash
source "${CHATBOOK_VENV:-.venv}/bin/activate"
python -V
export PYTHONPATH="$PWD:$PWD/packages/tldw_profile_core/src"
export UI=tldw_chatbook/Widgets/Library
```

### Task 6. Deliver a typed, policy-checked client

**Files.** Modify CB `tldw_api/prompt_studio_client.py`, `tldw_api/prompt_studio_schemas.py`, `tldw_api/__init__.py`, `tldw_api/client.py`, `Prompt_Studio_Interop/server_prompt_studio_service.py` and `Prompt_Studio_Interop/prompt_studio_scope_service.py`. Extend `Tests/tldw_api/test_prompt_studio_client.py`, `Tests/Prompt_Studio/test_server_prompt_studio_service.py` and `Tests/Prompt_Studio/test_prompt_studio_scope_service.py`.

**Interfaces.** Mirror the strict request and add `PromptStudioAblationPreview`, `PromptStudioAblationReport`, named cells, variant counts and availability. Add `preview_prompt_studio_ablation` and `create_prompt_studio_ablation` to the API client and its protocol. Both services expose `preview_ablation(request_data)` and `create_ablation(request_data, *, idempotency_key: str)` with their established optional mode argument on the scope service. Preserve normalized envelopes and `model_config` wire spelling.

- [x] Test the two new paths with the stage 2 request and a mock HTTP transport. Inspect captured requests. Include policy refusal before transport, a 404 on preview, 409 stale digest, malformed report, and a paired report. Assert that old servers receive no fallback launch.

```python
assert preview_request.url.path == "/api/v1/prompt-studio/optimizations/ablation/preview"
assert launch_request.url.path == "/api/v1/prompt-studio/optimizations/ablation/create"
assert launch_request.headers["Idempotency-Key"] == "retry-1"
assert json.loads(launch_request.content)["preview_digest"] == "a" * 64
```

- [x] Run `python -m pytest -q Tests/tldw_api/test_prompt_studio_client.py Tests/Prompt_Studio/test_server_prompt_studio_service.py Tests/Prompt_Studio/test_prompt_studio_scope_service.py`. Confirm the new client methods are absent.
- [x] Serialize with aliases and enforce the existing preview/create policy actions at both adapter layers. Keep protocol-specific reports distinct. Explain unsupported or incomplete payloads and preserve missing scores as null.

```python
body = request_data.model_dump(exclude_none=True, by_alias=True, mode="json")
response = await self._request(
    "POST", "/api/v1/prompt-studio/optimizations/ablation/create",
    json_data=body, headers={"Idempotency-Key": idempotency_key},
)
return PromptStudioStandardResponse.model_validate(response)
```

- [x] Run all three suites plus `Tests/RuntimePolicy/test_runtime_policy_core.py`. Verify `prompt_studio.optimizations.preview.server` and `prompt_studio.optimizations.create.server` remain enforced without expanding local/offline permissions. Commit `Carry reviewed four-way requests through Studio adapters (TASK-16162)`.

### Task 7. Add preview, report inspection and explicit version choice

**Files.** Modify UI `studio_compare_modal.py`, `studio_scoring_modal.py` and CB `css/features/_library_prompt_studio.tcss`. Create UI `studio_ablation.py` for four-way formatting, `studio_launch.py` for approval and submission, `studio_pending.py` for recovery and `studio_inspection.py` for answers and choice. Add `Tests/UI/test_studio_ablation.py` and `Tests/UI/test_studio_inspection.py`. Reuse the existing `StudioScoringDialog` with an optional rewrite ID, the `StudioDialog` account guard, and `run_text` from UI `studio_case_views.py`. Retain the shared dialog CSS tier and existing modal inventory.

**Interfaces.** `StudioScoringDialog(service, account, project_id, prompt_id, *, provider, model, rewrite_prompt_id: int | None = None)` uses the existing prompt ID as O and the optional ID as R. `ablation_report_text(record: dict) -> tuple[str, list[tuple[str, int]]]` returns safe summary text and selectable case IDs. Dismiss with the explicitly chosen saved prompt ID or None. Reload authorized lineage and select by ID after returning to Compare.

- [x] Use the mounted `StudioApp`, `studio_service` and `choose_versions` helpers in `Tests/UI/test_studio_version_compare.py`. Seed six reviewed rows, a deterministic preview and four known run IDs per case. Exercise using Pilot at both specified sizes. Confirm the original and rewrite IDs in the sent payload, the call estimate, and that preview has no launch side effect.

```python
await choose_versions(app, pilot)
app.screen.query_one("#compare-examples", Button).press()
assert await until(lambda: bool(app.screen.query("#preview")), seconds=5)
assert app.screen.prompt_id == 18
assert app.screen.rewrite_prompt_id == 35
service.create_ablation.assert_not_called()
```

- [x] Run `python -m pytest -q Tests/UI/test_studio_ablation.py`. Confirm the action is missing. Add tests for lost responses, array/string error bodies, late detail responses, rapid case changes, account switch, dismissal, and unavailable outputs. A changed setting clears the digest. An unchanged retry must preserve the entire payload and key.
- [x] Add the action only when two saved versions are selected. Preserve `#score` as the independent paired path. On preview, launch and reopening check the expected protocol explicitly. A valid digest must belong to the current generation and normalized request. Build requests with O/R roles fixed by the parent dialog.

```python
if self.rewrite_prompt_id is not None:
    return dict(project_id=self.project_id, initial_prompt_id=self.prompt_id,
                rewrite_prompt_id=self.rewrite_prompt_id, test_case_ids=sorted(ids),
                max_examples=limit, target_metric="aggregate_score",
                model_config={"provider": provider, "model": model})
```

- [x] In the Studio launch and recovery controllers implement confirmation of all displayed pairs and a private profile-backed pending receipt scoped to account, server and project. Persist only IDs, digests, request settings and key before sending. Add `approved_examples_digest` from the confirmed current preview. Restore retry across dismissal, restart, offline and `dispatch_pending` even after a form edit. Block duplicate submissions and storage failures, clear on definitive result or warned discard. Exercise server/account switching and never silently retry on mount.
- [x] Reject mismatched run binding at inspection. Show complete, truncated prefix with full-score explanation, and unavailable states. Label experimental children in both pickers using stored role and optimization ID. Test explicit choice and deletion without modifying the ordinary family head.
- [x] Show exact coverage and size labels at 0, 1, 2, 4, 5, 19 and 20 complete cases. Add average input tokens, latency and recorded cost with units and observed counts, distinguishing missing, estimates and true zeros. Translate both example deltas and interaction per spec §4. Test positive, negative, equal, reversed and zero-coverage cases and provisional wording. Confirm unchanged recommendation with different usage.

```python
assert evidence_label(4) == "Very limited evidence"
assert evidence_label(5) == "Limited evidence"
assert evidence_label(20) == "Larger evaluation sample"
assert "10 points smaller" in interaction_text(0.20, 0.10)
```

- [x] Route reports by protocol on reopen, regardless of which launch mode was used. Use `cancel_optimization` to request a stop, disable duplicate requests while pending, then refresh from the authoritative status. Keep the existing API adapters for `get_optimization`, `get_test_run` and `cancel_optimization`. Use one selected case ID and four labelled outcomes with output access by run ID. Clear answers immediately on selection changes. Check account, generation, optimization ID, case, role and run ID again after each await. Treat nil run IDs and denied/deleted runs as unavailable. Use non-markup widgets for untrusted strings. Keep the selected version ID separate from the recommendation.
- [x] Test all four choices, a stale source, a removed child, keyboard traversal at 60×20, readable columns at 170×48 and a return to paired scoring. If styles changed, run `python -m tldw_chatbook.css.build_css` and include the generated Library sheet. Ensure answers remain inspectable with long literal markup and multiline text. Run these checks before committing `Inspect four Studio variants and choose a saved version (TASK-16162)`.

```bash
python -m pytest -q Tests/UI/test_studio_ablation.py Tests/UI/test_studio_inspection.py Tests/UI/test_studio_version_compare.py \
  Tests/UI/test_modal_wide_tier.py Tests/Performance/test_boot_css_byte_budget.py \
  Tests/UI/test_library_entry_compose_once.py::test_automatic_entry_worker_composes_screen_once_and_routes_in_place
python -m tldw_chatbook.css.check_bundle_sync
```

## Stage 5. Verify the cross-repository contract and release

**Status:** Complete
**Goal:** Supply reproducible release evidence and a safe rollout sequence.
**Success criteria:** The same saved experiment survives transport loss, cancellation tests and a client restart. Old paired jobs and clients stay usable.
**Tests:** Task 8 plus regression suites above.

### Task 8. Replay a complete reviewer journey

**Files.** Add ST `integration/test_ablation_contract.py` and Chatbook `Tests/Prompt_Studio/test_ablation_contract.py`. Update server `Docs/API-related/Prompt_Studio_API.md`, `apps/packages/api-types/openapi.fingerprint.json`, `apps/packages/api-types/paths.d.ts` and Chatbook `Docs/User_Guide/library.md`. Record evidence in TASK-16162 and this plan.

- [x] Write an HTTP contract test through the authenticated Studio routes using the two database fixtures and real job processor with a deterministic provider. Save a test-only response fixture in Chatbook `Tests/Prompt_Studio/fixtures/ablation_v1.json` from synthetic data. Validate it with the Chatbook client schema and mounted view. Compare it to server responses after normalizing only generated IDs and timestamps. Assert the literal case-to-role mapping before and after reopening. Use distinct deterministic text for each returned version and case so that reading the wrong run fails even if its score is the same.

```python
assert report["complete_count"] == report["held_out_count"] == 2
assert len({row["case_id"] for row in report["rows"]}) == 2
runs = {cell["run_id"] for row in report["rows"] for cell in row["cells"].values()}
assert None not in runs and len(runs) == 8
assert reopened["rows"] == report["rows"]
```

- [x] Run `python -m pytest -q "$ST/integration/test_ablation_contract.py"` on the server and `python -m pytest -q Tests/Prompt_Studio/test_ablation_contract.py` in Chatbook. Include negative fixtures with swapped run identities and a missing cell. Require each to fail the role-to-run check. Run the actual server-backed Chatbook adapter against the test server with a deterministic local fake model. Capture the visible preview, eight requests, scores, authorized answer IDs and explicit choice. Repeat with an unavailable side, a stale preview and a cancelled job.
- [x] Verify schema generation on the server branch before client rollout. Stage only the committed fingerprint and path union. Confirm the diff adds exactly the two intended routes relative to a fresh base export and leaves paired request requirements intact.

```bash
PYTHON="$(command -v python)" node apps/packages/api-types/scripts/generate-api-types.mjs
grep -F '/prompt-studio/optimizations/ablation/' apps/packages/api-types/paths.d.ts
python -m pytest -q "$ST/unit/test_ablation_preview.py" "$ST/unit/test_ablation_scores.py" \
  "$ST/integration/test_ablation_admission.py" "$ST/integration/test_ablation_worker.py" \
  "$ST/integration/test_ablation_publication.py" "$ST/integration/test_ablation_contract.py" \
  "$ST/test_backend_behaviour_parity.py" tldw_Server_API/tests/DB/integration/test_prompt_studio_fresh_rls.py \
  tldw_Server_API/tests/AuthNZ/integration/test_prompt_studio_run_history.py
```

- [x] In each checkout, review changed Python files with Ruff and Bandit and compare against the base. Run the repository formatter on touched lines, inspect the review diff, and resolve new findings. Use the same merge base as the PR. These commands assume the earlier tasks are committed.

```bash
git diff --name-only --diff-filter=ACM -z origin/dev...HEAD -- '*.py' | xargs -0 python -m ruff check
git diff --name-only --diff-filter=ACM -z origin/dev...HEAD -- '*.py' | xargs -0 python -m bandit -q
git diff --check origin/dev...HEAD
```

- [x] Add ST `integration/test_ablation_limits.py` and run `python -m pytest -q "$ST/integration/test_ablation_limits.py" -s`. Exercise 1,000 distinct cases, 800 terminal cells, multibyte near-limit snapshots and a rejected oversize launch on both backends. Measure peak memory, bytes read and written, lock duration and elapsed time against paired scoring. Check concurrent normal edits and cancellation progress. Block rollout if each cell rereads the frozen blob, writes the full report, exceeds the bounds or starves competing writes. Reassess storage before enabling.
- [x] Repeat the client journey after a lost launch response and restart with the original key. Swap a real run from an independent experiment using the same case and version. Assert rejection at checkpoint, recovery, publication and inspection. Confirm all three guidance features work at both terminal sizes.
- [x] Document examples, limits, privacy, recommendation rules, approximate cost and rollback in both guides. Verify the server switch defaults off. Require compatible workers before enabling submissions. During rollback refuse new work, reconcile outstanding receipts and drain or cancel work using compatible workers. Verify historical paired and four-way reports reopen. Commit the tested API contract and documentation in their respective repositories.
- [x] Map evidence to each acceptance criterion in TASK-16162 via backlog-py. Record exact heads, test counts, backend skips and remaining risks. Leave acceptance boxes open until verified. Record the publication requirements separately below.

## Implementation checkpoint

Stages 1 through 5 are complete locally on `codex/studio-ablation-16162` in the two repositories. New submissions remain disabled by default. The operator rollout and publication requirements remain separate.

- Stage 2 commit `7d4a6d016af` adds preview and creation. The receipt survives lost responses and disabling new admissions. The schema comparison added just the two ablation paths. The admission and contract run passed 72 tests.
- Stage 3 keeps execution and publication together in one commit so that a worker cannot execute this protocol before the completion checks are present. The worker uses the existing historical-version API and database facade. Both children are committed together. A six-case experiment made eight calls, including after a simulated interruption following the first durable cell. A real Jobs lease test verified completed replay without new inference, redaction and rejection of altered grades.
- Local review covered receipt privacy, liveness, signature and configuration drift, run ownership, cancellation before and after Studio completion, partial scores, stale claims, and the ordinary history response. A separate evidence query reads bindings and grades without fetching full prompts or outputs. The authorized prompt picker includes experiment identity while examples remain on detail.
- The Prompt Studio directory plus the backlog format check passed 1,866 tests with 17 skips and 32,556 warnings. Fourteen backend-specific cases skipped on the other backend, two cases required a local case limit and one used the unfinished test-case importer. No ablation test skipped. The separate authenticated run history and tenant isolation suites passed 24 tests. The final focused run passed 81 tests, including the added rollback, stale write and post-cancellation version checks. These suites overlap.
- Tests used deterministic provider doubles. The local Ruff and Bandit comparisons found no new diagnostics. The Stage 3 scope retains 54 existing Ruff diagnostics and seven existing Bandit B311 findings in unrelated sampling code. Test scans exclude pytest assertions. ADR-332 remains proposed.

- Stage 4 uses Chatbook commits `c2aef32579`, `1fd2eafa5b` and `7e23421d65`. The existing Studio mixin owns the two new requests. Review found gaps in receipt binding, validation of missing cases and inconsistent winners, stale form approval, concurrent receipt changes and report selection after list failure. Regression tests now cover each. The pending request uses a profile-scoped private file and a nonblocking writer lock. Reopening never submits automatically.
- The final focused run passed 373 tests covering API, policy, architecture, approval, retry and inspection. The overlapping UI, layout, entry, CSS budget and token run passed 241 tests with two invalid-escape warnings during modal inventory. CSS bundle sync and diff checks passed. No new Ruff or Bandit findings. The API client retains six baseline B904 diagnostics. Bandit excluded test assertions. No full client suite or Windows run.
- A synthetic SQLite server experiment at `9a4050b112a` passed through both adapters. The final renderer verified all eight answer bindings for two complete cases. Stage 5 extends this preliminary result below.

## Stage 5 verification record

**ADR check.** ADR required. Updated [proposed ADR-332](../../ADR/332-prompt-studio-four-variant-scoring.md) with the SQLite placement decision. [ADR-055](../../ADR/055-prompt-studio-db-single-implementation.md) continues to govern the shared repository. PostgreSQL retains the protected row. The SQLite table is private and uses both the ID and UUID to retrieve frozen inputs. The rollback test covers a failure between insertion and acceptance, reconnection, and retry. Maintenance deletion clears the private row even with foreign keys disabled. Earlier inline jobs remain readable.

### Storage gate

Run `TLDW_PS_SQLITE_WAL=1 python -m pytest -q "$ST/integration/test_ablation_limits.py" -s`. Both backends passed. A synthetic 1,000-case selection contains multibyte text and a distinct effective input per case. The same job graded all 800 cells and completed 200 comparable cases. Each backend rejected a larger launch with HTTP 413 before dispatch. Both snapshots took 8,005,884 bytes. The checkpoint took 96,845 bytes on SQLite and 96,891 bytes on PostgreSQL. The measured final metrics took 122,274 bytes each.

| Store and protocol | Cells | Checkpoint read / write bytes | Worker seconds | Traced peak bytes | Total / longest checkpoint transaction, seconds |
| --- | ---: | ---: | ---: | ---: | ---: |
| SQLite four-way | 800 | 51,251,272 / 51,316,693 | 60.21 | 50,307,265 | 26.16 / 0.235 |
| SQLite paired sample | 20 | 308,362,790 / 1,656,574 | 12.22 | 46,805,942 | 7.72 / 0.704 |
| PostgreSQL four-way | 800 | 51,258,604 / 51,324,071 | 159.09 | 42,437,746 | 45.86 / 0.316 |
| PostgreSQL paired sample | 20 | 308,362,790 / 1,656,574 | 16.60 | 45,515,082 | 6.73 / 0.576 |

Use these as local measurements under concurrent load. The provider and queue dispatch are deterministic doubles. Timing covers the worker after admission. Memory is traced Python allocation. Bytes count checkpoint JSON at the SQL boundary, excluding run evidence and driver overhead. The paired control ended after ten pairs to bound repeated snapshot reads. Compare per-cell costs with care. No throughput target follows from these timings.

Each four-way worker made six full state reads and no checkpoint-time report rewrites. The paired sample made 25 full reads and 22 report updates. On SQLite an initial checkpoint changed 8,187,904 bytes of WAL pages despite excluding the frozen column in SQL. With separate snapshot storage the same checkpoint sample changed 163,840 bytes, below the 1 MiB regression threshold. During scoring a competing thread completed a project edit and cancelled the paused paired job in 0.011 and 0.249 seconds on SQLite, and 0.047 and 0.098 seconds on PostgreSQL. Separate worker tests cover stopping the active four-way job.

### Contract and review evidence

- Chatbook `b8fb00a424` uses a synthetic response captured from the SQLite HTTP replay. Run `TLDW_PS_CHATBOOK_ABLATION_FIXTURE=/path/to/tldw_chatbook/Tests/Prompt_Studio/fixtures/ablation_v1.json python -m pytest -q "$ST/integration/test_ablation_contract.py"` to compare a fresh response. This check passed with all numeric IDs, roles, settings, case inputs, outputs, grades and recommendation intact. The comparison normalizes UUIDs, revision-dependent digest identities, timestamps and clock-derived durations. PostgreSQL runs the same behavioral assertions.
- A six-case preview showed four training groups and two held-out cases, with three approved demonstrations. The provider recorded eight distinct answers. Each case had scores 0, 0, 0 and 1 for O, R, OE and RE. The SQLite fixture binds case 6 to runs 1, 2, 3 and 4 in that order and case 3 to 8, 5, 6 and 7. The recommendation was version 4. The reviewer explicitly chose version 3 with version 1 as baseline.
- Server test `test_ablation_requires_authentication_and_preserves_answer_ownership` uses real JWTs and checks denial for a second user. A separate in-process integration run connected both Chatbook adapters to the authenticated FastAPI test client through HTTPX. It lost the first accepted response, replayed the key, verified eight outputs, removed a child, cancelled a second job and received HTTP 409 after changing a reviewed answer. Only the synthetic fixture and self-contained regression tests are checked in. No external model or deployed server participated.
- The mounted replay uses fresh Chatbook adapters after losing a receipt and a temporary private profile. At 60×20 and 170×48 it checks approval, sample guidance, usage, interaction, all eight answers and explicit selection. Local review added a display-only tolerance for roundoff in equal effects. Neither ranking nor raw grades changed. The existing clear-selection test now waits for actual picker readiness.
- Regeneration reproduced both committed API artifacts. Compared with a fresh export of merge base `ca13393d725`, the two ablation POST routes were the only path additions. No paths disappeared. Existing optimization routes and paired request requirements were unchanged. The local generator needed a temporary Python wrapper to retain the repository profile package on its import path.
- Ruff and Bandit comparisons against both merge bases found no new diagnostics. Tests exclude Bandit B101 assertions. The server retains 54 Ruff warnings and seven B311 diagnostics in sampling code. Chatbook retains six B904 warnings. Both branch diffs passed whitespace checks.

The focused server regression run passed 208 tests. The overlapping storage, migration and export run passed 52, the authenticated run passed 24, the dual-backend scale run passed two and the final cross-repository fixture check passed four. The final Chatbook selection passed 377 tests. These targeted runs had no skips. They used deterministic provider responses on macOS. Production deployment, real provider costs and Windows behavior were outside this verification.

### Rollout boundary

New admissions remain disabled by default. This is local release evidence. Before publishing, link the two changes and obtain the required human-authored change summary. Before enabling, deploy compatible server and workers first, verify receipt recovery and storage initialization, then deploy Chatbook. Disable new submissions first on rollback. Keep capable workers and the snapshot table until accepted jobs are resolved. The operator instructions are in [Prompt Studio API](../../API-related/Prompt_Studio_API.md).


## Review coverage and rollout gates

| Review finding | Regression that must fail before the fix | Implementation tasks |
| --- | --- | --- |
| 1. Example approval | Editing an answer keeps the same launch approval | 1, 3, 7 |
| 2. Version history | A cancelled run breaks an ordinary source edit | 4, 7 |
| 3. Evidence identity | A run from another experiment satisfies the same case and role | 4, 5, 7, 8 |
| 4. Effective model settings | The preview advertises an option missing at dispatch | 1, 3, 4 |
| 5. Resource limits | An oversized snapshot is admitted or every outcome rewrites immutable evidence | 1, 3, 4, 8 |
| 6. Resolved inputs | The same field names conceal different defaults | 1 |
| 7. Training overlap | An alias evades either an old or new task digest | 1, 3, 4 |
| 8. Answer fidelity | A 4,001-character answer appears complete | 4, 5, 7 |
| 9. Recovery | Restarting after a lost receipt creates another job | 3, 6, 7, 8 |
| 10. Provider evidence | An executed but ungradable call becomes a zero or loses its execution marker | 4, 5 |
| 11. Privacy | A sentinel answer or capture appears on a summary surface | 3, 5, 8 |
| Evidence labels | Partial coverage appears conclusive or changes the recommendation | 2, 7 |
| Practical cost | Unknown input usage appears as zero or totals, or costs pool currencies | 2, 4, 7 |
| Interaction | The direction of the example effect reverses in the explanation | 2, 7 |

## Review checkpoints

1. After stage 1, use a hand-scored example and a transitive alias to review the decision and leakage rules.
2. After stage 3, review admission, lease, cancellation and privacy evidence on both backends before allowing any client launch.
3. After stage 4, inspect both terminal sizes and verify a manual choice cannot overwrite the historical recommendation.
4. After stage 5, record verification against spec §5 and close only satisfied acceptance criteria. This document describes planned implementation. Its unchecked tasks are not evidence of execution.
