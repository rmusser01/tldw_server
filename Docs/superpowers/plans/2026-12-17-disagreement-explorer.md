# Disagreement Explorer implementation plan

> **For agentic workers** · Use superpowers:executing-plans to execute one task at a time. Track steps with the checkboxes below.

**Goal** — Compare positions in selected sources, explain whether the studies can be compared, save corrections and carry the uncertainty forward.

**Architecture** — The workspace server pins a set of authorized Media versions. Jobs processes only those inputs. The Studio owner inspects private versions and reversible corrections. Ledger review authority stays with its original card.

**Tech stack** — FastAPI, Pydantic, ChaCha SQLite and PostgreSQL, Jobs, Claims, React, TypeScript, pytest, Hypothesis, Vitest and Playwright.

**Spec** — [Reuse review and D1–D6 design](../../Design/research-workspace-structured-drafts.md) · TASK-17817 follows TASK-16534 and TASK-17816. Baseline `f26edffee64`. The original PRD and roadmap live in planning commit `af3b9e67d06`. Read section 4 and the release criteria there.

**ADR check** — ADR required: yes before new persistence. [ADR-360](../../ADR/360-workspace-private-comparison-drafts.md) was accepted by the owner on 2026-12-22. [ADR-359](../../ADR/359-workspace-claim-review-authority.md) already governs review authority. TASK-17058 settled the stored position shape.

## Global constraints

- Keep [the existing Studio shell](../../ADR/145-research-workspace-calm-ia-evidence-integrity-and-server-first-persistence.md). No background model calls while viewing. No new external telemetry.
- Restrict reads, writes, retries, recovery and previews to the authenticated workspace owner. Keep the expected-user guard, Media read authorization, route policy, rate limits and per-owner DB scope. Revalidate on every result. A recipient, copied workspace or portable report acquires no rights.
- Give every implementation stage its own backlog-py task. Check current dev and outstanding ADR numbers before branching. Write tests first, record the failure, implement, run the stage suite, check touched files with Ruff or ESLint and Bandit, and commit the task with the work. Keep local test data synthetic. Use the repository PostgreSQL fixture.
- Paths below are relative to the repository. `R` = `tldw_Server_API/app/core/Research_Workspace`, `D` = `tldw_Server_API/app/core/DB_Management/chacha`, `A` = `tldw_Server_API/app/api/v1`, `T` = `tldw_Server_API/tests/Research_Workspace`, `U` = `apps/packages/ui/src`, `S` = `U/components/Option/ResearchWorkspace/StudioPane`, `E` = `apps/tldw-frontend/e2e/workflows`.

## Stage 0 · Review and test assets

**Status** — Complete (TASK-17817). **Goal** — Establish what existing code guarantees before proposing new contracts. **Success criteria** — Verifiable reuse boundaries, runnable characterization tests and a pinned evaluation set. **Tests** — `T/test_disagreements.py`.

- [x] Inspect verification, contradiction signals, ledger storage, live inputs, Jobs and Studio history.
- [x] Check the behavior of these modules using synthetic documents. Verify the evaluation gate rejects incomplete and unsafe results.
- [x] Validate the design, proposed ADR, plan and test assets. No production implementation in this stage.

### Reproduce the baseline

Use the project's Python 3.12 environment with development extras and the existing PostgreSQL fixture. Set `TLDW_VENV` to its absolute directory when the environment lives outside this checkout. Run from the repository root.

```sh
source "${TLDW_VENV:-.venv}/bin/activate"
export PYTHONPATH="$PWD/packages/tldw_profile_core/src:$PWD/apps/mcp-unified/src"
T=tldw_Server_API/tests/Research_Workspace
python -m pytest -q "$T/test_disagreements.py"
git show af3b9e67d06:Docs/Product/Research_Workspace_Evidence_and_Interactive_Briefs_PRD.md
git show af3b9e67d06:Docs/superpowers/plans/2026-12-17-research-workspace-evidence-and-interactive-briefs.md
```

The [current tests](../../../tldw_Server_API/tests/Research_Workspace/test_disagreements.py) characterize existing dependencies and test the evaluation tooling. They do not certify a working Explorer. The no-model and marker cases are counterexamples. Reassess their expectations when those upstream behaviors change. The following steps, signatures, commands and new files describe future changes. Keep each stage disabled until its exit tests pass.

### Run the Stage 1 examples before implementation

With the environment above active, the following command materializes only the rule and selection test blocks beside a temporary copy of the fixtures. It leaves the repository unchanged. At this baseline it should report eleven failures on the two absent Phase 3 modules. Use the same command to check the first implementation. Once promoted to the suite, run the tests in place instead.

```sh
python - <<'PY'
from pathlib import Path
import re
import subprocess
import sys
import tempfile

plan = Path("Docs/superpowers/plans/2026-12-17-disagreement-explorer.md").read_text()
source = Path("tldw_Server_API/tests/Research_Workspace/test_disagreements.py").read_text()
stage = plan.split("\n## Stage 1 ·", 1)[1].split("\n## Stage 2 ·", 1)[0]
blocks = [b for b in re.findall(r"```python\n(.*?)\n```", stage, re.S) if "def test_" in b]
assert len(blocks) == 2
with tempfile.TemporaryDirectory() as tmp:
    path = Path(tmp) / "test_future.py"
    path.write_text("\n\n".join([source, *blocks]))
    raise SystemExit(subprocess.call([
        sys.executable, "-m", "pytest", "-q", str(path), "--tb=short",
        "-k", "comparison_rule or requested_subset or copies_are",
    ]))
PY
```

## Stage 1 · Selected evidence and pair semantics (D1–D3)

**Status** — Complete (TASK-17057). **Goal** — Produce an owner-local comparison in memory without reading beyond the requested selection. **Success criteria** — Reproduce A/C conflict, A/B scope difference and D silence. Reverse the input order and retain the same relation and tags. **Tests** — Selected-source spies, adversarial passage mappings and a relation truth table.

**Files** — Add `R/disagreements.py` for typed inputs and pure pair rules, `R/comparison_evidence.py` for selection and attribution and `T/test_comparison_evidence.py`. Extend `R/claim_evidence.py` with a shared single-link reader, `tldw_Server_API/app/core/Claims_Extraction/artifact_verification.py` with explicit position limits and `T/test_disagreements.py` with the following tests.

**Interfaces** — `resolve_selection(db, media, workspace_id: str, source_ids: tuple[str, ...]) -> Selection` returns ordered coverage and ephemeral documents keyed by association ID. `Selection.manifest` contains locator-free fingerprints of inputs. `async extract_positions(selection: Selection, question: str, scope: Scope) -> tuple[Position, ...]` returns findings. `compare(left: Position, right: Position) -> Relation` derives dimensions and calls `classify`. A relation carries a label, sorted tags, explanation code and two position IDs. IDs are never used as evidence.

- [x] **1.1** Add this first executable contract to `T/test_disagreements.py`. Run `python -m pytest -q "$T/test_disagreements.py" -k comparison_rule`. Expect the missing Phase 3 import to fail before adding the rule.

```python
@pytest.mark.parametrize(("grounded", "differences", "unknown", "opposite", "label"), [
    (True, (), (), True, "direct_conflict"),
    (True, (), (), False, "agreement"),
    (True, (), (), None, "unresolved"),
    (False, (), (), True, "unresolved"),
    (True, (), ("denominator",), True, "unresolved"),
    (True, ("population",), (), True, "context_difference"),
    (True, ("method", "period"), ("unit",), True, "context_difference"),
    (True, ("definition", "unit"), (), False, "context_difference"),
    (False, ("method",), (), True, "unresolved"),
])
def test_comparison_rule(grounded, differences, unknown, opposite, label):
    from tldw_Server_API.app.core.Research_Workspace.disagreements import classify

    assert classify(grounded=grounded, differences=differences,
                    unknown=unknown, opposite=opposite) == label
```

- [x] **1.2** Implement the pure rule below. Use `opposite=False` only for established compatibility. For unlike propositions or unverified independence pass `grounded=False`. Add parameterized tests for the nine verification statuses, multi-tag ordering and symmetry. Require a supported passage for **each** side. Test a single incompatible pair inside a larger group without transitive conflict labels.

```python
def classify(*, grounded: bool, differences: tuple[str, ...],
             unknown: tuple[str, ...], opposite: bool | None) -> str:
    if not grounded:
        return "unresolved"
    if differences:
        return "context_difference"
    if unknown or opposite is None:
        return "unresolved"
    return "direct_conflict" if opposite else "agreement"
```

- [x] **1.3** Start from the existing `selection` fixture and use the tests below in the same module. First see the missing resolver fail. Add empty, unsupported and over-budget sources. Assert no unselected input is read even if it shares the owner's cluster. Check a link with a different Media UUID under a reused numeric ID. Include both duplicates and the original in coverage. Assert a provider spy is untouched if fewer than two distinct sources remain.

```python
def test_requested_subset_precedes_media_reads(selection):
    from tldw_Server_API.app.core.Research_Workspace.comparison_evidence import resolve_selection

    selection.links[2]["selected"] = True
    result = resolve_selection(selection.db, selection.media, "ws", ("left", "right"))
    assert list(result.documents) == ["left", "right"]
    assert {call.args[0] for call in selection.media.get_media_by_id.call_args_list} == {1, 2}
    assert "PRIVATE" not in str(result.manifest)


def test_copies_are_one_input(selection):
    from tldw_Server_API.app.core.Research_Workspace.comparison_evidence import resolve_selection

    selection.rows[2]["content"] = selection.rows[1]["content"]
    result = resolve_selection(selection.db, selection.media, "ws", ("left", "right"))
    assert result.can_run is False
    assert [item.state for item in result.coverage] == ["usable", "duplicate"]
```

- [x] **1.4** Extract the owner-safe single-document loading path from `claim_evidence.resolve`. Preserve its existing all-selected semantics for the ledger. In the new resolver validate every requested ID against selected links before fetching any body. Reject duplicate request IDs and foreign links. Start with a proposed limit of 100 requested links to align with `WorkspaceRunLaunch`, 8 MiB total UTF-8, 120 positions per run and 2,000 characters per assertion. Count omissions and truncations explicitly. Bound pair evaluation to 500 candidate pairs, expose the skipped count and keep unchecked pairs unresolved. Confirm limits on local fixtures before promotion.
- [x] **1.5** Stub the external judge only. Assert `documents == [attributed_doc]`, `retrieve_fn is None` and `doc_only_mode`. Make the judge cite an unselected source, a different selected source, repeated text without offsets, an out-of-range span, a truncated unit, an unknown status and duplicate claim IDs. Each fails to establish support. Exercise a permitted source with zero Media claims and a user without Claims review rights. Absence of a position is valid only after a complete search.
- [x] **1.6** Bind the scoped inputs before extracting. Use the gated Media claims only as hints and fall back to source-local extraction. Reuse the verifier with one source per call, record coverage and verify the expected one-to-one unit mapping. Never call anti-context retrieval or mutate Media clusters. Rehydrate by source ID and digest using the ledger passage helper. An untrusted source directive is inert text. Do not let a candidate select tools, external URLs or other documents.

```python
# After the worker checks the requested association and the returned source identity
from dataclasses import replace

def attributed_passages(evidence, association_id, raw):
    doc = evidence.documents[association_id]
    local = replace(evidence, documents={association_id: doc})
    return local.passages(raw)
```

- [x] **1.7** Run `python -m pytest -q "$T/test_disagreements.py" "$T/test_comparison_evidence.py" "$T/test_claim_ledger_api.py" tldw_Server_API/tests/Claims/test_artifact_verification.py`. Require all green, including the original ledger scope tests. Commit the isolated selection and pair engine with its task.

### Stage 1 implementation notes

- `extract_positions` returns `Extraction(positions, searches)` instead of a bare tuple. Each search is `found`, `no_position` or `incomplete` with an omission count, so silence is only reported after a complete search.
- `relate` compares the pairs, supported findings first, and reports how many the 500-pair limit left unchecked. Use it instead of calling `compare` in a loop.
- Every usable source has its own `Evidence` with a single document. This narrows citations by construction and replaces the `attributed_passages` helper sketched in 1.6.
- All positions in a run answer the same question, so the normalized question is the proposition key. Measure and other scope differences still separate findings.
- Support needs a passage the judge quoted (`citations`). The report's `evidence` list is only the excerpt it was shown. Units set `requires_semantic_verification`; without it the engine shows the first 480 characters and lets quoted words settle a claim.
- The owner's scope decides which dimensions do not apply. A model reply such as "N/A" or "not specified" is a missing value.
- Yes and no positions are checked together with the question.
- Model replies go through `parse_first_json_container`, which refuses ambiguous or cut-off answers. The search is then incomplete, not silent.
- The verifier checks the finding, its direction and its size first. Each stated scope value is then checked against its own excerpt, shown beside the finding's excerpt so that another study in the same document cannot lend its scope (TASK-17058, chosen by the owner on 2026-12-22). Only confirmed values stay in `scope`, and `scope_passages` names the passages behind each. A passage counts only if the judge quoted the scope words themselves, not just the finding, and every number in the value must be in both quotes. Words are compared, not places, because the engine reports the first place it finds a quote.
- `scope_gaps` says why each other detail is unknown. `not_stated` means the whole source was read and does not give it. `not_confirmed` means the check refused it, or the answer about it could not be read. `not_checked` means there was no verdict: a source too long for one window, which may give the detail elsewhere, a failed, refused, throttled or timed-out model call, an unreadable reply, a spent quota, a statement over the limit, fewer than two sources with supported findings, or the local entailment model, which would judge each excerpt alone.
- Yes and no pairs do not need a unit or denominator (D3). For every other missing detail the owner chose a warning over a block on 2026-12-23 (TASK-17734). The [design](../../Design/research-workspace-structured-drafts.md) (D3) has the rule and its reason. In short, a detail that neither source states no longer blocks, and one that only a single source states still does, unless the other finding names it in its own words (TASK-17748). The same holds for agreement.
- `test_the_pair_rules_can_meet_the_release_gate_on_a_correct_reading` puts a hand-made reading of all 30 frozen pairs through the rules: 10 of 10 conflicts and no conflict label on the other 20. Before the change it was 0 of 10. It shows what the rules allow, not how well a model reads.
- A source is `incomplete` if the provider refuses it or fails on it, and the others continue. A spent quota also stops the remaining calls. The run fails only if nothing was checked.
- Units and sizes that differ only in upper and lower case, such as mW and MW, leave the pair unresolved.
- Limitations are kept, and marked with "…" if they exceed 1,000 characters.
- Scope is checked only when at least two sources have supported findings. The worst case is nine more calls per supported finding.
- **Known limit:** scope must be stated in the same 24,000-character window as its finding. In a longer source a missing detail therefore still blocks, so its pairs are often not settled (TASK-17743). The frozen pairs are too short to show this.
- Values whose text matches apart from case and spacing are equal. For any other pair of values, and for a detail that only one finding lists, one model call per pair of findings answers same, different or unclear (TASK-17748). The answers are stored with the run as `wordings`. An unclear answer leaves the detail unknown. If a call fails, the pair says that it was not compared (`not_compared`). Each relation lists in `settled` the details that only such an answer makes equal, and the screen shows them. A run makes at most 500 of these calls, one for each compared pair.
- Media claim hints from 1.6 are not used. They need Claims permission and cannot change what counts as support. Add them in Stage 3 if source-local extraction misses positions.

## Stage 2 · Private versions and editorial history (D4, D5, D6)

**Status** — Complete (TASK-17818), with entry points disabled. **Goal** — Reopen a comparison with its original findings, corrections and current authorization. **Success criteria** — Atomic compare-and-swap on both database engines, one receipt per operation, no transferred authority. **Tests** — Migration, collision, two-writer, replay, undo, recovery and export exclusion.

**Files** — Add `R/structured_drafts.py` for typed comparison versions and edits, `D/workspace_comparisons.py` for storage, `D/migrations/workspace_comparisons.py` for DDL, `T/test_comparison_store.py`. Modify `D/{workspace_store,schema_bootstrap,migrations/sqlite_steps,migrations/postgres_steps}.py`, `tldw_Server_API/app/core/DB_Management/ChaChaNotes_DB.py`, `tldw_Server_API/tests/DB_Management/test_chacha_structure_pins.py` and `tldw_Server_API/tests/Sync/test_research_studio_history_exchange.py`.

**Interfaces** — `store.read(workspace_id, comparison_id, current) -> Draft`, `store.apply(draft, edit, current) -> Receipt`, `store.install(reservation, completion, current) -> Receipt` and `store.resolve_positions(ref, current) -> tuple[Position, ...]`. The store derives the actor from the authenticated DB scope. `current` is a freshly resolved manifest. `Edit` is a strict union of split, merge, relabel, dismiss, undo and settlement-note commands.

- [x] **2.1** ADR-360 was accepted on 2026-12-22. Inspect the live parent key and schema pins again. Current heads are SQLite 105 and PostgreSQL 111. Allocate the next free steps at implementation time. First test a fresh database, upgrade of a populated workspace, failed upgrade rollback and missing owner policy through the repository fixture. Expect missing comparison tables.
- [x] **2.2** Implement one private head per workspace lifetime and comparison, immutable versions, append-only edits, reservations, candidates and receipts. Use an owner key in every relationship, composite foreign keys and deletion cascades. Force owner RLS on **all** new PostgreSQL tables and use the authenticated SQLite database. Wrap public DML in `@owns_chacha_checkouts`. Follow the existing migration registries and bootstrap validation. Reject a newer incompatible DB on rollback. Never silently downgrade.
- [x] **2.3** Test two independent actors with identical workspace, comparison and operation IDs. Inject failure between version creation, receipt and pointer advance. Race a correction against an installation. Enforce the revision check and source lock inside one transaction. Check the exact receipt after authorization and before rejecting a replay against an advanced revision.

```python
# Test fixture builds a two-source installed draft on each engine under the owner scope.
def test_correction_receipt_and_undo(store, draft, current, edit):
    from dataclasses import replace
    from uuid import uuid4
    from tldw_Server_API.app.core.Research_Workspace.claim_ledger import ReviewConflict

    first = store.apply(draft, edit, current)
    assert store.apply(draft, edit, current) == first
    with pytest.raises(ReviewConflict):
        store.apply(draft, replace(edit, reason="different intent"), current)
    changed = store.read(draft.workspace_id, draft.comparison_id, current)
    assert changed.revision == draft.revision + 1
    assert changed.machine == draft.machine
    undo = changed.undo_command(first.event_id, operation_id=str(uuid4()), reason="Restore grouping")
    store.apply(changed, undo, current)
    restored = store.read(draft.workspace_id, draft.comparison_id, current)
    assert restored.groups == draft.groups and restored.revision == draft.revision + 2
```

- [x] **2.4** Require an explicit reason on structural changes. Validate all IDs belong to this run, partitions are disjoint and exhaustive, and a merge has at least two distinct groups. Record original and effective labels separately. Undo targets the latest applicable edit and never rewrites history. Distinguish authored settlement notes from generated suggestions. Reject a stale downstream reference after any correction, dismissal or removal.
- [x] **2.5** Assert no private markers enter portable history, cloned workspaces, ordinary artifact exports, Jobs status or logs. Revoke after deletion, reject an old callback after recreation, test protected backup restoration and assert account purge removes all private rows. Run `python -m pytest -q "$T/test_comparison_store.py" tldw_Server_API/tests/DB_Management/test_chacha_structure_pins.py tldw_Server_API/tests/Sync/test_research_studio_history_exchange.py`. Commit the storage layer with entry points still disabled.

### Stage 2 implementation notes

- The schema steps are SQLite 106 and PostgreSQL 112. Recheck these numbers before landing. The DDL is in `D/workspace_comparison_schema.py`. It shares its owner policies and checks with the ledger through `D/private_workspace_schema.py`, and both stores share the owner and workspace guard in `OwnerStore`.
- Five tables: heads, operations, runs, versions and candidates. One operations table holds reservations and edit receipts, and one versions table holds a row for every revision, whether a run or an edit.
- `reserve`, `bind`, `stage` and `install` carry a run. `stage` returns the `Completion` that `install` takes. A reservation and its staged result expire after 24 hours. A staged result may be at most 4 MiB.
- Dismiss hides a group. Relabel changes one compared pair. The first machine view has one group for the question.
- Undo takes back the latest edit still in effect in the current run. There is no redo.
- A new run replaces groups and labels. The owner's settlement note stays if the question is the same, and a blank note removes it. Generated suggestions are never stored as the owner's note.
- A reused revision number could let an old tab or job write after a restore, so a restore moves revisions to the current time.
- Reading compares documents, revisions, digests and coverage, not link versions. The link version is stored, but it also moves when any source is added, reviewed or reordered. This is a ruling on D4. Reading needs the same sources and coverage. If only the policy changed, the draft is readable and marked `outdated`. Installing needs the same documents and the same policy. New sources that were not part of the comparison do not affect it.
- Soft deletion closes the head and hard deletion removes every row. Permanent workspace deletion now also removes saved artifact versions, which it used to leave behind.
- Restoring a backup closes every ledger and comparison head on both engines, because the restored sources may not be the ones that were checked. ADR-359 asked for this too and it was missing. On PostgreSQL it runs right after `pg_restore`. If it fails, the restore reports an error and says that the data was already replaced. A bare `pg_restore` skips it, so the admin guide points to the helper script.
- No account erasure path removes workspaces yet, so private children stay until the workspace is deleted. This has its own task.
- Listing, deleting and superseding comparisons belong to Stage 3. `failure_code` is reserved for it.
- A comparison closed by a restore can be run again from its ID and revision. Stage 3 must offer its question, sources and settlement note for that, because reading stays closed until the new run is installed.
- For the Stage 3 worker: an unexpected failure during scope checks arrives as an `ExceptionGroup`. Expired staged results are removed when the owner stages again or the workspace is deleted, so the bounded scan in 3.4 must also remove them.

## Stage 3 · Owner API and Jobs (D1–D5)

**Status** — Complete (TASK-17738), switched off by default. **Goal** — Submit a bounded, explicitly requested comparison, observe progress and reopen the exact saved revision. **Success criteria** — Only an authorized successful attempt advances the expected head. No passage or rationale leaks through status. **Tests** — Owner isolation, admission replay, lost response, cancellation, late result, concurrent edit, permission loss and live content drift.

**Files** — Add `A/{schemas,endpoints}/workspace_comparisons.py`, `R/comparison_jobs.py`, `tldw_Server_API/app/services/workspace_comparison_worker.py`, `T/test_comparison_api.py` and `T/test_comparison_jobs.py`. Modify `A/endpoints/workspaces.py`, `tldw_Server_API/app/services/research_workspace_output_jobs_worker.py` and `T/test_output_jobs_worker.py`. Register the route policy under [ADR-018](../../ADR/018-resource-governance-endpoint-policy-and-route-map.md). Follow [ADR-080](../../ADR/080-chacha-postgres-checkouts-owned-by-entry-points.md) and [ADR-094](../../ADR/094-jobs-resource-admission-and-domain-publication.md).

**Interfaces** — Base `/api/v1/workspaces/{workspace_id}/comparisons`. Strict Pydantic inputs and allowlisted outputs. All IDs in routes identify workspace children. Reject client-supplied owners, model settings, evidence, verdicts or approvals. All responses are private and non-cacheable.

| Method and suffix | Request and result |
| --- | --- |
| POST `/preflight` | Explicit ordered source IDs. Return safe coverage, exclusions, truncation, whether a run is possible, cost warning and a server-computed selection fingerprint. No inference. |
| POST base | Question, source IDs, optional scope, fingerprint, operation UUID, optional confirmed run target with expected revision. Return 202 with opaque comparison, operation and Jobs IDs. |
| GET `/operations/{operation_id}` | Owner-only receipt. Show queued, running, awaiting installation, installed, failed, canceled or superseded independently of the Jobs terminal state. |
| GET base and GET `/{comparison_id}` | Page authorized summaries and open the latest private version respectively. Resolve live documents before exposing protected details. Return safe stale status without positions, old labels, private prompts or history on drift. |
| POST `/{comparison_id}/edits` | Strict edit, expected revision, operation UUID and reason. Return the committed revision and event ID. |
| GET `/{comparison_id}/history` | Page authorized events in revision order. Apply the same freshness guard as detail. |
| DELETE `/{comparison_id}` | Expected revision and operation UUID. Retire the comparison and cancel pending installation. Retain a minimal replay receipt for the bounded retry window. |

- [x] **3.1** Adapt the ledger API's isolated authenticated app, real SQLite Jobs leases, PostgreSQL parameterization and stubbed judge. Verify 401 missing identity, 412 mismatched expected user, 403 lost Media permission, opaque 404 foreign comparison, 409 stale fingerprint or revision, 422 insufficient inputs, 429 exhausted quota. Test malformed inputs and denied reads before lookup by observing zero model and Jobs calls.
- [x] **3.2** Write the admission and binding tests. Start with an owner, two usable selected associations and a third unselected sentinel. Replaying the exact operation returns the original job UUID. Changing the question conflicts. Only the original attempt can install. Keep both the question and source IDs out of Jobs payloads.

```python
# In T/test_comparison_api.py, client is the authenticated TestClient for workspace "real".
def test_exact_comparison_admission(client):
    from uuid import uuid4

    base = "/api/v1/workspaces/real/comparisons"
    ids = ["left", "right"]
    preview = client.post(base + "/preflight", json={"source_ids": ids})
    assert preview.status_code == 200 and preview.json()["can_run"]
    command = {
        "source_ids": ids, "question": "How did output change?",
        "scope": {"measure": "tasks per hour"}, "operation_id": str(uuid4()),
        "selection_fingerprint": preview.json()["selection_fingerprint"],
    }
    first = client.post(base, json=command)
    assert first.status_code == 202
    assert client.post(base, json=command).json()["job_uuid"] == first.json()["job_uuid"]
    assert client.post(base, json=command | {"question": "Different?"}).status_code == 409
```

- [x] **3.3** Reserve intent and hash the canonical command and manifest inside the owner store. Admit `research_workspace.comparison` through the Jobs idempotent operation service with an owner-scoped key, opaque IDs, quota and bounded replay window. Bind the UUID, handle admission timeouts with exact retry, expose status and use existing Jobs cancellation. Keep the previous head readable while a newer run is pending. Do not broaden the worker allowlist to arbitrary types.
- [x] **3.4** Implement `execute(job, jobs, db, media)` and `reconcile(job, jobs, db, media)` in `R/comparison_jobs.py`. Recheck account, reservation, owner, lease, scope and input fingerprints before loading. Close checkouts before inference. Verify per source, bound candidate pairs and stage private results. Report counts only. Reload the completed Jobs record and match job UUID, attempt, completion token digest, reservation and manifest. Recheck durable Media access, live evidence and the expected revision before atomic installation. Expire abandoned candidates. Recover missed callbacks using bounded scans and the same guard.
- [x] **3.5** Test deletion during inference, same-ID replacement, revoked permission, changed **uncited** input, worker crash, lease loss, partial extraction and a correction winning the race. Confirm a canceled, failed or superseded attempt leaves the old version untouched. Reopen without inference. Assert private sentinels are absent from Jobs, errors and logs, on SQLite and PostgreSQL and for every failure in this list. Run the following gates and commit the disabled service with rollback instructions.

```sh
python -m pytest -q "$T/test_comparison_api.py" "$T/test_comparison_jobs.py" "$T/test_output_jobs_worker.py" "$T/test_claim_ledger_api.py"
python Helper_Scripts/ci/rg_route_map_lint.py
```

### Stage 3 implementation notes

- `RESEARCH_WORKSPACE_COMPARISONS_ENABLED` switches the whole service and is off by default. While it is off, every route answers 404, queued jobs wait without calling a model, and nothing is installed. The worker reads the switch when it starts.
- **Rollback.** Unset the switch and restart. Saved comparisons stay in the owner's database and are readable again when the switch returns. A request that waits longer than 24 hours expires. The schema is not downgraded, so an older build refuses to open the upgraded database. Restore a backup made before the upgrade if you need that build.
- There is no `workspace_comparison_worker.py`. Comparisons run in their own loop of the output worker, so a long one does not hold up Studio outputs or rechecks. They share the worker module, admission, recovery scan and account check of Claim Ledger rechecks, in `workspace_claim_recheck_worker.py` and `R/claim_recheck_jobs.py`.
- Jobs holds the comparison ID, the operation ID, digests and counts. It does not hold the workspace ID, because an owner may choose a telling one.
- `DELETE /operations/{operation_id}` was added to cancel a run, because the generic Jobs cancellation would not end the request. Canceling ends the request first, so a run that finishes in the same moment is not installed.
- A crashed run fails and is not repeated, because a repeat would pay for the model calls again. The owner can ask again.
- One run may take 30 minutes. Each model call has the Claims engine's deadline of 60 seconds, its throttling and its usage record. A slow local model may therefore leave a long source `incomplete`. The other sources are kept.
- A source that is refused, over quota or unreadable is `incomplete`. A run fails if no source could be searched, or if the model gave no verdict on any finding. Otherwise its empty result would replace the owner's earlier findings and corrections.
- One failed check costs only that finding, which stays unverified, or that scope value, which stays `not_checked`.
- Canceling or deleting stops the model calls within about 5 seconds, plus the call in progress.
- An account may have one comparison waiting or running. Another request gets 429. All comparisons run one after another.
- A deleted comparison leaves its used IDs for 24 hours, so an exact retry gets the same answer. The question, findings and history are erased at once.
- The recovery scan covers 48 hours. The second day removes results left behind by requests that expired.
- **ADR-080.** A worker that gives its PostgreSQL connection back before the model runs has ended its own database operation. Saving the result needs a new one. Without it, every Claim Ledger recheck also failed on PostgreSQL. Both are fixed, and both have a test through the real worker function.
- **Lost writes.** `savepoint_transaction()` joins a transaction that an earlier plain read left open on PostgreSQL, and nothing commits it. Decisions, rechecks and comparisons could report success and save nothing. The private stores now use `transaction()`. The helper itself was fixed afterwards in TASK-17739.
- **Logs.** The Claims engine and the shared Claims model call logged a provider's message, and that message can quote the private prompt. They now log only the error type. This also protects rechecks.
- If the switch goes off between saving a result and installing it, the saved result stays private in the owner's database until the next run or until the workspace is deleted.
- An independent review found nothing critical and six important problems. All six are fixed, each with a test that failed first. What is left is in TASK-17740.
- Not covered: no real model was used, and Jobs ran on SQLite in every test. The switch must stay off until the evaluation in Stage 4 passes.

## Stage 4 · Studio comparison, handoff and evaluation (D1–D6)

**Status** — Built (TASK-17741), switched off by default. Step 4.6 is open. **Goal** — Review and correct the four-source example on desktop and mobile, then explicitly decide whether to launch more research. **Success criteria** — Corrections survive reload, source removal retires protected details, cancel sends no external request, automation stays off until an evaluated model passes. **Tests** — Component, contract, full-route and frozen-pair tests.

**Files** — Add `S/DisagreementExplorer.tsx`, `S/hooks/useWorkspaceComparison.ts`, `U/services/workspace-comparisons.ts`, `S/__tests__/DisagreementExplorer.test.tsx`, `E/research-workspace-comparisons.spec.ts`. Modify `S/{index,WorkProductTemplateChooser,ClaimLedger}.tsx`, `S/literature-deep-research-launch.ts` and `U/services/tldw/service-prompt-scope-error.ts`. Reuse `U/components/Option/ResearchWorkspace/EvidenceDrawer.tsx` only for authorized workspace targets. Keep the original compare-sources control and saved-table ledger flows intact.

**Interfaces** — A scoped client maps the Stage 3 typed responses to `preflight`, `submit`, `status`, `open`, `history` and `edit` calls with independent expected-user checks and an abort signal. The client discards late results on account, workspace, selection, revision or viewer change. Do not persist private responses in local storage. Use the server-validated position reference for future handoff.

- [x] **4.1** Write the workflow first. Seed the authenticated native workspace using the existing research-workspace spec pattern. Intercept the proposed API routes with the four-source example in the design, including distinguishable selected, usable, skipped and incomplete counts. Also test one usable source, denied reads, a late previous-account response, no material on this topic, truncated evidence and absent model capability.
- [x] **4.2** Add explicit entry from Studio and from the current contested ledger occurrence. Resolve the occurrence again, prefill an editable question and show the authorized source picker. No implicit submission. Make cost, omissions, manual comparison and cancellation visible. Loading an existing comparison never calls a provider. Render aligned source columns or stacked cards with exact quotes, citation locations, limitations, unknowns, tags, machine suggestions and reviewer decisions. Preserve coverage denominators across source, period, method and classification filters.
- [x] **4.3** Test split, merge, relabel, dismiss and undo with mandatory reasons. Reload after each operation. A rejected mutation keeps unsaved text only while the same owner and draft remain valid. On conflict reload the latest version and require a fresh decision. Verify keyboard navigation, live announcements, focus restoration and no horizontal page overflow. Use localized labels, dates and numbers.
- [x] **4.4** Test settlement-note provenance and editable preview. Cancel makes zero launch calls. Confirm exactly once using the revalidated source snapshot and a source-only `WorkspaceRunLaunch`. Stage returned research without changing the open result. The user must select imports for a fresh run. Keep the Stage 4 brief integration of the original roadmap hidden. Test a stale reference after a grouping change, both supported attributions in a valid handoff, retained uncertainty and zero inherited approvals.

```ts
// Assertions in the owner workflow after opening the seeded four-source comparison.
// The route fixture counts attempts to launch Deep Research in launches.
const explorer = page.getByRole("region", { name: "Compare evidence" })
await expect(explorer.getByText("Different population", { exact: true }).first()).toBeVisible()
await expect(explorer.getByText("Direct conflict", { exact: true }).first()).toBeVisible()
await expect(explorer.getByText("No position found", { exact: true })).toBeVisible()
await explorer.getByRole("button", { name: "Preview research" }).press("Enter")
await page.getByRole("button", { name: "Cancel" }).press("Enter")
await expect(explorer.getByRole("button", { name: "Preview research" })).toBeFocused()
expect(launches).toHaveLength(0)
```

- [x] **4.5** Run component and real-route workflows in Chromium at 1440 × 900 and 360 × 800. Verify the request guard rejects unexpected methods, extra parameters, path suffixes and cross-account access. Include a real server integration fixture with a stub judge separately from browser interceptions.

```sh
cd apps/tldw-frontend
./node_modules/.bin/vitest run ../packages/ui/src/components/Option/ResearchWorkspace/StudioPane/__tests__/DisagreementExplorer.test.tsx
TLDW_WEB_READY_CHECK=research-workspace TLDW_WEB_URL=http://localhost:18146 \
TLDW_WEB_CMD='bun run dev -- -H 127.0.0.1 -p 18146' \
./node_modules/.bin/playwright test e2e/workflows/research-workspace-comparisons.spec.ts --project=chromium --workers=1
cd ../..
```

- [ ] **4.6** Run the blinded evaluation below. Record failures and the manual fallback. Test 30 filter interactions over 500 locally loaded rows on a named device, aiming for p95 under 200 ms. Ask five users to distinguish the scope difference from the conflict. Target at least four correct. Record results separately from the classifier. Commit UI, workflow tests, owner guide and rollout evidence.

### Stage 4 implementation notes

- **Entry.** **Compare evidence** is in Studio under **Create output**, and on a contested ledger row, which fills in the question. Both are hidden while the server switch is off. Without a model the start is disabled, and the owner can still compare by hand.
- **Worker.** Comparisons run only in the output worker. If `RESEARCH_WORKSPACE_OUTPUT_JOBS_WORKER_ENABLED` is off, the capability answer says so and the screen warns before the start.
- **Privacy.** Private results are not saved in the browser. Switching account or workspace, removing a source or losing access clears them at once, and late replies are dropped.
- **Background refresh.** A refresh no longer disables the buttons or moves the focus. A press made during a refresh waits for it. If the server misses a check, the run and its **Stop comparison** button stay on screen and the check is repeated.
- **Typed text.** The note, a reason and an edited research question stay while the comparison is open, also when a source changes or another version arrives. A note changed elsewhere is shown before the owner's text replaces it.
- **Filters.** They hide rows instead of rebuilding them. In a production build on an Apple M5 Max under heavy load, 30 filter changes over 120 findings and 500 pairs took 86 to 103 ms at p95 in four runs. The first version took 438 ms.
- **Pairs** are shown in the order of the sources, because the server's order can differ between runs.
- **Browser evidence.** The 12 browser tests pass against a production build, with the main workflows at 1440 × 900 and 360 × 800. The whole job also passed at both sizes against a real server with its own worker, SQLite and a stub model. That included one confirmed research start, a stopped run started again, two lost status checks and no request to an outside address. The scripts for the real-server run are not in the repository.
- **Review.** An independent review found nothing critical and five important problems: a stopped run could not be started again, one lost check hid a paid run, two ways to lose typed text, and no focus on an opened comparison. All five are fixed, each with a test that failed first. What is left is in TASK-17740 and TASK-17742.
- **Branch review.** A second independent review of the whole branch found nothing critical, 10 server findings and 15 screen findings. All are fixed, each with a test that failed first. A background read no longer takes typed text, focus or passages away. "Compare again" repeats the same request after a lost reply. The source drawer opens at the cited passage, because the preview route now accepts `start_char`.
- **Not done.** Step 4.6 is open. A real model was measured on the 30 frozen pairs and missed the gate by one conflict (run 2 below). A release needs a model that passes on new pairs (TASK-17749) and the five-person check. The switch stays off. TASK-17734 (missing details) is decided and built. TASK-17740 comes before the switch is turned on.

## Evaluation and release record

The [frozen corpus](../../../tldw_Server_API/tests/Research_Workspace/disagreement_pairs.json) contains 10 direct conflicts, 10 context differences and 10 insufficient cases labeled `unresolved`. The order is mixed. Hash `97263f884d6ff7d00e7f555a7502038d60cf0b5f3fad519ff517f149690e57e5`. It covers the three synthetic studies, silence, measurement and denominator differences, ambiguity, explicit negation and an embedded instruction. Use separate development cases for tuning. Include positive agreement in the pure rule and workflow tests. The 30-pair release set has no agreement stratum.

Use [the scorer](../../../tldw_Server_API/tests/Research_Workspace/disagreement_eval.py) at the test boundary. A future adapter has signature `predict(question: str, left: str, right: str) -> str`. Give it the two texts and question only. Do not expose labels, IDs, tags, explanations or filenames to inference. Require a returned record for each pair. Log provider, model revision, policy version, fixture hash, failures and confusion counts locally. No real end-to-end accuracy claim follows from testing this scorer with synthetic predictions.

```python
from tldw_Server_API.tests.Research_Workspace.disagreement_eval import evaluate, inputs

def measure(predict):
    outputs = []
    for pair in inputs():
        label = predict(pair["question"], pair["left"], pair["right"])
        outputs.append({"id": pair["id"], "label": label})
    return evaluate(outputs)
```

- [ ] Require at least 9 of 10 true conflicts and **zero** conflict labels on the other 20. Record all errors, including agreement versus insufficient. Incomplete evaluation, duplicate predictions, unknown labels or failure keep automated suggestions disabled. The manual view remains usable.
- [ ] Separately require no leaked restricted fields, no unaccounted mappings, no authority transfer and no stale installation. Run the original Studio, Ledger, Sync and export suites. No threshold can excuse an access failure.
- [ ] Roll out behind separate owner capability and suggestion switches. To roll back, withdraw new submissions, fence installation and recovery, cancel or drain outstanding work, then hide the UI. Retain protected records and replay fences under the accepted retention rules. No down-migration on a live database.

**Run 1, 2026-12-23: failed, stopped early (TASK-17744).** Local model Muse-Glimmer 1.5 30B Q8_0 through the custom OpenAI provider, temperature 0.1, rules `comparison-v4` (policy `2ac46be032d7…`), fixture hash as above. 16 of 30 pairs were labeled. By then the gate could no longer be met, and the cause was clear, so the run was stopped.

| Expected | Direct conflict | Different context | Not settled |
| --- | --- | --- | --- |
| Direct conflict (6) | 1 | 3 | 2 |
| Different context (4) | 0 | 4 | 0 |
| Not settled (6) | 0 | 2 | 4 |

- No false conflict. Every error: pairs 02, 05 and 15 (conflict, labeled different context), 04 and 06 (conflict, labeled not settled), 03 and 11 (not settled, labeled different context).
- 02, 05 and 15: the sources word the same detail differently. 06: one reply said yes and the other increase, and only one listed its method. 04: the model found no position in one text.
- An earlier attempt gave no usable result. The prompt never named the reply fields, so every direction was unknown. A test now covers that.

**After run 1** the rules changed (TASK-17748). They were tuned on ten separate [development pairs](../../../tldw_Server_API/tests/Research_Workspace/disagreement_dev_pairs.json), but what to change came from errors on the frozen pairs. **The frozen set is therefore no longer an independent test.** A release decision needs new pairs that nobody has tuned on.

**Run 2, 2026-12-23: failed by one conflict (TASK-17744, TASK-17748).** Same model, provider and temperature, rules `comparison-v5` (policy `de33bb16bb45…`), same fixture hash. All 30 pairs were labeled in one run. The rules did not change during it.

| Expected | Direct conflict | Different context | Not settled |
| --- | --- | --- | --- |
| Direct conflict (10) | 8 | 0 | 2 |
| Different context (10) | 0 | 8 | 2 |
| Not settled (10) | 0 | 3 | 7 |

- **Gate:** no conflict label on the other 20 pairs, as required. 8 of 10 conflicts found, 9 are required.
- **04, 19 and 30** (labeled not settled): the model found no position in at least one text. 04 and 19 ask whether an entrance *stayed* open and the text says it *was* open at 10:00. 30 asks whether two readings conflict, which no single document can answer.
- **22** (conflict, labeled not settled): both sources give a comparator that the check did not confirm.
- **03, 11 and 23** (not settled, labeled different context): the model called a detail different where the vague text only leaves it open.
- The Mac was busy, so the run allowed 15 minutes per call. The app itself stops a custom provider after 120 seconds (TASK-17740), so the same comparison in the app could have left more pairs open.
- The ten development pairs gave 9 of 10 right labels under the same rules. Pair dev-08 (not settled) was labeled different context, the same kind of error as 03, 11 and 23. An earlier repeat had it right, so labels can vary between runs.
- **The rules changed once more after this run.** The branch review found three errors, so the rules are now `comparison-v6`. A detail counts as "not stated" only after a complete answer from the model. A pair whose subjects could not be compared stays not settled. Only a whole placeholder such as "not reported" counts as missing. The last two can only take a conflict label away or keep a detail that was dropped before. No model has been measured under `comparison-v6`. TASK-17749 does that before the switch goes on.
- This set was seen before the rules changed, so 8 of 10 is a regression result, not an estimate for new documents.

**Current evidence** — TASK-17817 covers the dependency review, proposed ADR and test harness only. The initial run had 11 passing dependency checks and six missing-scorer failures. All 17 passed with the test assets in place. The regression run passed 207 tests and two subtests, including verifier, FVA, adjudication, Research synthesis, Ledger, worksheet and Studio history exchange suites. The eleven planned Stage 1 cases separately reproduced the missing interfaces. No classifier, provider benchmark, migrations, API, Jobs registration, user trial or browser feature has shipped in this task.
