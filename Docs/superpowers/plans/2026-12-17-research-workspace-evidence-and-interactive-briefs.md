# Research Workspace Evidence and Interactive Briefs Implementation Plan

> **For agentic workers:** Use superpowers:executing-plans for the tasks below. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Let authors check saved claims, compare disputed evidence and prepare a decision brief, then enable narrowly scoped publication.

**Architecture:** Extend the existing Research Workspace and its server artifacts. Claims supplies verification, Studio owns the author experience and Jobs runs long operations. Review authority and publication grants require separate design decisions before persistence.

**Tech stack:** FastAPI, Pydantic, existing DB Management adapters for SQLite and PostgreSQL, Jobs, React, TypeScript, pytest, Hypothesis, Vitest and Playwright.

**Spec:** [Product requirements, reviewed modules and acceptance cases](../../Product/Research_Workspace_Evidence_and_Interactive_Briefs_PRD.md) · TASK-17960 · Draft, 17 December 2026. The planning task covers these documents only. All implementation stages are unstarted.

## Global constraints

- Start from an integrated dev revision. Compare with the [inspected baseline](https://github.com/rmusser01/tldw_server/tree/c7148732543d30b94fafb59210cff99637819fb5). Confirm Studio projection, restoration, route guards and the actual table producer on that branch. The author's older checkout lacks dev's portable Studio history.
- Use the canonical three-pane shell. Owner-only writes. Keep review authority outside portable history. No new external telemetry. Viewing never runs a model or fetches external resources.
- Existing generated artifacts that fail verification stay rejected. No client state, uploaded report, Sync history, cluster label or old approval can authorize a new publication. Existing Media reviews remain independent.
- Work through DB Management, use authenticated owner context and the existing permission and rate limit dependencies. Keep endpoint request/response schemas typed, avoid logging source content and route exceptions through established error handlers. Use Jobs for user-visible work. Mock providers in tests.
- Each task below is a candidate reviewable change. Search and create or reuse a backlog-py task before editing, link the requirement IDs and design, record a failing test first, implement, rerun, review and commit only that scope. Record evidence in the task. Use a separate implementation tracker for execution. Keep this requested roadmap with the PRD.
- **ADR check. ADR required: no** for this planning change. ADR paths are [007](../../ADR/007-research-workspace-canonical-first-slice-shell.md), [145](../../ADR/145-research-workspace-calm-ia-evidence-integrity-and-server-first-persistence.md), [018](../../ADR/018-resource-governance-endpoint-policy-and-route-map.md), [080](../../ADR/080-chacha-postgres-checkouts-owned-by-entry-points.md), [094](../../ADR/094-jobs-resource-admission-and-domain-publication.md) and [113](../../ADR/113-revocable-recipient-share-library.md). Follow dev ADRs 165 and 166 linked in the PRD. **ADR required: yes** for the durable boundaries at 2A, 3A and 5A. Resolve the proposed design with the owner before committing to a schema or new access rule. Preserve existing decisions.

### How to read the file map

Paths below use `API` for `tldw_Server_API/app`, `T` for `tldw_Server_API/tests`, `UI` for `apps/packages/ui/src`, `RW` for `UI/components/Option/ResearchWorkspace`, `S` for `RW/StudioPane` and `E` for `apps/tldw-frontend/e2e/workflows`. “Add” denotes a proposed file. All proposed routes below are relative to `/api/v1`. These are design targets, not current endpoints.

| Stage | Depends on | Can release when | PRD |
|---|---|---|---|
| 1. Read-only ledger | Existing report and source preview | A real verified row survives save and reopen or the UI explicitly marks missing details | L1–L3 |
| 2. Reviewed ledger | 1 and review storage decision | An authoritative review survives reload and invalidates on change | L4–L7 |
| 3. Disagreement Explorer | 2 and structured draft decision | Selected sources can be compared, corrected and reopened without publishing | D1–D6 |
| 4. Private briefs | 2, 3 | A locked, reviewed comparison survives regeneration of a different section | B1–B5 |
| 5. Publication | 4 and grant decision | An authorized reader sees only the approved snapshot and a revoked reader cannot reopen it | P1–P4 |

## Stage 1. Read-only Claim Ledger

**Status:** Not Started
**Goal:** Make actual verification details visible before adding a new write path.
**Success criteria:** Display legacy and enveloped reports, count uncovered rows honestly, locate evidence and retain diagnostic errors.
**Tests:** Tasks 1A and 1B plus a saved table round trip.

### 1A. Establish the report contract and normalize it

**Files.** Inspect `API/core/Claims_Extraction/{artifact_verification,verification_report}.py` and `API/core/Research_Workspace/artifact_generation.py`. Extend `T/Claims/test_artifact_verification.py`. Add `S/claim-report.ts` and `S/__tests__/claim-report.test.ts`. Modify `S/TraceableArtifactDetail.tsx`.

- [ ] Capture a synthetic serialization using `ArtifactVerificationResult.to_dict()` with a row containing an explicit claim. Assert its unit IDs match the nested claim ID and the response contains no invented locator. Repeat with truncation. Use that format in the Vitest test below. First show the current detail component fails to display the nested row.
- [ ] Define `normalizeClaimReport(value: unknown, expected: readonly string[] | null): ClaimView`. Return `rows` with `unitId: string | null`, `claimId: string | null`, `text`, `status`, `evidence` and `issues` plus `unmappedUnits`, `coverageKnown` and the original verdict. Validate arrays and fields, never coerce a provider name or verdict to a claim. Return incomplete for ambiguous IDs. Keep unmapped claims visible.
- [ ] Compare the join in `UI/components/Flashcards/utils/error-taxonomy.ts`. Reuse the ID mapping pattern while preserving flashcard limits. Replace ad hoc counting in the detail component. Read the envelope first, fall back to direct reports and legacy text/status aliases. Reconcile `unitResults[].claim_ids` against `report.claims[].claim_id`. Treat unknown, skipped, capped, duplicate and truncated mappings as incomplete. Use expected row IDs derived independently of check results. Never infer all units from returned claims.
- [ ] Run the test and previous detail suite. Add cases for all nine statuses, empty reports, missing evidence, malformed input, flat claims, duplicate IDs, dates and cap metadata. Commit the adapter with the component regression.

```ts
const envelope = {
  verdict: "grounded",
  report: { claims: [{ claim_id: "data_table:row:1:c1",
    claim_text: "Output: 13%", status: "verified", evidence: [] }] },
  unitResults: [{ unit_id: "data_table:row:1", claim_ids: ["data_table:row:1:c1"],
    statuses: ["verified"], verdict: "grounded", metadata: {} }],
  metadata: {}
}
it("keeps the omitted row visible", () => {
  const view = normalizeClaimReport(envelope, ["data_table:row:1", "data_table:row:2"])
  expect(view.rows[0]).toMatchObject({ unitId: "data_table:row:1", text: "Output: 13%" })
  expect(view.unmappedUnits).toEqual(["data_table:row:2"])
})
```

### 1B. Deliver the owner view

**Files.** Add `S/ClaimLedger.tsx`, `S/__tests__/ClaimLedger.test.tsx` and `E/research-workspace-ledger.spec.ts`. Modify `S/{index,TraceableArtifactDetail}.tsx` and `S/hooks/useArtifactGeneration.tsx`. Inspect `UI/services/researchWorkspaceArtifacts.ts`, `UI/store/workspace-artifact-codec.ts`, `UI/services/workspace-artifact-persistence.ts` and `RW/EvidenceDrawer.tsx`.

- [ ] Test an owner opening a saved 12-row table with 10 checked rows. Require stable totals after filtering, a separate entry for repeated text, a focusable jump to the row and return focus on closing evidence. Mock a 422 with `detail.claimVerification` and assert no artifact save.
- [ ] Render the adapter in Studio detail. Keep the original row identity through the filters in `S/ArtifactModalContent.tsx`. Test blank rows, escaped pipes, a malformed table returned as a single check and a Literature Matrix of the same artifact type with no report. If parser outputs disagree, show the discrepancy and withhold exact row navigation. Feed validated, owner-scoped targets to `EvidenceDrawer`. Show document-only fallback and locked/unavailable evidence without attempting a global Media lookup. Clear stale data on account, workspace or revision change.
- [ ] Exercise generate → open → save → reload → inspect on dev. Trace native persistence separately from Sync projection. If the full report is unavailable after reload, display the reason and offer a recheck once Stage 2 is available. Do not widen portable field lists. Confirm native display for at least one saved supported fixture before enabling by default.
- [ ] Test at 360 px and desktop with keyboard navigation. Benchmark the PRD's 500-row case. Commit the ledger behind an owner-only capability. Disabling it restores the existing detail component.

## Stage 2. Durable owner review and rechecks

**Status:** Not Started
**Goal:** Bind human decisions to what the verifier checked.
**Success criteria:** Review cannot be forged, silently inherited after a material edit or lost to a stale writer.
**Tests:** SQLite and PostgreSQL integration, history isolation, mutation properties and worksheet fixtures.

### 2A. Establish server-owned review identity

**Files.** Add `Docs/Design/research-workspace-claim-review.md` and the resulting ADR. Add `API/core/Research_Workspace/claim_ledger.py`, `API/core/DB_Management/chacha/workspace_claim_reviews.py` and `T/Research_Workspace/test_claim_review_store.py`. Integrate through `API/core/DB_Management/chacha/workspace_store.py`. Check `API/core/DB_Management/research_studio_projection.py` and `T/Sync/test_research_studio_history_exchange.py`.

- [ ] Compare a workspace-owned review store with embedding in version metadata. Prefer separate private records because native artifact updates can advance the version and client metadata is writable. Record ownership, migration registration for both engines, purge and restore rules, backup behavior and retention of reviewer reasons. Invalidate on lost access. Keep private reports out of Sync, generic exports and clone payloads.
- [ ] Write failing tests for forged client metadata, two users with colliding IDs, replay, restore, deletion and stale decisions. Prove a forged “grounded” legacy report never acquires review authority.
- [ ] Implement the following logical records via approved migrations. Bind a server verification run to the actual saved content by rechecking that version. Reuse a producer result only if a trusted server record proves the identical input. Persist references and hashes where possible, resolve excerpts on authorized read. Do not hold DB transactions while calling a provider.

```text
Run        (owner, workspace, artifact_version, run_id, content_digest,
            selected_source_versions, policy_version, coverage, checked_at)
Occurrence (run_id, occurrence_id, stable_unit_key, claim_id, assertion_digest,
            context_digest, evidence_refs, evidence_digest, machine_status)
Decision   (run_id, occurrence_id, review_version, actor, action, reason,
            decided_at, previous_decision_id, operation_id)
```

- [ ] Make decision append and expected-version check atomic. Enforce one outcome per scoped operation ID, reject changed payloads under the same ID and retain history. Recheck artifact and source bindings before commit. Test transaction rollback and independent owners on both backends. Commit additive schema and store with downgrade/disable guidance.

### 2B. Review, correct and recheck

**Files.** Add `API/api/v1/schemas/workspace_claim_ledger.py`, `API/core/Research_Workspace/claim_recheck_jobs.py`, `UI/services/workspace-claim-ledger.ts`, `T/Research_Workspace/test_claim_ledger_api.py` and `T/Research_Workspace/test_claim_recheck_jobs.py`. Modify `API/api/v1/endpoints/workspaces.py`, `S/ClaimLedger.tsx` and its tests. Follow `API/core/Research_Workspace/output_jobs.py` for worker registration and status handling.

- [ ] Test the routes below with the existing owner, foreign user, expired workspace and removed source. Test two tabs sending the same expected version, retry after timeout, malformed identifiers and spoofed actor. Use the existing route permission and OpenAPI client generation workflow. Record route policy and rate limits.

```text
Base = /workspaces/{workspace_id}/artifacts/{artifact_id}
GET  Base/ledger?artifact_version_id=...            -> 200 run, coverage, rows, review versions
GET  Base/ledger/{occurrence_id}/history?run_id=... -> 200 authorized events
POST Base/ledger/{occurrence_id}/decisions          -> 200 decision, new review version
POST Base/ledger/rechecks                          -> 202 job_id, pinned input version
Decision body = {artifact_version_id, run_id, expected_review_version,
                 operation_id, action: approve|flag|reject|reopen, reason?}
```

- [ ] Require the authenticated owner. Return 409 for changed run, version or decision, 422 for impossible transitions, the established non-disclosing response for inaccessible resources. Derive actor and time server-side. Add reason, history and conflict reload to the ledger. Clear a previous sign-off on any invalidating action.
- [ ] Edit the underlying row in a new draft. Support removal, manual missed assertions and authorized evidence corrections. A changed assertion, header, unit, scope, policy, evidence or source invalidates all affected decisions. If stable matching is impossible, reset the whole ambiguous group. A pure presentation change may reference the previous decision with explicit lineage.
- [ ] Resolve source membership and content before dispatch and before storing results. Use the existing verification service on selected units. Record unsuccessful checks for review without accepting failed drafts. Fence canceled, stale and duplicate job completions. A failed attempt cannot replace the last good report or hide its stale state.
- [ ] Property-test reorder, duplicates and single-field mutations. Exercise the following proposed pure helper in `claim_ledger.py`. Rerun 2A and legacy Claims tests, then commit the review workflow.

```python
from unittest import TestCase


class ReviewCarryTest(TestCase):
    def test_changed_header_requires_review(self) -> None:
        # Tuple order is unit, assertion, context, evidence, source scope and policy.
        before = ("u1", "13", "percent", "e1", "s1", "v1")
        after = ("u1", "13", "people", "e1", "s1", "v1")
        self.assertFalse(may_carry(before, after, unique=True, restored=False))


def may_carry(before: tuple[str, ...], after: tuple[str, ...], *,
              unique: bool, restored: bool) -> bool:
    """Compare complete server-derived fingerprints after eligibility checks."""
    return unique and not restored and len(before) == 6 and all(before) and before == after
```

### 2C. Export private worksheets

**Files.** Add `API/core/Workspaces/claim_worksheet.py` and `T/Workspaces/test_claim_worksheet.py`. Modify `API/api/v1/endpoints/workspaces.py` and `S/ClaimLedger.tsx`.

- [ ] Create fixtures for CSV quoting and formula prefixes including leading whitespace, Markdown escaping, Unicode, denied evidence and changed permissions. Assert a rejected artifact still fails the existing artifact export check.
- [ ] Add owner-only `GET Base/ledger/worksheet?format=json|csv|md&run_id=...` with explicit allowlisted fields from L7. Serialize one authorized projection in all three formats, label draft state and bind to the requested version. Revalidate access at download. Keep `workspace_artifact_exports.py` unchanged.
- [ ] Compare all formats on the same fixture and rerun `T/Workspaces/test_workspace_artifact_validation.py`. Commit and enable after cross-owner tests. Roll back by disabling writes and downloads, retaining review history.

## Stage 3. Disagreement Explorer

**Status:** Not Started
**Goal:** Compare source positions without confusing different populations with conflicting findings.
**Success criteria:** Reproduce the PRD's three-study example and preserve reviewer corrections across reload.
**Tests:** Scope isolation, classification fixtures, correction history and explicit handoff.

### 3A. Resolve scoped positions and save comparisons

**Files.** Add `Docs/Design/research-workspace-structured-drafts.md` and the resulting ADR. Add `API/core/Research_Workspace/{structured_drafts,disagreements}.py`, `API/api/v1/schemas/workspace_comparisons.py` and `T/Research_Workspace/test_disagreements.py`. Extend `API/api/v1/endpoints/workspaces.py`. Inspect `API/core/Claims_Extraction/{claims_service,fva_pipeline,adjudicator}.py` and `API/core/Sync_Contracts/research_studio.py`.

- [ ] Decide how the current workspace store will retain private structured drafts, drafts' versions, block IDs and removal. Prefer explicit native types with server validation and no Sync enrollment initially. Verify that adding a kind cannot break existing exchange, restore, older readers or backup. If unsupported, keep writes disabled until the ADR specifies an isolated representation. Do not masquerade as an existing report type.
- [ ] Write selection tests with duplicate files, unrelated owner clusters, no Media claims, two conflicting sources, incomparable units, partial input and revoked access during execution. Assert no unselected passage reaches the model or UI.
- [ ] Define `POST /workspaces/{workspace_id}/comparisons` with `{question, source_ids, scope, operation_id}`. Resolve sources server-side. Require two distinct usable inputs. Return 202 and a scoped Jobs reference. Capture scope and source revisions. Recheck both at completion. Save a versioned comparison using the approved draft path.
- [ ] For each selected source, collect eligible claims and passage locators. Where absent, use scoped extraction on its selected text. Cluster links may suggest pairs. Pass only selected evidence to adjudication. If a helper expands retrieval outside the selection, bypass it and compare only the pinned documents. Validate every generated position against its own source. Treat missing locators as unresolved.
- [ ] Use the following conservative baseline for the classification function, then test date and methodology tags separately. No matching passage yields “No position found”. Store the original suggestion, context tags and supporting IDs. Commit the saved comparison with the selection tests.

```python
from unittest import TestCase


def classify(*, both_grounded: bool, comparable: bool | None,
             opposite: bool | None) -> str:
    """Classify one candidate pair after resolving its two source passages."""
    if not both_grounded or comparable is None:
        return "unresolved"
    if not comparable:
        return "context_difference"
    if opposite is None:
        return "unresolved"
    return "direct_conflict" if opposite else "agreement"


class ComparisonTest(TestCase):
    def test_opposite_numbers_for_different_cohorts(self) -> None:
        result = classify(both_grounded=True, comparable=False, opposite=True)
        self.assertEqual(result, "context_difference")
```

### 3B. Compare, correct and transfer positions

**Files.** Add `S/DisagreementExplorer.tsx`, `S/__tests__/DisagreementExplorer.test.tsx`, `UI/services/workspace-comparisons.ts` and `E/research-workspace-comparisons.spec.ts`. Modify `S/{index,WorkProductTemplateChooser}.tsx`, `S/literature-deep-research-launch.ts` and `API/core/Research_Workspace/disagreements.py`.

- [ ] Test the three synthetic studies, a silent fourth source, filters, keyboard comparisons, merge/split/undo and reload after a correction. Stub the research launch to prove no network request occurs before explicit confirmation.
- [ ] Display positions as aligned columns or stacked mobile cards. Show original quotes next to the interpretation and scope. Allow manual comparison even when inference is unavailable. Save changes with expected revision, reason and reversible group membership. Use `{comparison_id, revision, group_id, position_ids}` for handoff. Never mutate a global cluster.
- [ ] Preview the proposed question and selected inputs, stage incoming research, invalidate affected downstream references on change and require a new run to include new sources. Until Stage 4, expose only the comparison and research actions.
- [ ] Run the PRD's 30-pair evaluation with pinned inputs and record confusion counts and failure cases. Commit the UI. If automated labels miss the target, leave manual comparison enabled and disable automated suggestions.

## Stage 4. Private Interactive Briefs

**Status:** Not Started
**Goal:** Turn approved evidence into a useful interactive decision or comparison page.
**Success criteria:** The reader can filter evidence and inspect limitations, and edits have bounded effects.
**Tests:** Schema rejection, locked edits, stale revisions, accessible rendering and offline behavior.

### 4A. Draft, validate and regenerate a block

**Files.** Add `API/core/Research_Workspace/{briefs,brief_jobs}.py`, `API/api/v1/schemas/workspace_briefs.py`, `T/Research_Workspace/test_briefs.py` and `T/Research_Workspace/test_brief_jobs.py`. Modify `API/api/v1/endpoints/workspaces.py` and `API/core/Research_Workspace/structured_drafts.py`.

- [ ] Test invalid block types, executable content, missing or cross-owner occurrence IDs, fabricated references in warnings, duplicate IDs, oversized drafts and reordered locked blocks. Assert failed attempts leave saved content intact.
- [ ] Add a strict versioned model with extra fields forbidden. Use a discriminated union of the six block kinds from B2. Use plain text and server-resolved references. Proposed initial limits are 50 blocks, 100 rows per table, 10 columns, 500 characters per cell and 512 KiB serialized per brief. Reject rather than silently truncate. Check effective limits against existing storage and gateway constraints before enabling.
- [ ] Implement explicit planning and generation actions under `/workspaces/{workspace_id}/briefs`. Planning returns a proposed outline and source readiness. Generation consumes an approved outline revision and pinned references. Both use Jobs when a provider is involved. Provide a manual authoring path. Extract fresh assertions from generated content, compare to supplied occurrence references and create pending checks for any new wording, captions or values.
- [ ] Build the following optimistic edit contract. Resolve author, version and dependencies on the server. Validate a proposed replacement before showing the diff. Require explicit apply with the same guards. On concurrent changes return 409. Reject writes to locked blocks. Reuse Stage 2 review matching only when the full dependency fingerprint passes.

```json
{
  "brief_id": "b1", "expected_revision": 4, "operation_id": "edit-07",
  "target_block_id": "overview", "instruction": "Explain the cohort limitation",
  "preserve_block_ids": ["cohort-table"]
}
```

- [ ] Test that a stale generation result cannot modify any block, including after cancel and retry. Property-test that every non-target block is equal before and after, regardless of the supplied preserve list. Prove locks never prevent freshness invalidation. Commit the validator and draft workflow.

### 4B. Author and preview a brief

**Files.** Add `S/BriefEditor.tsx`, `S/BriefReader.tsx`, `S/__tests__/BriefReader.test.tsx`, `UI/services/workspace-briefs.ts` and `E/research-workspace-briefs.spec.ts`. Modify `S/{index,ArtifactModalContent,WorkProductTemplateChooser}.tsx`.

- [ ] Build a fixture with the three studies, a missing price date, a locked comparison and a pending recommendation. Assert the outline precedes generation, caveats survive filtering and unchecked content remains labeled.
- [ ] Implement audience, decision and restriction fields. Preselect reviewed evidence from the Explorer. Show coverage, missing inputs, limitations and dates, allow reordering, and require confirmation of the outline. Expose locks, per-block change review, restore as draft and direct links back to the ledger.
- [ ] Render the validated blocks using a closed component registry. No HTML injection, embedded code or remote resources. Keep filters and checklist state local. Show text equivalents, keyboard controls, focus return and mobile cards. Localize new UI text through existing namespaces. Use only a safe view model so the reader has no dependency on owner APIs.
- [ ] Test preview with networking disabled after load, no model configured, source loss during editing and restricted evidence. Run the moderated tasks in PRD section 7. Commit private creation and preview. Keep sharing controls absent until Stage 5 passes.

## Stage 5. Reviewed publication

**Status:** Not Started
**Goal:** Give a signed-in recipient access to one reviewed snapshot.
**Success criteria:** The preview and live response disclose the same allowed fields, and revocation stops subsequent reads.
**Tests:** Preflight truth table, permission matrix and two-account end-to-end workflow.

### 5A. Preflight and immutable snapshot

**Files.** Add `Docs/Design/research-workspace-brief-publication.md` and the resulting ADR. Add `API/core/Research_Workspace/brief_publication.py`, `API/api/v1/schemas/brief_publication.py`, `T/Research_Workspace/test_brief_publication.py` and `S/BriefPreflight.tsx`. Extend `API/api/v1/endpoints/workspaces.py`. Reuse `API/core/Workspaces/artifact_validation.py` only for the guards that apply.

- [ ] Resolve grant ownership, deletion, dependency revocation, retention, reader eligibility and snapshot storage. Compare an independent grant with extending workspace sharing. Require proof that a brief grant cannot authorize a workspace endpoint. Do not extend workspace tokens by inference.
- [ ] Test each blocker in isolation, then all combinations of changed source, unavailable passage, absent attestation, unsupported claim and revoked permission. Include the positive attributed disagreement and the negative unsupported synthesis. Assert the publication gate remains stricter than a client acceptance flag.
- [ ] Implement `POST /workspaces/{workspace_id}/briefs/{id}/preflight` returning blockers with links to affected blocks, warning labels and a recipient projection. Persist the actor's explicit attestation against the exact revision, reviewed occurrence set and audience. Recompute at publish. Use the following invariant on trusted state.

```python
from unittest import TestCase


def ready(*, accepted: bool, covered: bool, attested: bool,
          allowed: bool, eligible_occurrences: list[bool]) -> bool:
    """Each eligibility result includes support, review, freshness and mapping."""
    return (accepted and covered and attested and allowed
            and bool(eligible_occurrences) and all(eligible_occurrences))


class PublicationTest(TestCase):
    def test_empty_checks_are_never_ready(self) -> None:
        self.assertFalse(ready(accepted=True, covered=True, attested=True,
                               allowed=True, eligible_occurrences=[]))
```

- [ ] Publish only after checking revision, audience, live authority and operation ID again. Build a frozen allowlist of approved blocks, display dates, limitation text and permitted references. If conditions change while publishing, issue no readable grant. Never expose raw ledger, private reasons, full source paths, verifier prompts or client metadata. Commit behind a disabled publication capability.

### 5B. Grant, read and revoke

**Files.** Add `API/core/Sharing/brief_access.py`, `T/Sharing/test_brief_access.py`, `RW/SharedResearchWorkspace/SharedBrief.tsx` and `E/research-workspace-brief-recipient.spec.ts`. Modify `API/api/v1/endpoints/sharing.py`, `API/core/Sharing/workspace_deletion_hook.py` and `S/BriefPreflight.tsx`. Inspect `API/core/Sharing/{share_token_service,shared_workspace_access_service,share_audit_service}.py` for reusable checks.

- [ ] Exercise a recipient, unrelated account, expired grant, revoked grant, removed workspace, redacted source, old and new snapshot IDs. Try accessing chat, raw sources, history and exports with only the reader grant. Compare response field sets for preview and actual reads.
- [ ] Implement `POST /workspaces/{workspace_id}/briefs/{id}/publications`, authenticated `GET /sharing/briefs/{publication_id}` and owner-only withdrawal. A publication ID alone grants nothing. Use private, non-stored responses. Recheck both grant and permitted content on every read, including evidence. Deny when current authorization is uncertain. Never use a live workspace payload for rendering.
- [ ] Mark still-authorized historical content out of date when dependencies change. Keep reader content immutable and status separate. Notify the owner in Studio. New publication creates a distinct snapshot and grant. Record redacted audit events. Make revoke available even when publishing is disabled.
- [ ] Run two isolated browser sessions. Verify the recipient can compare, see the limitation and open only approved evidence. Revoke, refresh and assert denial. Rerun ordinary shared workspace and Chatbook tests. Commit only after the negative matrix passes. Roll back by disabling new grants and reads, preserving withdrawal and audit.

## Verification and release record

Run focused suites from the repository root. The first group exists on the reviewed checkout. The remaining commands target files introduced by each stage. Run individual new test files first to see the stated failure, then the corresponding group and adjacent suites. Use the repository fixtures for both engines and record unavailable coverage. No production provider or customer data is needed for automated tests.

```bash
source .venv/bin/activate
python -m pytest -q tldw_Server_API/tests/Claims/test_artifact_verification{,_properties}.py tldw_Server_API/tests/Workspaces/test_workspace_artifact_validation.py
(cd apps/packages/ui && bun run test TraceableArtifactDetail.test.tsx StudioPane.literature-workproducts.test.tsx)

# Stages 1 and 2
(cd apps/packages/ui && bun run test claim-report.test.ts ClaimLedger.test.tsx)
python -m pytest -q tldw_Server_API/tests/Research_Workspace/test_claim_{review_store,ledger_api,recheck_jobs}.py tldw_Server_API/tests/Workspaces/test_claim_worksheet.py

# Stages 3 and 4
python -m pytest -q tldw_Server_API/tests/Research_Workspace/test_{disagreements,briefs,brief_jobs}.py
(cd apps/packages/ui && bun run test DisagreementExplorer.test.tsx BriefReader.test.tsx)

# Stage 5 and regression
python -m pytest -q tldw_Server_API/tests/Research_Workspace/test_brief_publication.py tldw_Server_API/tests/Sharing/test_{brief_access,shared_workspace_recipient_security_matrix,recipient_library_api}.py
python -m pytest -q tldw_Server_API/tests/Sync/test_research_studio_history_{owner,exchange}.py
(cd apps/tldw-frontend && bunx playwright test e2e/workflows/research-workspace-{ledger,comparisons,briefs,brief-recipient}.spec.ts)
git diff --check
```

For each stage, run repository formatting, lint, type checks, OpenAPI drift checks for new routes and virtual-environment Bandit on changed Python paths. Add operator instructions for capability disablement and a user walkthrough under `Docs/` alongside the feature. Record commit, fixture, DB engine, test results, any skips, privacy checks, usability results and the disablement exercise in the implementation task. Keep downstream capabilities off if an upstream invariant fails. Never discard existing drafts or approvals as a rollback strategy.
