# PR #3071 Latest Dev Integration

**Task**: TASK-15568.1. Preserve the existing PR, human Change summary, and both parents' behavior. Do not arm the queue or merge without current required checks, trusted license, and native acceptance.

**ADR check**: ADR required: no. This integration keeps existing runtime, migration, and CI rules; use ADR-059 for task tracking and ADR-063 for queue operation. Any durable rule change requires a fresh assessment.

## Stage 1: Bind and isolate the inputs
**Goal**: Integrate the exact published PR head with an independently verified dev tip without rewriting history.
**Success Criteria**: Both GitHub APIs and explicit refs agree; dedicated worktree created; all conflicts enumerated.
**Tests**: Compare the two tips and compute a three-way merge preview outside the worktree.
**Status**: Complete (`0f57213c87` and merge parent `f6e5b560f1`; the five-path advance from `dce61a70cb` did not change any of the 60 conflicts).

## Stage 2: Resolve and review the conflicts
**Goal**: Preserve both chat database upgrade paths, backend and frontend behavior, and dev's workflow routing.
**Success Criteria**: Resolve and review each conflict against the merge base and both tips. Do not modify other owners' task records.
**Tests**: Run the official RAG and workflow contract tests; inspect migration registry order, fresh schema, route and request ownership, and generated artifacts.
**Status**: Complete locally. All 60 conflicts are resolved in the checkpoint, and the reviewed ten-path follow-up from dev `9c039f852` integrated without conflicts. The reviewed migration, stream shutdown, scheduler, Research recovery, and workspace route corrections are qualified in their focused scopes. Explicit workspace links retain workspace actions and the tutorial, while plain and Agent chat retain their existing shell and help. The smoke fixture now opens an explicitly selected workspace via its normal reads; its browser execution is still pending.

## Stage 3: Qualify and publish
**Goal**: Bind verification to a complete candidate and publish only a normal fast-forward on the original PR branch.
**Success Criteria**: Run the official isolated migration and scoped chat/UI checks, schema generation, quality and source preflight. Verify the actual current refs and unarmed queue state immediately before publication.
**Tests**: Use the repository's provider-free finite cases, official isolated PostgreSQL fixture, and normal contract/security/lint commands. Do not weaken deadlines, preflight, or gate selection.
**Status**: In Progress. Workflow contracts: 446 passed; shard coverage: no new unassigned files. The first complete migration selection passed 100 cases against the official isolated PostgreSQL fixture and SQLite. Focused chat runtime and scheduler: 27 passed. Shared UI: 1,600 passed across 26 files; the original eight timeouts and missing-dependency collections remain a distinct failed execution. VN Assets: 265 passed in mocked UI. Canonical shell checks: 94 shared and 84 frontend cases passed, plus 9 help-launch tests. The latest-dev Persona/Hub policy selection passed all 83 cases, and its canonical OpenAPI drift check passed without changing the fingerprint or path union. All 11,610 runtime inputs from that selection match the integrated worktree. An unfiltered Bandit comparison found no new non-assertion finding in the 40-file scope; Ruff found no new finding against both parents. The three incoming Python modules had zero Bandit findings; final targeted frontend lint had zero errors and one warning. Typecheck, the production host build, token sync, and unchanged bundle budgets passed on 8,710 exact build inputs (8,709 tracked and one private generated type). The initial sandbox port denial and subsequent private dependency tracing warning are retained; the final standalone build reported no missing files across 167 trace manifests and was not served. Normal preflight passed on 540 staged PR paths before the follow-up dev merge. A latest-dev migration rerun, final whole-diff preflight, and publication are pending.

## Stage 4: Verify hosted and native acceptance
**Goal**: Establish all acceptance on the final published head before normal landing and owned cleanup.
**Success Criteria**: Real required and owning jobs plus the trusted license status and native acceptance pass. Keep the PR unarmed while a requirement is missing. Do not bypass Actions policy or run new native inputs on consumed authorization.
**Tests**: Check exact-head GitHub runs, actual jobs, review threads, and applicable acceptance records.
**Status**: In Progress. The original trusted audit failed before starting. The approved single-workflow event policy is active; the exact next published head still needs a genuine audit result. No required ruleset changed and no trusted status was posted manually. Native acceptance is not established.

### Latest Dev Follow-Up

The completed local checkpoint `55944986b1` preserves the reviewed `9c039f852` union. Its supplemental migration rerun and workflow replay ended without a final result; the exact interrupted test container was removed, and raw evidence was retained. No part of either incomplete run counts toward qualification.

Dev `5dc32728d` adds the conversation scope epoch and still-unbound Workspace tool revision at the same version numbers as the unpublished reconciliation. Preserve dev's steps and both parents' historical catalogs. Append reconciliation after dev's terminal versions, and verify new upgrades from SQLite 91 and PostgreSQL 97 preserve stored epochs, revision stamps, and durable chat data. The existing same-version and earlier-parent coverage remains. This extends the established migration sequence and does not change a durable policy (ADR-021, ADR-059 and ADR-063 still govern). No Actions policy or native session changes.

The five new conflicts are resolved. SQLite now validates the review index in the same transaction that writes the new version. The new rollback test failed before the repair and passed afterward; all five focused SQLite cases passed. The first integrated database run had 58 passes, four historical Study fixture failures and one temporary PostgreSQL connection setup error. The corrected fixture initializes at the historical schema instead of relabeling a current database. Eight final targeted cases passed with no errors or skips: four PostgreSQL lineage cases and four Study upgrades across both engines. The exact disposable containers were removed; the original failed results were retained.

All 535 workflow contracts passed after removing the duplicate consolidation-test assignment across five matrix definitions (six jobs), with no missing shard assignments. The connected authentication and tool-preview selection passed 83 cases; chat and scheduler passed 27. Manual review verified that preview stays unmounted and that the migration preserves dev's original revision steps. Canonical OpenAPI and the earlier frontend build inputs are unchanged. Final lint and Bandit comparisons found no new lint or non-assertion findings. Preflight passed on 591 files and the updated branch was published normally as `38be8425d7` using dev `5dc32728d`.

### GitHub Actions Workflow Size

The published commit's `ci.yml` run 48614409625 stopped before jobs because GitHub rejects workflows over 500 KB. Its file was 527,287 bytes (dev was already 523,426 bytes). Four repeated shard path strings now use existing YAML anchor syntax. The file is 484,784 bytes, and the complete parsed workflow is identical, including every test path, trigger, and permission. The exact byte-limit regression failed on the original file and passed on the compressed version. Normal follow-up preflight and hosted verification are required. The separate trusted audit startup failure remains an Actions policy issue; neither policy nor required status was changed. Native acceptance remains open.

## Stage 5: Latest dev and opted-in hosted E2E
**Goal**: Preserve both histories while updating the existing PR and triggering its actual trusted audit and both supported hosted E2E lanes.
**Success Criteria**: Publish the reviewed, qualified union normally with `run-e2e` attached; verify the actual audit, required CI, and owning E2E jobs on the exact new head. Do not arm or land it before native acceptance.
**Tests**: Check the shard matrix and changed-file routing, reproduce and fix the merge-only fixture and policy issues with finite mocks, verify canonical OpenAPI, and run normal preflight.
**ADR check**: No new ADR. The update retains the existing credential policy, citation modes, migration catalog, and merge requirements. ADR-059, ADR-063, and ADR-086 govern those boundaries.
**Status**: In Progress. The staged merge with `abf356d739` combines three paths and takes 76 incoming paths verbatim before scoped corrections. The `run-e2e` label is attached. Policy 29318 targets only `.github/workflows/frontend-license-gate.yml`; GitHub refused replay of the original startup failure, so the audit must run from the real PR update.

The first private tests lacked a Git index and placed SQLite fixtures outside their approved root. The original errors were retained; the corrected environment uses a private index and temporary fixture root. The merged Persona fixture now supplies the ordinary chat state without changing its off-loop assertions. Duplicate full-suite arguments were removed without changing any unique selector, and a backend-path rename now reaches the embedding scanner. Both CI regressions failed on the old code; the corrected 539 contracts and shard coverage passed. Focused RAG checks reproduce and correct warm-cache admission and `continue` citation behavior while retaining the citation report and explicit decline.

Character exemplar mutations keep the existing row and index ordering within a serving loop, scoped to one collection. The worker remains owned through cancellation; unrelated collections can proceed. Three finite tests verify delete ordering, cancellation, and collection independence. This does not claim cross-process serialization. The combined candidate passed 81 mock-bounded runtime cases and 539 CI contracts; OpenAPI matches the committed fingerprint and path union. No frontend build inputs changed, no real services were used for these cases, and hosted/native acceptance remains separate.

Dev advanced before publication. The qualified `abf356d739` union was preserved as `3cfe29876a`, then merged with `f9caec1912` without conflicts. Fifteen incoming paths are byte-identical to dev; the RAG endpoint also retains the PR's request ownership changes. The connected selection passed 157 cases, including the actual in-process RAG parity checks. OpenAPI and the embedding scan passed, and Bandit and Ruff found no new findings in the latest delta. The CI contract inputs, frontend implementation, and database migration paths did not change in this follow-up. Hosted E2E, the trusted status, and native acceptance are still required on the published head.

### Hosted Pre-commit Follow-Up

`d1f14137e2` was published with `run-e2e`, and the trusted audit posted success. The later hosted pre-commit failure showed that the unchanged CI contract itself has a wider input boundary: it discovers RAG test files that reference `unified_pipeline`, including the newly repointed source-health test. Added that test to the existing classifier manifest, pytest selection, and required JUnit file list; the original guard, skips, and deadlines are unchanged. The exact assertion failed locally before the fix, then all 451 hosted contract selections and all six isolated source-health cases passed. Bandit reported no findings, and independent review found no actionable issue. Dev's `bb6ffbec43` follow-up is an unrelated task closure and stays byte-identical. The remaining hosted and native criteria still apply on the final head.
