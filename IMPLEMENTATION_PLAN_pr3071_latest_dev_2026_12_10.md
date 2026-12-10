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
**Status**: In Progress. The trusted license workflow cannot start under the Actions event policy; no manual trusted status or settings change was made. Native acceptance is not established.
