# AuthNZ integration shard partition implementation plan

> **For agentic workers:** Execute inline with the executing-plans and test-driven-development skills. The coordinator owns independent review, Git/index/publication and hosted qualification; no delegation or local application runtime is authorized.

**Goal:** Give the observed Windows AuthNZ workloads separate job budgets while preserving every original test, fixture, assertion, prerequisite and admission rule.

**Architecture:** Partition only existing CI file owners. Retain the original function-scoped private database, app reload, real TestClient lifespan, auth/security checks and cleanup. The existing six-axis ownership contract remains the executable source of complete, nonduplicated coverage.

**Tech stack:** Existing GitHub Actions YAML, Python 3.12 standard-library source checks, installed pytest/PyYAML, and existing static/security tools.

**Spec:** Coordinator-approved TASK-2234 follow-up, recorded through backlog-py before source edits. Baseline workflow SHA256 `3627985e0ac4db5c05b26fe3d249cfe27b11ca5263c4df13d43d38a8a5b155c5`; contract source `65e67b8074708664a31a79eb1d22531201738286ecb221ffeda8b3041cfa4a54`.

## Evidence and limits

Native head `fcab5ada443c03e904d366677ff4676461fe6624`, run `47438334852`, workflow_dispatch, attempt 1. Windows 3.13 jobs `145413525522` (auth-integration-b-o, runner `1000990728`) and `145413527035` (auth-integration-s-z, runner `1000990748`) reached the existing 35-minute job cap. Complete annotations were bound before the coordinator consumed each log once. No new log/artifact/network read is authorized.

The b-o result was 112 passed, 92 skipped in 1797.32 seconds, followed by cancellation near job expiry. Its **top-50 duration subset only** includes chat-share setup 33 rows / 555.20s / maximum 20.13s, evaluation setup 14 / 219.42s / maximum 16.12s, character setup 2 / 36.68s / maximum 19.26s, and one character call of 22.79s. These are not whole-phase totals. In s-z, 54 cookie-module progress dots spanned 00:55:09–01:13:34 UTC; the next login module progressed at 01:13:55/01:14:36, then storage PostgreSQL skips and 50% overall progress at 01:15:39 preceded cancellation at 01:16:53. Neither observation proves a failed case, one slow startup phase or guaranteed partition fit. Log digests retained by the coordinator: b-o `95d85daa22a753d21c5c6ecf2a08e8cc17ab149709e5c6c9f2d454ea9b01a225`; s-z `15d54857739a328e2605e03ad087ae040cd63754b9e7435411d4c5af8f45035c`.

Current source rebuilds private SQLite state, bootstraps single-user auth, reloads the real app and enters/exits TestClient per requesting cookie case. Chat-share and evaluation fixtures reuse this function-scoped fixture. Startup warms OpenAPI before yielding. Historical Linux timings are context only and do not diagnose current Windows subphases.

## Global constraints

- Own only `.github/workflows/ci.yml`, `tldw_Server_API/tests/CI/test_required_workflow_contracts.py`, this plan and canonical TASK-2234.
- Apply the same file ownership across Linux 3.12/3.13, macOS 3.12, Windows 3.12 and both separate macOS/Windows 3.13 release jobs. Preserve the shared 3.13 shard anchor.
- Keep original commands, env, OS, PostgreSQL/security/admission rules, fail-fast, max-parallel, job timeouts (release 35 minutes), pytest 300-second limits (`signal` on Linux/macOS; `thread` on Windows) and every unrelated matrix member exact.
- Keep FFmpeg and PortAudio eligibility for both successors of the old s-z workload. Do not remove existing eligibility elsewhere.
- No application/test-body/fixture/assertion changes, added skips, timeout increases, SDK/provider/model/native imports, services, sockets, worker/loop/thread starts, installs, CI execution or Git/index/refs.
- Local qualification is restricted to pure, precollection-guarded contracts. Run no repository conftest or runtime collection. Record refusal guards, warnings, exact scope and raw Bandit findings without suppression.
- Preserve previous TASK-2234 description, AC/DoD and history. Keep hosted complete-owner/native fit OPEN.

## Ownership table

All paths below are under `tldw_Server_API/tests/AuthNZ/integration/`.

| Existing owner | New owner | Patterns | Current files |
| --- | --- | --- | ---: |
| b-o | auth-integration-b-d | `test_[b-d]*.py` | 7 |
| b-o | auth-integration-e-o | `test_[e-o]*.py` | 21 |
| s-z | auth-integration-single-user-cookie | `test_single_user_cookie_session.py` | 1 |
| s-z | auth-integration-s-z | `test_scheduler*.py`, `test_session*.py`, `test_single_user_[bl]*.py`, `test_single_user_claims*.py`, `test_storage*.py`, `test_[t-z]*.py` | 18 |

The original 28 + 19 files remain a 47-file union with one owner each. The new b-d/e-o jobs separate chat-share and evaluation cookie families. The dedicated single-user-cookie job separates that family from sessions-cookie tests in residual s-z. Other AuthNZ integration owners remain exact.

## Stage 1: Bind scope and strengthen the real contract

**Goal:** Preserve baseline bytes and record the official association before edits; make the original ownership contract reject the observed combined expensive families.

**Success criteria:** Add chat-share and sessions-cookie to the original four expensive-family checks; validate exact four-owner patterns while retaining every original coverage assertion. Update only necessary auth inventory and FFmpeg expectation literals. The unchanged workflow fails the strengthened original contract because six families still have four owners.

**Tests:** Run that exact contract body from an identical private copy of its source, without repository conftest, app/SDK imports or process/thread/loop creation. No production runtime executes.

**Status:** Complete.

- [x] Search existing ownership and associate official TASK-2234 before source edits.
- [x] Observe and retain genuine strengthened-contract RED against unchanged YAML.

## Stage 2: Partition the existing YAML owners

**Goal:** Implement only the ownership table and required FFmpeg extension.

**Success criteria:** Replace each of the five concrete b-o blocks with b-d/e-o, replace each concrete s-z block with the dedicated row plus residual patterns, and extend the existing FFmpeg condition with the dedicated cookie name. The sixth matrix consumes the unchanged shared anchor. No parser serialization or unrelated YAML formatting change.

**Tests:** Original strengthened contract GREEN; existing FFmpeg, auth inventory, AuthNZ unit ownership, matrix-size and release-axis contracts. Derive exact per-axis before/after matrix sizes and job delta; each remains at most 256. Perform a whole-byte inverse and parsed inverse, preserving every unrelated entry/command/env/gate.

**Status:** Complete.

- [x] Apply only the bounded YAML replacements after RED.
- [x] Verify complete affected pure contracts and exact ownership/counts.

## Stage 3: Prove refusal and preservation

**Goal:** Ensure the real contract rejects missing, duplicate and recombined expensive work without changing live YAML for controls.

**Success criteria:** For each of the six axes, private parsed-workflow mutations omit the dedicated file, duplicate it, recombine b-o, or recombine s-z. Invoke the actual contract with only its `_load` boundary replaced and restore it after every case. All other axis values remain unchanged, including the shared-anchor counterpart. Each mutation must raise the original coverage/separation assertion.

**Tests:** 24 explicit negative cases, positive real-YAML contracts, syntax, scoped baseline/current Ruff/Black/Bandit, canonical task-format check and inverse proofs. Guard against application/SDK imports, network/subprocess/native actions and thread/event-loop creation; report inherited warnings/findings honestly. Static tools may parse the touched Python source only.

**Status:** Complete.

- [x] Run real-consumer mutation controls and preserve their results.
- [x] Record baseline/current static/security evidence without suppression.

## Stage 4: Freeze for independent review and hosted qualification

**Goal:** Produce an exact four-path candidate, not a native acceptance claim.

**Success criteria:** Update this plan and canonical TASK-2234 with results and bounds, preserve old summary verbatim if replacing it, then freeze hashes/modes, source diffs, inverse evidence and guard results in a private manifest. Coordinator independently reviews actual bytes and any later index before publication/execution.

**Tests:** Final four-path fingerprints, original status/AC/DoD/history preservation, exact unrelated matrix/fixture/source fingerprints. Later hosted complete-owner jobs must finish inside unchanged budgets before claiming fit; local pure contracts cannot establish that.

**Status:** Complete for candidate handoff; independent review/publication/hosted qualification remain OPEN.

- [x] Freeze the review manifest and stop before staging/commit/publication.
- [x] Leave hosted fit and whole-suite/native qualification OPEN.

## Verification and handoff

Evidence directory: `/private/tmp/task2234-authnz-partition-kuwy566o`. The final manifest binds the actual four candidate paths and private controls; it is not a checked-in deliverable.

| Check | Result and boundary |
| --- | --- |
| Genuine test-first RED | Strengthened original ownership contract: **1 failed, 0.27s**, unchanged YAML. Exact failure was four distinct owners versus six expensive families. |
| First YAML GREEN | **6 passed, 2.18s**: ownership, FFmpeg prerequisites, full shard inventory, AuthNZ unit ownership, matrix admission and shared release axes. |
| Final exact-source pure qualification | **31 passed, 6.16s**, no warnings: those six original contracts, 24 negative mutations (four per axis) and one inverse/count proof. Earlier passing phases overlap these cases and are not additional coverage. |
| Refusal and isolation | Activated APPENV Python 3.12.13 with `-S`, installed pytest/PyYAML only, plugin autoload disabled, exact whole contract source copied outside the repository package, private config/confcutdir, no repository conftest and no timeout-thread plugin. Precollection import/audit/thread-start refusals reported zero violations and zero forbidden loaded modules. No app, SDK, provider, database, worker, event loop, socket, child service or model starts. Original CI 300-second limits remain unchanged: `signal` on Linux/macOS and `thread` on Windows. Local pure checks do not exercise either watchdog or application runtime. |
| Meaningful negative consumer controls | For every axis, missing or duplicated dedicated file fails the original one-owner assertion; recombining either old family preserves coverage but fails the six-family separation assertion. Mutate only a detached private job, assert other axes remain equal, call the actual contract through its fixed `_load` boundary, then restore the original loader identity. |
| Exact preservation | YAML whole-byte and full parsed inverses PASS, including every unrelated job/member, command, env, gate and prerequisite. Shared macOS/Windows 3.13 shard alias remains identical. Contract whole-byte inverse PASS; 77/80 definition ASTs remain exact, with only the three approved contract functions changed. All three original assertions within the AuthNZ ownership function remain exact; four assertions are added. Six connected fixture/helper/production source fingerprints remain exact. |
| Syntax and Ruff | Python 3.12 syntax PASS; Ruff 0.15.10 baseline/current **0/0**. |
| Black | Black 25.1.0, line length 120: baseline and candidate both exit 1 for inherited whole-file formatting differences. Newly added partition statements need no formatting edits; unrelated formatting is preserved. No blanket formatter pass is claimed. |
| Raw Bandit | Bandit 1.9.3 under static Python 3.11.13: baseline **436 LOW** (435 B101, one inherited B105); candidate **440 LOW** (439 B101, same B105). Four new B101 findings are the four explicit test assertions, not production security checks; none suppressed. **0 MEDIUM/HIGH, 0 errors**, private runner/negative controls add 16 LOW B101 and no other findings. Independent security review remains the coordinator's gate. |
| Canonical tracking | Official backlog-py only. Original task status remains In Progress. Original description, plan, existing AC/DoD/history and 212,465-character historical Final Summary remain intact; current follow-up disposition is appended to Implementation Notes rather than duplicating that large summary. |

Exact matrix cells and unchanged envelopes:

| Axis | Before | After | Job minutes | Max parallel |
| --- | ---: | ---: | ---: | ---: |
| Linux 3.12 | 220 | 222 | 60 | 20 |
| Linux 3.13 | 218 | 220 | 60 | 20 |
| macOS 3.12 | 193 | 195 | 60 | 20 |
| Windows 3.12 | 193 | 195 | 60 | 20 |
| macOS 3.13 release | 193 | 195 | 35 | 10 |
| Windows 3.13 release | 193 | 195 | 35 | 10 |

The change adds **12 matrix cells**, all axes remain at most 256, and the original fail-fast/admission/security conditions remain exact. This is a possible job-budget repair, not a claim that any hosted shard now fits.

Private harness corrections are retained honestly: the first 24 mutation controls rejected their damaged workflows but their own detail assertions failed because pytest rewrote native tuple assertion messages to strings (24 failed / 7 passed). Using `--assert=plain` preserves the original assertion objects; the subsequent 31-case run passed. A separate initial source-inverse script omitted the original trailing inline comment when using AST source spans; whole-line spans fixed that proof without changing candidate behavior. A passing intermediate run before the private source copy refreshed is excluded from final-candidate evidence. Only the final identical private copy is bound to the 31 passed / 6.16s receipt.

No Git/index/ref, CI dispatch/publication, evidence refetch, dependency install or runtime qualification occurred. Coordinator ACTUAL/index review and complete hosted owners remain OPEN.

Independent ACTUAL/source/security review cleared the ownership, prerequisites, inverses and 1210-to-1222 matrix-cell count. Its metadata correction identified the earlier broad "300/thread" shorthand: only Windows uses `thread`; Linux/macOS use `signal`. This plan, the latest official note and successor manifest now state the per-OS methods. No YAML/Python source changed and no tests were rerun for this wording correction; the existing exact-source 31-pass receipt remains the bounded evidence.

## ADR assessment

**ADR required: no.** This is another partition within existing complete-coverage and admission policy, not a new architecture, security rule or workflow gate. `Docs/ADR/README.md` was reviewed. Proposed ADRs 096/106/115 remain Proposed; no accepted ADR, ADR index or production policy changes.
