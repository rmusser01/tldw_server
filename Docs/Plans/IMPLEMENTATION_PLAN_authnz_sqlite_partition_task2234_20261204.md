# AuthNZ SQLite shard partition implementation plan

> **For agentic workers:** Execute inline with `superpowers:executing-plans`; the coordinator owns independent review, staging and publication. Preserve the already reviewed integration partition.

**Goal:** Give the unchanged AuthNZ SQLite workload two owners within the existing native CI envelopes.

**Architecture:** Replace the existing directory owner with the exact `a-l` and `m-z` file families in five concrete matrix definitions; the Windows 3.13 release job continues to consume the shared anchor. The real YAML contract enumerates the configured pytest filenames recursively and uses actual `Path.glob` semantics to prove nonduplicated coverage and independent owners.

**Tech stack:** Existing GitHub Actions YAML, pytest/PyYAML and Python standard-library `pathlib`/`tomllib`; no dependency or application changes.

**Spec:** Coordinator-approved TASK-2234 source-only proposal, recorded before edits in its canonical Implementation Notes. Prior integration plan: `Docs/Plans/IMPLEMENTATION_PLAN_authnz_integration_partition_task2234_20261205.md`.

## Observed boundary

The coordinator bound Windows 3.13 release `auth-sqlite` job `145413528748`, runner `1000990917`, to native `fcab5ada443c03e904d366677ff4676461fe6624`, full run `47438334852` / dispatch attempt 1. Dependency setup ran 01:10:22–01:16:26 UTC; the actual release shard test step ran 01:16:29–01:45:04, and the job completed cancelled at 01:45:09. Normal progress reached account-lock files, auth repositories, magic-link, membership and provider-scope families. No failed case or finish summary was observed. Annotation messages were not projected, so this plan claims neither an exact timeout annotation nor a sole slow subphase. The consumed log digest is `5e35ed16c3d7452dc97eb7f20539aa014c8793907ef35532926fe9b7b67e56a1`; no evidence is fetched again.

Current source contains 71 files: 43 in `test_[a-l]*.py`, 28 in `test_[m-z]*.py`, no overlap, unmatched filename or nested test file. Static definition counts are not collected case counts. Per-case private SQLite, app/lifespan, helper imports and cold setup remain intact. Neither proposed owner's hosted runtime fit is established locally.

## Global constraints

- Own only `.github/workflows/ci.yml`, `tldw_Server_API/tests/CI/test_required_workflow_contracts.py`, this unique plan and canonical TASK-2234.
- Preserve every already reviewed integration47 partition, its prerequisite wiring and the prior integration plan byte for byte.
- Preserve commands, markers, services, env, OS, dependencies, admission/security gates, fail-fast, parallel caps, results paths and artifacts. Keep 60-minute / 20-parallel PR envelopes and 35-minute / 10-parallel release envelopes; retain pytest's 300-second limit, `signal` on Linux/macOS and `thread` on Windows.
- Change no application, test body or fixture; add no skip, filter, timeout increase, cache or lifecycle shortcut. The full checkout still supplies imported helpers and fixtures from the other new file owner.
- Run only strict precollection-guarded pure contracts locally: no repository conftest, application/SDK imports, real loops/threads/sockets/processes, native execution, services, installs, browser, model or database starts. No network, evidence refetch or Git/index/ref mutations.
- Preserve TASK-2234 status, AC/DoD, old notes and historical Final Summary. Keep the prior four-file manifest historical and produce a successor binding both partition units.
- Keep the frozen Task13583 successor byte/mode exact. Independent ACTUAL/index review, normal publication and complete hosted owners remain coordinator-owned and OPEN.

## Stage 1: Associate, snapshot and prove the current owner is inadequate

**Goal:** Bind the reviewed source and add the real ownership guard before YAML changes.

**Success criteria:** Official TASK-2234 association precedes edits. Snapshot `ci.yml` SHA `9a0fac72816b4d133275ec7eee161b690f94b4101cb70e96af07c05a10727db9`, contracts SHA `9086a677f01dd34086857e5baa3cb0a0e92e0d2b20f3df3a7438ee47b354e71b`, prior metadata and frozen13583. Add `test_auth_sqlite_partitions_preserve_recursive_test_ownership`: derive its recursive universe from actual pytest `python_files`; use actual `Path.glob`, not slash-crossing `fnmatch`, for selected paths. The unchanged YAML must fail because all files still share one owner.

**Tests:** The exact newly added contract, from a byte-identical private source copy under the strict import/start guard, with real unchanged YAML. Preserve the failure and natural exit code.

**Status:** Complete.

- [x] Read/associate existing TASK-2234 and snapshot the prior source/manifest before edits.
- [x] Observe genuine old-YAML RED: 1 failed / 0.43s / natural exit 1 at the actual independent-owner assertion; the exact unchanged YAML still assigns all 71 files to one owner.

## Stage 2: Make the exact two-owner YAML change

**Goal:** Partition the existing workload without changing its execution semantics.

**Success criteria:** Replace exactly five directory rows with `auth-sqlite-a-l` / `test_[a-l]*.py` and `auth-sqlite-m-z` / `test_[m-z]*.py`; preserve the shared sixth anchor consumer. Replace only the retired owner in the existing broad auth/DB inventory assertion. No prerequisite mentions the retired name, so no setup change is needed. Real YAML must pass both the new contract and affected existing contracts.

**Tests:** New ownership guard plus existing broad inventory, integration-family separation, auth unit ownership, FFmpeg prerequisite, matrix cardinality and release-axis contracts. The new totals must derive to 1228 cells (223 / 221 / 196 / 196 / 196 / 196), maximum 223, with each axis increasing by one.

**Status:** Complete.

- [x] Make only the five literal row replacements and the necessary auth inventory literal update.
- [x] Verify real-YAML GREEN: seven affected/connected contracts passed in 4.14s, no warnings. Exact 71-file ownership and unchanged integration47 were checked under the strict import/start guard.

## Stage 3: Exercise refusal and preservation boundaries

**Goal:** Demonstrate that realistic coverage or owner damage cannot qualify.

**Success criteria:** Actual-consumer detached YAML mutations fail for missing, duplicated and retired/recombined owners on every axis. Private real-filesystem fixtures demonstrate new ordinary `a`/`m` filenames are covered while numeric, suffix-form and nested pytest files fail closed; do not mutate live YAML or application fixtures. Verify source whole-byte and parsed inverses to the prior reviewed source, old definition/assert AST preservation, original integration47 fingerprints, and all unrelated workflow fields.

**Tests:** Meaningful pure negative controls, exact inverse/count/anchor checks, syntax, scoped baseline/current Ruff/Black/Bandit and quality checks. No baseline/detector/suppression growth. Report inherited findings and local guard scope explicitly.

**Status:** Complete.

- [x] Run actual-consumer missing/duplicate/retired and future/nested controls.
- [x] Verify byte/parsed/AST inverses and scoped static/security checks.

## Stage 4: Freeze the combined successor for independent review

**Goal:** Hand off four exact follow-up paths with honest runtime limits.

**Success criteria:** Update this plan and official task without replacing historical text or criteria. Freeze exact bytes/modes/hashes and both partition fingerprints in a private successor manifest, referencing historical integration manifest `92909c843afd5278d92dbc3cc928f571f5dcc619d87dceb03f1ef5a187993a14`. Verify old integration plan and Task13583 remain exact. Stop all writes before root's independent actual/index review and publication.

**Tests:** Canonical task check; exact four-path fingerprints, protected-unit fingerprints and no active qualification process. Complete hosted owners/native fit remain OPEN even when pure controls pass.

**Status:** Complete for candidate handoff; independent review, publication and hosted qualification remain OPEN.

- [x] Record exact bounded results and freeze the candidate.
- [x] Leave publication and hosted runtime fit OPEN.

## ADR assessment

**ADR required: no.** This is another partition within the existing complete-coverage and admission policy. It changes no production architecture, security rule or workflow gate. `Docs/ADR/README.md` was checked; ADRs 096/106/115 remain Proposed and unchanged.

## Verification receipts

Implementation evidence is retained privately under `/private/tmp/task2234-sqlite-partition-xa4fhd2v`; it is not a checked-in proof bundle. The successor manifest binds four follow-up paths and both partition units, while retaining the prior integration manifest historically.

| Check | Result and boundary |
| --- | --- |
| Genuine old-YAML RED | **1 failed / 0.43s / natural exit 1** at the real independent-owner assertion. All 71 files were still assigned once to the retired combined owner; this was not an import/setup error. |
| First YAML GREEN | **7 passed / 4.14s**, no warnings: new recursive ownership, existing full shard inventory, integration-family separation, auth unit ownership, FFmpeg eligibility, matrix admission and shared release-axis contracts. |
| Bounded pure qualification | **64 passed / 32.56s**, no warnings or skips: those seven contracts, the existing 24 integration damage controls, 24 SQLite damage controls, eight real-filesystem future/config/empty-inventory controls, and one combined inverse/count check. Only these selected contracts run; no whole CI-contract module or application suite pass is claimed. Earlier GREEN cases overlap and are not additional coverage. |
| Actual-consumer refusal | For every axis, removing m-z leaves actual files unowned; appending a SQLite file to a foreign integration owner creates duplicate ownership; recombining under retired `auth-sqlite` preserves file coverage but fails independent owners; an empty glob cannot qualify. Every mutation calls the actual new contract with only its YAML-loading boundary replaced, then restores that boundary and verifies other axes remain exact. |
| Future/configuration coverage | Real private files demonstrate ordinary new a/m filenames qualify, while numeric-prefix, configured suffix-form, nested and `test_alpha/test_future.py` paths fail as unowned. The latter would be falsely matched by slash-crossing `fnmatch`; actual `Path.glob` refuses it. A private extra configured `check_*.py` file is also refused, proving the universe reads actual `python_files`; empty inventory is rejected. No application fixture or database is involved. |
| Import-order correction | Initial Ruff reported one I001. Moving only `tomllib` to its configured import group resolves it. Every one of the 81 definition ASTs and all imported modules remain exact to the 64-case source; no function body changed. After this byte-only ordering correction the actual ownership guard passed again (**1 passed / 1.42s**) and the combined inverse/count check passed again (**1 passed / 0.30s**). These overlap prior cases and are not 66 distinct controls. |
| Isolation | Activated APPENV Python 3.12 with `-S -B`, installed pytest/PyYAML only, plugin autoload off, exact private copy of the whole contract source, private config/confcutdir and `--noconftest`; no cacheprovider/faulthandler or timeout-thread plugin. A precollection BaseException import/meta-path/audit/start guard self-checks six refusal boundaries, then reports zero unexpected forbidden imports, loaded application/SDK modules or loop/thread/socket/signal starts. No app/SDK, services, DB, worker, browser, model or native execution. Local checks do not exercise the unchanged CI watchdogs or hosted runtime. |
| Preservation | Whole-byte YAML/Python and full parsed YAML inverses to prior `9a0fac` / `9086` PASS. All 458 original assertion ASTs and 79/80 prior definition ASTs remain exact; only the broad inventory's retired-name assignment changes, one new function and five assertion sites are added. Original integration rows/prerequisites, its FFmpeg/separation contract ASTs and its plan are exact; combined fingerprints retain both units. Full parsed inverse includes every unrelated command, service, env, budget, admission/security condition and matrix entry. Shared 3.13 alias and unique shard names remain intact. Frozen Task13583 four paths retain exact bytes/modes. |
| Static/security | Syntax and actionlint 0; scoped Ruff baseline/final 0/0. The new block is Black-120 clean; whole-file Black baseline/current both retain inherited formatting drift (exit 1), with no unrelated reformat. Actual scoped quality analyzer baseline/current `{}` / `{}`, zero new offenses; no global-ratchet pass is claimed. Raw Bandit baseline **440 LOW** (439 B101 + inherited B105), final **445 LOW** (444 B101 + same B105), **0 MEDIUM/HIGH/errors**, no added suppression. All five new LOW findings are test assertion sites. Existing comment-parsing warnings remain disclosed. |
| Tracking/freeze | Official backlog-py only. Preserve status, AC/DoD, previous notes and historical Final Summary verbatim; append this follow-up. No source/test/runtime or Git/index/ref activity during the protected TEMP publication window; the coordinator verified Native restoration before work resumed. No local native-fit, whole-suite, hosted pass, publication or merge claim. |

Derived matrix cells, with every prior integration partition retained:

| Axis | Prior combined integration | SQLite successor | Job minutes | Max parallel |
| --- | ---: | ---: | ---: | ---: |
| Linux 3.12 | 222 | 223 | 60 | 20 |
| Linux 3.13 | 220 | 221 | 60 | 20 |
| macOS 3.12 | 195 | 196 | 60 | 20 |
| Windows 3.12 | 195 | 196 | 60 | 20 |
| macOS 3.13 release | 195 | 196 | 35 | 10 |
| Windows 3.13 release | 195 | 196 | 35 | 10 |

This follow-up adds six cells: **1222 → 1228**, maximum **223**. Relative to the original 1210-cell workflow, both partition units add 18 (12 integration + six SQLite). The new row names are exactly `auth-sqlite-a-l` and `auth-sqlite-m-z`; the sixth axis still uses the original shared anchor. Actual hosted completion of both owners inside the preserved budgets remains OPEN.
