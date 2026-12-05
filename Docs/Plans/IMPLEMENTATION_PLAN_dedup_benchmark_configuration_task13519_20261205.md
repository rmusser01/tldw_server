# Dedup benchmark configuration ownership implementation plan

> **For agentic workers:** Execute inline with the existing TDD and executing-plans workflow. The coordinator owns independent review, Git/index/publication and hosted qualification. No delegation or application runtime is authorized.

**Goal:** Make the existing indexed-versus-all-pairs benchmark select the same SimHash configuration as its reference without changing its workload, clock, assertions or budget.

**Architecture:** Add only the existing `_dedupe_config(monkeypatch, use_simhash=True, hamming_threshold=3)` setup and pytest fixture argument to the existing performance case. Production dedup logic and all other test bodies remain exact. Reopen existing TASK-13519 for this follow-up while preserving its completed historical batch, AC/DoD, notes and summary history.

**Tech stack:** Existing pytest/monkeypatch, Python 3.12 standard-library CPU algorithm, fixed-source AST projection, real `time.perf_counter`, existing static/security tooling.

**Spec:** Coordinator-approved configuration-dependence proof/repair recorded through official backlog-py before edits. Source baseline: test SHA256 `288078b487ef51371dfa250ea421430d35e097a5c6054d856fe5dde8084230f0`; production `ChromaDB_Library.py` SHA256 `fa5c522554b7d9e5f4b4fec97bfaf47c6d4177780b8a82eb714545a3d825f1bd`.

## Evidence and limits

Native head `fcab5ada443c03e904d366677ff4676461fe6624`, run `47438334852`, workflow_dispatch/attempt 1, Ubuntu 3.12 ai-embeddings-core job `145413541246`, runner `1000990986`: the existing line-299 performance assertion failed with indexed growth `2.497231883065359` and all-pairs growth `3.16999992993196`; the shard reported 1 failed / 45 passed. The coordinator bound the complete annotation/binding before consuming one 179,343-byte / 2,295-line log, SHA256 `acac29782fde8f41ba2df9ddc843a70db0e2265fc38848aecece9c27367c8f00`. No refetch is authorized.

Source proves an independent test issue: `_dedupe_text_chunks` reads live configuration; at Hamming threshold at least four, preserving semantics requires all canonical candidates. The performance reference always uses SimHash enabled / Hamming three, but the performance index does not pin either setting. The historical hosted values remain **UNKNOWN**. Controlled threshold-four evidence is a deliberately different isolated profile, never proof of the historical cause, a flaky/loaded-machine classification or a guaranteed hosted repair.

Normal collection is unsafe for this local scope: Embeddings conftest imports app.main, and ChromaDB_Library imports SDK/model/provider code. Do not import those modules or substitute counterfeit app/SDK modules.

## Global constraints

- Own only `tldw_Server_API/tests/Embeddings/test_dedup_banding.py`, this plan and canonical TASK-13519.
- Preserve seed 11, 800/400 chunks, threshold 0.9, four timed calls, real `time.perf_counter`, both original assertions (`all_pairs_growth > 2.6`; `indexed_growth < all_pairs_growth / 1.3`) and the 300-second limit.
- No clock substitution, repetition/sampling/retry, warmup, median, assertion/workload changes, added skips, production optimization or CI edits.
- One original-case controlled RED and one same-ambient-profile candidate GREEN. If the controlled failure does not support pinning, stop and return facts.
- No application/SDK/model/provider/DB/conftest imports, fake app/SDK modules, downloads/installs/network/evidence GETs, services, sockets, worker threads, event loops, Git/index/refs or CI actions.
- Pure child uses activated APPENV, `-S`, fixed installed pytest/pytest-timeout, autoload disabled, faulthandler disabled, startup import/action/thread refusals and a main-thread 300-second signal watchdog. No local watchdog thread is permitted.
- Independent review, publication, actual hosted configuration/cause and complete-owner/native acceptance remain OPEN.

## Approved private projection

Compile only the exact named production method and exact pure test helpers/bodies from two fingerprinted source files. Strip the performance decorator for the private direct case. Project the **two exact config import nodes only** onto one fixed owned dictionary: the method reads its `settings` entry; the real test helper uses that dictionary as its projected config receiver. A closed pytest.MonkeyPatch subclass accepts only that receiver and `settings`, delegating restoration to the real `setitem`/`undo` implementation. This is an explicit in-memory configuration projection, not an app module and not historical runtime settings.

Bind a plain receiver with the required `user_id` and the exact extracted method. Supply only the actual standard-library exception classes named in `_CHROMA_NONCRITICAL_EXCEPTIONS`; omit unavailable SDK `ChromaError` and disclose that exception-profile delta. The unexpected outer logger path is fatal, so a failure cannot be credited as a successful original-chunks fallback. No SDK exception branch is qualified. Verify inverse ASTs restore both exact import nodes and all original method/helper nodes; verify the source-file byte inverse separately.

Start each benchmark process with the same owned `{INGEST_DEDUP_USE_SIMHASH: True, INGEST_SIMHASH_HAMMING_THRESHOLD: 4}` profile. Original RED leaves it unpinned. Candidate GREEN must use the actual existing helper to select True/3 and restore the identical original settings object afterward. No timing spies or structural tracing are installed during the benchmark.

## Stage 1: Bind scope and demonstrate controlled dependence

**Goal:** Associate official TASK-13519 and preserve baseline source/task evidence before edits, then run the unchanged actual benchmark once under controlled True/4.

**Success criteria:** Original performance case fails its original relative-growth assertion, with no app/SDK/runtime load, no logger fallback, and no changed workload/clock/assertion. The all-pairs floor must not be the failure used to justify pinning.

**Tests:** Fixed-source projection/receiver/config refusal checks before execution; actual method/body/default helpers with a real clock and original 300-second budget. No retries if evidence is inconclusive.

**Status:** Complete.

- [x] Official association/reopen and baseline capture before repository edits.
- [x] Observe and retain meaningful controlled original-case RED.

## Stage 2: Pin only the existing benchmark configuration

**Goal:** Add `monkeypatch` to the existing case signature and call the existing helper before generating the same workload.

**Success criteria:** Only those two source edits occur. One same-ambient-profile benchmark GREEN uses the real helper and keeps all original timing/assertion expressions exact. The original settings identity is restored by the actual monkeypatch undo path.

**Tests:** One direct case with the identical True/4 starting profile and fixed-source projection. A passing result proves this controlled configuration repair only.

**Status:** Complete.

- [x] Apply the two-line source change after meaningful RED.
- [x] Run one same-profile GREEN without warmup/retry/sampling.

## Stage 3: Qualify permitted behavior and preservation

**Goal:** Run the remaining original functional bodies without repeating the performance sample and prove the projection refuses unsafe or mistaken use.

**Success criteria:** Original parity/default functional cases execute with real extracted helpers/method and real monkeypatch cleanup. Additional tiny controls cover receiver identity, settings restoration on failure, wrong receiver/name/value refusal, projection inverses and fatal unexpected fallback. Do not count failed/omitted SDK exception paths as qualified.

**Tests:** Original nonperformance cases; finite private controls; exact test byte/AST inverse, unchanged production/conftest/config fingerprints, syntax, scoped baseline/current Ruff/Black/Bandit and official task canonical check. Report trusted AST-exec findings unsuppressed.

**Status:** Complete for the approved isolated profile; SDK/config/conftest/application execution remains excluded.

- [x] Run remaining functional and closed-boundary controls, keeping benchmark sampling separate.
- [x] Complete inverse/static/security proof and record every limitation.

## Stage 4: Freeze for independent review

**Goal:** Freeze the three-file reviewable unit without publishing or claiming a hosted fix.

**Success criteria:** Official task retains historical completion/AC/DoD/history and records the bounded new result. Preserve its old summary verbatim in notes before replacing the current summary. Freeze actual source hashes/modes, source diff, projection/guard evidence and a private manifest, then stop before staging/commit/publication.

**Tests:** Three-path final fingerprints, canonical task check and original-history/source preservation. Root owns actual/index review and later complete hosted owners.

**Status:** Complete for candidate handoff; independent actual/security/index review and hosted acceptance remain OPEN.

- [x] Freeze candidate and hand off actual review.
- [x] Leave historical setting/cause and hosted/native acceptance OPEN.

## Verification and handoff

Private evidence directory: `/private/tmp/task13519-dedup-configuration-yfjon6m5`. Only the final three-path manifest is the review candidate; no private harness or extra test module is a tracked deliverable.

| Check | Observed result and limit |
| --- | --- |
| Controlled original-case RED | **1 failed in 18.36s**, original relative-growth assertion at line 299. Indexed growth `3.2268792157758863`, reference growth `2.9376684252415517`; the original `> 2.6` floor passed. Owned ambient configuration was True/4, untouched by the original case, and its settings identity restored. This is deliberately different from the unknown historical hosted profile. |
| Single same-ambient candidate GREEN | **1 passed in 12.27s**. Started from the same owned True/4 profile; actual helper selected True/3 before undo, and the exact original settings object returned afterward. Both original assertions passed. No extra timing observer, retry, warmup, sample, clock substitution or recorded success ratios are invented. |
| Remaining permitted original bodies and controls | **30 passed in 21.20s**, no warnings: 23 original nonperformance cases (18 parity combinations plus five existing default/boundary regressions) and seven tiny receiver/config/cleanup/refusal/fatal-fallback controls. These ran after the single GREEN benchmark and did not repeat it. Total disjoint successful cases: **31**, including all 24 original cases in the isolated projection and seven private controls. This is not normal application-module collection. |
| Startup and timeout guards | Each run used activated APPENV Python 3.12.13 with `-S`, fixed installed pytest/pytest-timeout, plugin autoload disabled, no cacheprovider/faulthandler/conftest, explicit 300-second main-thread `signal` watchdog and fatal app/SDK/native/process/socket/thread/loop refusals. All receipts report zero forbidden loaded modules, zero guard violations and no conftest. No watchdog thread is allowed. No shared model cache, runtime, provider, DB, server or browser action occurred. |
| Projection bounds | Both exact config-import AST substitutions invert to the original method/helper AST. The real helper and method share one plain owned dict; the real pytest undo machinery restores it after success and forced consumer error. Wrong receiver/name/value are refused. The plain receiver binds the exact extracted method. Only standard-library exception classes are admitted; SDK ChromaError is omitted and unqualified. Unexpected outer fallback raises through `logger=None`; it cannot earn a false original-chunks pass. No app/SDK module is fabricated or imported. |
| Source preservation | Candidate test SHA256 `922037362410484e9937f6fe04a0acde7bbda7636a826ad0e821f92dc4d0a1d4`. Removing only the fixture parameter and the one helper call restores the full original bytes and module AST. All **24 original assertions** are exact. Production ChromaDB_Library, Embeddings conftest and config remain byte exact to their captured baselines. Syntax compilation passes without execution. |
| Ruff | Baseline/current both have three inherited findings: one SIM401 in the unchanged helper and two E731 benchmark lambdas. Zero added findings or suppressions. |
| Black | Baseline/current both exit 1 for inherited whole-file formatting differences at line length 120. The only new setup line/signature require no formatting change; unrelated formatting is preserved. No blanket formatter pass is claimed. |
| Raw source Bandit | Baseline/current **28 LOW**: 24 B101 assertions plus four B311 seeded synthetic-data PRNG findings; **0 MEDIUM/HIGH, 0 errors**, no added findings or suppressions. |
| Raw private-harness Bandit | **30 LOW B101 plus one unsuppressed MEDIUM B102** at `pure/projection.py:96` (`exec`). It compiles only the fixed named ASTs from two fingerprinted local sources into closed globals after exact-node inverse checks, with no user/env code, imported app/SDK module or application decorators/defaults. The only retained decorators are literal pytest parameterizations. Independent exact-site security review is required before acceptance; no suppression or silent deferral is used. |

The candidate changes only the existing performance case signature and one existing-helper setup line. TASK-13519 remains In Progress for this follow-up; its historical batch, original AC/DoD/history and old summary are retained, with the old summary copied verbatim before updating the current summary. No production, dependency, settings file, CI, assertion, workload, ratio, timeout budget or accepted ADR is changed.

The local result demonstrates ambient-config dependence and that pinning the benchmark matches its reference under the controlled profile. It does **not** diagnose the historical hosted setting or sole failure cause, classify the old result as flaky or loaded-machine behavior, prove SDK exception behavior or qualify the native complete owner. Those remain OPEN for coordinator review and later hosted evidence.

## ADR assessment

**ADR required: no.** This aligns an existing benchmark with its existing reference through the existing test configuration helper. Production semantics, provider/storage ownership, dependencies, workflow gates and security policy do not change. ADR README and the existing TASK-13519 plan were reviewed; no accepted ADR or index changes.
