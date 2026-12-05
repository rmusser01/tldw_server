# Task111: prepared-client request deadline and socket retirement

**Goal:** Give the existing socket-retirement test one prepared, real, unentered HTTP client before its request window. Keep the actual adapter, checked POST, `.15s` policy, both `2s` waits, provider error, single payload and real inference EOF verdicts.

**Coverage boundary:** This test will qualify a **prepared-client `.15s` request/socket-retirement path**. Cold constructor-inclusive wall-clock compliance, the precise constructor subphase and the sole historical/native failure cause remain **OPEN**. Production timeout scope is unchanged: it still includes synchronous client construction. There is no throwaway warmup, extra request, clock substitution, retry, conditional verdict or larger budget.

Construction now occurs outside both the adapter's `.15s` scope and the test's outer `2s` request wait. Those request/retirement caps and the per-case300/thread cap are unchanged; this explicitly excludes cold preparation from the short request verdict rather than certifying the old constructor-inclusive scope. It does not establish a bound for constructor latency.

**Association:** Existing `TASK-13260.278.18.83.111`, appended through official backlog-py before source edits. Own only the existing strict test module, new `test_llamacpp_prepared_deadline_client.py`, this unique plan and the official task. Baseline the strict module against current Task159 WIP SHA256 `45f133931eda47bccd830539b16d5fb583e79474d372666fd3681393223228fa`, including its queued-listener cleanup correction. Do not restore the older fcab whole-file bytes.

## Consumed evidence and source finding

The coordinator bound two complete annotations before consuming the closed capsule once for run `47463759105`, job `145495349741`, runner `1000991119`, observer `3191f8b96c22875be33f9bac32b9bd7954a22a39`, push/attempt1, Windows3.12. The actual Observe step failed `02:17:04–02:17:33`; setup/teardown passed, call failed with `TimeoutError`. Source guards and upload passed. Capsule: 673 bytes, SHA256 `ce980cdbe6f446d3848d9ce16d17a64fd159dd8012c3db2e73e053845278ee4d`, archive `15908459900`; full archive digest remains coordinator-retained. No log/artifact/evidence refetch is authorized or performed.

Closed facts: observer_failed false; all four source guards true; factory entered/returned once; constructor `.25s`, no constructor exception; snapshot before cleanup; received false; payload count zero; inference closed false; HTTPX closed-state flag true; reader-EOF/writer-closing arrays empty. The client flag is not completed socket-cleanup evidence.

`LlamaCppAdapter.achat` starts `asyncio.timeout(limit)` before the synchronous factory. That factory builds configuration/TLS/client objects synchronously before returning. A `.25s` construction can consume a `.15s` policy before inference dispatch; cancellation is delivered at an await. The fixture marks inference closure only for a POST handler. This actual run therefore exposes the old test's missing inference-start precondition, without establishing a general product defect or every historical cause. It is the genuine current pre-change RED; pure controls below do not reclassify it as a simulated native failure.

Three connected patterns informed this design: the sibling cancellation case waits for `received` before cancellation; HTTP stream tests explicitly construct caller-owned clients and distinguish response lifetime from safety cleanup; factory-contract tests preserve timeout arguments/components and use `try/finally` ownership. The repaired test still requires real POST and EOF, rather than assuming a returned error implies a socket existed.

## Stage 1: Bind evidence, scope and ownership
**Goal:** Associate the task and capture current Native source/protected-file baselines.
**Success Criteria:** Retain Task159's listener change, all prior Task111 history, both original timeout windows and production semantics. Record consumed evidence without refetch.
**Tests:** Read-only source/pattern comparison; exact baseline fingerprints.
**Status:** Complete

## Stage 2: Write actual-body ownership controls first
**Goal:** Add finite regression controls before fixture implementation.
**Success Criteria:** The old actual test body fails a deterministic constructor-order precondition control. Helper-specific controls fail while the helper is absent. Controls do not replace clocks or claim live timing, SDK or TCP qualification.
**Tests:** Fixed actual helper/target/control ASTs, immediate inert caller/client/upstream seams, real pytest monkeypatch/raises; precollection BaseException import/start refusal; no loop/thread/socket/app/SDK/server/native execution or counterfeit installed modules.
**Status:** Complete for the permitted source projection; no native timing claim

## Stage 3: Prepare exactly one owned real client
**Goal:** Add a small purpose-specific fixture helper and wrap only the existing deadline body.
**Success Criteria:** One actual unentered client is constructed with exact `timeout=.15`; a lexical factory binding admits it once with identical arguments/identity. Actual adapter context owns entry/close. Client ownership and original socket verdicts are checked before safety cleanup; unused/failed clients are reaped on errors and bindings restore lexically.
**Tests:** Success/order/identity/one admission; original error; missing payload/EOF; duplicate or absent admission; wrong arguments; still-open client; body/constructor/cleanup failure visibility. No negative can earn success from fixture cleanup.
**Status:** Complete for the candidate; actual new-head socket qualification remains open

## Stage 4: Preserve, inspect and freeze
**Goal:** Freeze a minimal source/control/plan/task candidate for independent ACTUAL/index review.
**Success Criteria:** All other original functions/decorators/assertions, `.15s`, both `2s`, production files and Task159 controls remain exact. Record source byte/AST inverse, syntax, scoped baseline/current Ruff/Black/raw Bandit and all genuine local results and limitations. No new medium/high finding or suppression is silently accepted.
**Tests:** Pure controls and meaningful inverse negatives; exact protected hashes; official task canonical check. Root owns independent review, Git/publication and later new-head hosted complete-owner qualification.
**Status:** Complete for candidate handoff; independent ACTUAL/index review, publication and hosted acceptance remain open

## Verification and frozen handoff

Private evidence: `/private/tmp/task111-prepared-client-x5skxkgw/`. This is a four-file unit, with the original strict test source, one new control module, this plan and official Task111. No private harness is a repository deliverable.

- **Actual pre-change hosted RED:** The once-consumed3191 capsule above is retained as actual evidence. It proves `.25s` construction and no inference in that run. It does not establish all historical causes or a production retirement defect.
- **Initial new-control RED:** Before helper/body edits, two selected controls failed,11 deselected,`.03s`,natural1. One exposed construction inside the modeled request scope; the other found the not-yet-implemented helper. The remaining controls were not claimed passing at this point.
- **Initial GREEN:**13 controls passed,`.01s`,natural0. The quality analyzer then correctly flagged eight assertions inside the inert controller as tautology suspects. These assertions were moved into independent test-level event/state oracles; the controller now records observations rather than certifying its own behavior. No detector, baseline, runtime semantics or production source changed.
- **Final external-oracle RED:** Exact original45f133 source plus final controls:2 failures,11 deselected,`.02s`,natural1. The actual original body finishes its modeled request, then the independent oracle observes that construction occurred after request entry; the helper-specific case still fails because the original source has no helper. This is an order/control proof, never a fabricated clock or native timeout measurement.
- **Final complete local GREEN:**13 passed,`.01s`,natural0, no warnings/skips/deselections. The fixed source projection executes the actual target function and helper, real pytest monkeypatch/raises and immediate inert caller/upstream/client protocols. It checks exact `.15`, both `2s`, construction/entry/close order, one original factory construction, identical returned client, missing/duplicate/wrong-argument admission, unexpected error identity, unused-client cleanup, visible cleanup errors and original factory restoration. Missing inference/EOF, extra payload and still-open-client modes remain failures of the actual target/helper.
- **Independent one-change inverses:** Removing the final admission guard gives1 failure/12 deselected/`.02s`; removing pre-safety client closure gives1 failure/12 deselected/`.01s`; removing original EOF wait gives1 failure/12 deselected/`.01s`; removing original payload assertion gives1 failure/12 deselected/`.01s`; returning a foreign object gives1 failure/12 deselected/`.02s`. Each naturally exits1. These are rejected mutations of the final selected AST, not additional successful cases or native runs.
- **Isolation:** APPENV Python3.12.13,`-S/-B`,private pytest config,no conftest/cache/autoload/faulthandler,precollection BaseException import/action/thread refusal. Every receipt reports zero forbidden loaded modules/guard violations and zero real loop/thread/socket/child starts. No app/SDK/provider/model/DB/browser/server factory or production adapter executes. The owned projection namespaces are not installed application/SDK modules. The real `.15s` deadline remains unmeasured locally; pytest-timeout is deliberately not loaded locally. Original hosted300/thread and all original verdict windows remain unchanged in source/configuration.
- **Preservation:** Whole-byte and whole-module-AST inverse restore current Task15945f133 source by removing only the helper and replacing the wrapped target with its original body. Unwrapping the prepared-client context/removing its coverage docstring restores the exact original target AST. All16 original assertions and every other original definition/decorator remain exact; current strict source has20 assertions. Task159 census8e55, production adapterd4ff65, HTTP client83c206 and pyprojecteb93b6 remain exact. No original nosec comment is added or removed.
- **Static:** APPENV syntax compilation without candidate execution passes. Configured baseline/current Ruff0; new controls and the exact new helper/target source excerpt pass Black120. Whole original/current strict module Black retains inherited differences, so no whole-file clean claim is made. An initial private excerpt joined definitions with one separator too few; that invalid projection check was corrected to the exact source slice, which passes. The unchanged actual quality analyzer reports zero offenses for baseline/source/final controls. No broad repository quality pass is claimed.
- **Raw Bandit:** Baseline strict module0 findings (17 inherited nosec checks); final strict+new controls36 LOW B101,0 MEDIUM/HIGH/errors, same17 inherited nosec checks/no new suppression. The new controls/helper assertions remain unsuppressed. Private harness13 LOW B101 plus2 unsuppressed MEDIUM B102 at `pure/projection.py:56` and`:71`; no HIGH/errors/suppression. Both sites compile only the two fingerprinted owned source/control inputs, fixed named fixture definitions, literal pytest decorators and exact app-import removal. The private closed mutation labels are finite. Full builtins remain available: this is not an untrusted-code sandbox. Independent exact-site security review is required for those private sites.

The actual adapter still owns context entry and close. The helper's final admission/client-state assertions and every original provider-error/socket/payload assertion occur before fallback safety cleanup. The HTTPX state flag is an additional ownership check, not a replacement for actual server EOF. Safety cleanup can fail visibly; a body error remains its exception context, and bindings restore lexically. There is no conditional acceptance when inference did not start.

Task111 remains In Progress. Original criteria/history, fallback source83c206 and all Task159 invariants stay preserved. Independent ACTUAL/security/index review and later new-head hosted complete-owner qualification remain open. The explicit prepared-client coverage shift does not certify cold constructor-inclusive wall-clock compliance or the original historical cause.

## ADR assessment

**ADR required: no.** This changes a test's explicit preparation precondition and adds ownership controls. Existing provider/egress/deadline semantics and ADR-025/026/030 remain unchanged; ADR-059/084 govern official records. No durable architecture, dependency, CI admission, security or production rule is introduced. Cold wall-clock acceptance remains a separate open requirement.
