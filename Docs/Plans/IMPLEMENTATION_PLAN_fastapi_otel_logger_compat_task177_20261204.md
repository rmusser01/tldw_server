# Task177 FastAPI native logging dependency compatibility

Task: TASK-13260.278.18.83.177. The approved scope preserves telemetry,
FastAPI/security/form-default floors and immutable application5ed. ADR assessment:
no new durable architecture decision; existing compatibility/privacy contracts and
ADR-059/084 govern. Root owns independent review, Git and normal publication.

## Stage 1: Source and causal contracts
**Goal**: Bind the upstream call/signature break and source-preserving baseline.
**Success Criteria**: Distinguish retained hosted failures from local sensitivity;
record upstream minimum and normal resolver alignment, without a broader pass claim.
**Tests**: Read-only source/metadata audit and new contract control before the cap.
**Status**: Complete

FastAPI0.165.0/0.165.1 calls the logger factory with three positional arguments.
OTel1.46.0 re-exports the stabilized API with optional arguments keyword-only.
The latest published FastAPI0.165.1 retains the incompatible call. Its metadata
requires API>=1.44.0. SDK releases require their matching API version; ordinary
resolution must align the SDK/exporters rather than downgrade after installation.

Primary sources: [FastAPI call](https://github.com/fastapi/fastapi/blob/0.165.1/fastapi/telemetry/_asgi.py),
[FastAPI requirements](https://github.com/fastapi/fastapi/blob/0.165.1/pyproject.toml),
[OTel1.46 release](https://github.com/open-telemetry/opentelemetry-python/releases/tag/v1.46.0),
[API signature](https://github.com/open-telemetry/opentelemetry-python/blob/v1.46.0/opentelemetry-api/src/opentelemetry/logs/_internal/__init__.py),
[SDK1.45.3 requirements](https://github.com/open-telemetry/opentelemetry-python/blob/v1.45.3/opentelemetry-sdk/pyproject.toml).

Root retained exact12b Jobs54 TypeErrors and each E2E cell38 setup errors with
FastAPI0.165.1/API1.46.0; old8d Jobs used the same FastAPI/API1.45.3 and had one
separate cancellation assertion failure. Original5ed late macOS native failures
also contain this signature error. These are supplied single-read observations,
not logs fetched by this implementation. Other native causes remain open.

## Stage 2: Minimal resolver and runtime admission repair
**Goal**: Bound the core API and the initial frozen-source diagnostic resolution.
**Success Criteria**: Same compatible range in source-bound constraints, unchanged
source5ed/action/install commands, and closed verified API/SDK receipts before provision.
**Tests**: Missing-direct-dependency RED; incompatible/missing/malformed/mismatched
metadata, wrong constraint bytes/env and final-qualification refusal controls.
**Status**: Complete

Approved paths: pyproject.toml; existing Security/test_dependency_security_floor.py
and Utils/test_fastapi_routes.py; diagnostic workflow/helper/test; new
Helper_Scripts/ci/uat390_391_constraints.txt; this plan and official task only.
No lockfile, telemetry disablement, post-install downgrade, unrelated dependency
upgrade, test skip, retry, timeout or product change is authorized.

## Stage 3: Guarded local verification and review handoff
**Goal**: Verify actual API-only HTTP/WebSocket middleware and complete pure modules.
**Success Criteria**: BaseException guard precedes collection and blocks SDK,
application main and model/runtime imports; no services/sockets/DB/models/install.
Strict keyword-only injected factory makes the real middleware controls fail;
restored actual API passes. This is sensitivity, not local SDK1.46 execution.
**Tests**: Complete dependency-floor, served-route and diagnostic pure modules;
syntax/Ruff/Black/raw Bandit baseline/current and source/assertion preservation.
**Status**: In Progress

Existing APPENV3.12 and approved FastAPI overlay only, OTEL_SDK_DISABLED=true,
--noconftest, disabled plugin autoload/cache and original300/thread timeout.
Owned in-memory API provider only; the positive path uses the actual public
logger factory and actual NativeTelemetry.__call__, not an SDK or product app.

Verified local evidence (all natural exits, no installs or product runtime):

- Before implementation, the missing-direct-API contract and an otherwise positive
  lifecycle claiming API/SDK1.46 produced2FAIL/3warnings/0.48s/exit1. The repaired
  contract and unchanged served-route scope pass21cases/3warnings/1.34s/exit0.
- The final two real HTTP/WS middleware controls produce2FAIL/3warnings/0.92s/exit1
  with a private strict-keyword-only factory fault at the actual middleware call.
  Restoring the actual installed public API factory gives2PASS/3warnings/0.37s.
  These are the same two cases included in21, not23 distinct cases. This is
  sensitivity evidence, not an installed API1.46 or SDK execution.
- The complete helper attempt collected213:210PASS/3FAIL/5warnings/9.78s/exit1.
  The three unchanged AuthNZ selection children attempted opentelemetry.sdk and
  the propagated BaseException guard refused them before SDK import. A bounded
  delegating subprocess observer confirms that exact blocked prefix for all
  three (3FAIL/3warnings/2.08s), without changing child args/env/return or guard.
- Root authorized an initial permitted scope with exactly those three cases
  deselected:210PASS/3DESELECTED/5warnings/6.39s/exit0. After the hosted-control
  prerequisite and frozen-fixture sourcing extension, the final helper inventory
  is215:212PASS/3DESELECTED/5warnings/12.32s/exit0. Names are
  test_actual_authnz_backend_selection_outside_pytest_without_any_connection
  [pg-single-True], [incidental-dsn-False] and [sqlite-single-False]. No source
  skip/xfail, child rewrite, fake SDK or guard relaxation was introduced. Whole
  helper GREEN remains hosted-only. Generated pytest-only children replace
  PYTHONPATH but retain unchanged stdlib/pytest/driver-only bodies and an explicit
  application-import refusal; actual AuthNZ children inherit the private guard.
- Exact overlay observation corrects the initial base-only metadata label: actual
  API module/factory and metadata are1.45.3 in the approved overlay; SDK metadata
  is1.45.1 in APPENV. A metadata-only call proves exact constraint bytes/env and
  rejects this mismatch with compatible=false. SDK remains unimported. No local
  dependency reconstruction or downgrade was attempted. Earlier Task115184PASS
  did not propagate this SDK-import guard, so zero-SDK-import proof is unavailable
  historically; today's refusal does not prove historical SDK initialization.
- Ruff and Black baseline/current each pass for all four Python modules; syntax
  compilation imports none. Existing cached actionlint and bash syntax checks
  exit0; both embedded source/runtime-check Python blocks compile without import.
  Final raw primary-venv Bandit exits1 both times:95 to131 LOW B101, unchanged2B404
  and5B603 LOW, zero MEDIUM/HIGH/scan errors/suppression. Only36 new assertions;
  the earlier116/21-assert count predates the hosted verification extension.
- Exact bounded AST inverses pass for all four modules. Every original assertion
  and decorator remains (95original/131current). Original route/security function
  bodies are unchanged. Helper changes only is_qualified and the pre-provision
  consumer call. Test-only changes add three synthetic lifecycle receipt seeds,
  five frozen fixture/CWD read substitutions and two stronger original workflow
  prerequisite assertions. All other original function bodies invert exactly;
  the engine probe, command and AuthNZ child script remain exact. TOML's text
  inverse removes only the direct API dependency/comment. Workflow's exact text
  inverse removes the new controls job/needs prerequisite and constraint wiring,
  preserving every original journey field, command, licensing and budget.

Private evidence: /private/tmp/task177-fastapi-otel.xrgDUD. APPENV lacked Bandit
and the worktree had no .venv; the existing primary3.11 venv provided Bandit1.9.3.
No tool was installed. Root independent review/publication and actual normal
resolver/SDK/complete hosted gates remain outstanding.

## Stage 4: Root publication and fresh hosted qualification
**Goal**: Qualify the new exact source and resolved runtime on original owners.
**Success Criteria**: Independent source/index review, normal separate Native/TEMP
publication, then complete new-head Jobs/E2E/affected native and diagnostic cells.
**Tests**: Root-owned hosted execution with actual matched SDK, metadata and normal
dependency checks; no source5ed mutation or original-provider/native acceptance shortcut.
**Status**: In Progress

Root approved one separate diagnostic-controls Ubuntu3.12 job,15-minute cap and
no services, browsers or matrix. Five setup steps (frozen5ed checkout, reviewed
four-path sparse observer checkout, existing PortAudio action, existing Python
dependency action and closed source/runtime binding) precede the entire215-case
helper command. Both source HEADs/tracked bytes are checked before and after,
including ordinary test failure; original pytest failure status is preserved.
The initial resolver consumes the same source-bound constraint. The job uses
original300/thread, --noconftest, plugin autoload disabled and no case filters.
No raw app output, tracebacks or captured child output are published by pytest.
The two original journey cells now need this job's success; their original35m
job/22m journey limits, commands, matrix and frozen app/action remain unchanged.
There are two job definitions and three actual jobs (one controls plus two cells).

The sparse observer does not contain application fixtures or5ed Git objects.
Exactly five test-only read/CWD sites use explicit UAT_SOURCE_ROOT: two actual
matcher JSON reads, frozen package Git cwd, AuthNZ child cwd and generated-child
pyproject path. Local default is identical. Current workflow/helper/constraint
reads remain on the observer. No fixture, source pyproject or Git history is
copied or changed. A meaningful pre-change control proves that declaring a
missing frozen fixture root previously fell back to the observer; together with
the missing controls-prerequisite check it gives2FAIL/5warnings/0.63s/exit1.
The corrected controls pass in the final permitted helper run. An intermediate
test-only shell-parser continuation error (1FAIL/2PASS/0.68s) was corrected by
consuming shell line continuations before argv validation; workflow syntax was
already valid. No SDK case was retargeted or locally unguarded.

Local API-only evidence cannot establish actual SDK behavior, full hosted/native
GREEN, PostgreSQL failure attribution or original missing-provider acceptance.

Root publication checkpoint: Native repair batch is verified at ca837f79cd508b1102f45abf09e51c6f8ff8fb2d on PR4264 through normal exact12b-lease publication. Full new-head Jobs/E2E/native and TEMP full215 controls/journeys remain open. The proposed owned-AI-introduction update was automatically rejected before process start; the existing description remains untouched. The companion TEMP source is still pending its protected publication window and final index review. No merge or production enablement.

### Published hosted checkpoint and remaining scope

The following root-supplied observations supersede the pending-publication and
all-hosted-open checkpoint above without changing its historical evidence.
TEMP publication is verified at487ca37a99fb27a66e9fe97fb513fd94096a2e09,
parent07879a14f1592a3a2ed3f5feb8fa02465703632d,
tree6a507824157f1e8c102db15e68843bd70915c1b4, through normal exact-lease
publication. Its committed53906-byte full-index binary patch independently
reproduces SHA2566b2d2b1fe501a23aa6e76bbfb9dd0d77c6375dcf614baeea46d27e6892edb425.

On run47420447719/push/attempt1, configured full helper-control
job145347258517 was assigned runner1000989489 and completedSUCCESS with all11
stepsSUCCESS. This establishes the configured whole-module job's execution;
individual215-case pass counts are not inferred from job-detail metadata.
An initial wrong helper label was rejected during binding. Root corrected the
binding with two previously unread job-detail endpoints, without repeating any
run/collection/log/artifact read or treating the refused binding as a test failure.
The two original journey cells were initially running; later checks report
SQLite145348118460SUCCESS and PostgreSQL145348118484FAILURE. Root owns the
separate first-read PostgreSQL provenance/log diagnosis; its cause is not yet
established here. Both original journey sources and workloads remain frozen5ed.

Nativeca837 E2E run47417496887 completedSUCCESS. Ubuntu145337077739 on
runner1000989447 and macOS145337077270 on runner1000989461 each have all19
steps completedSUCCESSorSKIP, including actualSUCCESS of
`Run critical e2e smoke tests (in-process)`. These two actual E2E scopes are
qualified. The latest root census reports Native Jobs SQLite145337093867SUCCESS
and PostgreSQL145350337667IN_PROGRESS on run47417496846; whole Jobs/native,
the PostgreSQL journey cause, original missing providers and merge remain open.

### Bounded affected-native MCP observation

Root approved one new diagnostic workflow under existing Task177AC4:
`.github/workflows/uat-mcp-targeted-discovery-macos313.yml`. It observes fixed
Nativeca837, independently of the existing two frozen5ed journey cells. The
MCP module is byte-identical at5ed andca837, SHA256
9c435e355ea2f45f5cd74c18e209792cb87e59fa49fa2348b04361f00404e3ca.
No application, test body, fixture, semaphore, reconciliation, assertion,
internal1s/2s bound or sleep(0) changes are included.

Original5ed macOS3.13 job144555995285 reported212failed/915passed/6skipped
and210 logger-TypeError lines. Two other summary outcomes were the serial test's
`await asyncio.wait_for(adapter.entered.wait(), timeout=1)` TimeoutError and the
semaphore test's `assert not task.done()` failure. The serial cleanup gathers
request exceptions with return_exceptions=True; an earlier request failure can
therefore surface as the event timeout. The semaphore outcome means the request
finished before its pending-task assertion. A retained full-line Task/TypeError/
get_logger query found no match, so the underlying task causes remainUNKNOWN.
Counts alone do not establish a second coordination defect or telemetry causality.
The earlier OpenAPI-preparation fixture correction is already present in5ed.

The new workflow admits only its own-path push on the existing TEMP branch,
attempt1, contents:read, with one macos-latest/Python3.13 job and20-minute cap.
There is no matrix, service, dispatch, required-gate change or dependency on the
other diagnostics. It does not change their push filters or retrigger them by
editing their sources. Fixed Native and sparse observer HEAD/tracked-byte guards
run before dependency setup; the exact reviewed constraint hash is checked before
the initial resolver. The unchanged Native PortAudio and Python dependency
actions and original pytest/pytest-asyncio installation inherit both UV_CONSTRAINT
and PIP_CONSTRAINT. The reviewed metadata-only helper guard requires stable
API>=1.44,<1.46 and matching SDK before pytest; it does not initialize the SDK.

One command runs the entire unchanged14-case module once with original markers,
durations,300-second cap and actual macOS signal method. This corrects the earlier
assumption that the macOS owner used the project's thread default. No separate
two-node replay is scheduled. Original test-mode/protobuf/noDocker settings and
offline/no-model-download guards apply. Hosted canonical private SQLite fixture
ownership is authorized; no operator SQL, provider, browser or model is added.
Diagnostic-only --tb=no/--show-capture=no hides tracebacks and captured output.
JUnit is created underRUNNER_TEMP with umask077 and has no upload step. An
always() final guard rechecks both tracked sources even after ordinary failure.

Local verification is static only. The first actionlint pass rejected runner.temp
at job-env scope; moving RESULTS_DIR to the test-step env corrected the invalid
context. Final cached actionlint1.7.12 exits0. Guarded YAML/semantic checks pass
for exactly one job/module command, and bash-n validates all5 run blocks. The
single embedded Python block parses/compiles without execution; raw primary-venv
Bandit reports0findings/0errors for that extracted block. All seven frozen177
source hashes and the MCP module hash remain exact. No local test, app, SDK, DB,
model, browser, install, network or Git mutation occurred. Independent review,
normal protected-window publication and the new hosted MCP result remain open;
static acceptance does not qualify macOS behavior or establish either task cause.

### MCP diagnostic output review correction

Independent ACTUAL review found a diagnostic privacy gap: pytest default -r fE short failure summaries append reprcrash.message even when --tb=no/--show-capture=no are set. Root verified installed pytest terminal source's --no-summary option and no_summary guard, then added only --no-summary to the single unchanged module command. Test selection/markers/300signal/durations/JUnit/verdict/initial constraints/source guards unchanged; no new test/runtime execution or raw output export. New workflowSHAb334e2dd25e191d645c3daff913bacde82566d746bf3985907accdf5f0a1df98 supersedes7c84237... for publication; previous MCP manifest7391... is historical review-before-correction, not current CLEAR. Independent re-review and configured checks remain pending; all actual hosted MCP/native/product scopes stay open.


## Native quality-ratchet follow-up — 2026-12-04

New fcab full-native follow-up associated before edits: Ubuntu Python3.13 gap-verified-12 run47438334852/job145413517171/runner1000990388 actual Run shard tests failed23:47:39-23:52:58UTC. One complete annotation SHA383c8091c168ae9ce262973ea0cd72664a7ad54fb10e5cd07e3e87f03bb77eac preceded one consumed192185byte2357line log SHA66e165ed13c768e6018a6eb960fc7abc9ad1310e59c546e13c50459d00bea87b. Exact failure is test_test_quality_triage_enforces_the_committed_baseline, reporting only Utils/test_fastapi_routes.py stub_injection=1(new);1failed2114passed2skipped are observed job summary, not overall qualification. Source identifies self.logger=MemoryLogger() inside the new177 telemetry API provider. Bounded design: replace the two custom collector/provider classes with stdlib unittest.mock.create_autospec of actual installed OpenTelemetry API Logger/LoggerProvider; retain actual FastAPI NativeTelemetry and real API get_logger, exact HTTP/WS message/exception/event/factory/count/cleanup assertions. No SDK initialization, fake SDK, test removal, analyzer/baseline exemption, suppression, dependency/admission/security/timeout change. Existing source-only quality ratchet supplies RED; exact two in-process API cases under pre-import BaseException SDK/app/runtime guard plus same ratchet supply GREEN. Scope only this test file, existing177plan and official177record. ADR no new durable architecture decision; existing logging compatibility and059/084 remain. Historical hosted cause of other failures and all native/release gates stay open. Root owns this scope;111/159/115 sources are disjoint.

### Follow-up Stage 1: Bind the new failure
**Goal**: Preserve exact provenance and identify the new offense.
**Success Criteria**: Complete annotation plus one consumed log and actual analyzer report.
**Tests**: Exact committed analyzer on the affected test file.
**Status**: Complete

### Follow-up Stage 2: Use standard API-spec mocks
**Goal**: Remove custom injected collectors while exercising the real telemetry API.
**Success Criteria**: Original HTTP/WS verdicts and all other route tests preserved; SDK guard strict.
**Tests**: Actual two parameter bodies plus focused quality ratchet RED/GREEN.
**Status**: Complete

### Follow-up Stage 3: Review and hosted qualification
**Goal**: Validate static/security scope and publish with the native repairs.
**Success Criteria**: No new security issue or baseline weakening; independent review and native execution recorded honestly.
**Tests**: Scoped static/Bandit, configured checks, actual hosted owner.
**Status**: In Progress


Native-quality follow-up locally complete, hosted qualification OPEN. Genuine unchanged-source analyzer RED: actual two NativeTelemetry HTTP/WS parameter bodies passed while committed analyze_file reported stub_injection1, then the quality assertion naturally failed(exit1/.137s). Minimal fixture-only repair removes the handwritten MemoryLogger/OwnedProvider classes and uses stdlib create_autospec for actual installed OpenTelemetry API Logger and LoggerProvider. Real FastAPI NativeTelemetry and API get_logger/emit still execute; same two bodies and unchanged analyzer GREEN(exit0/.133s), qualityFlags{}, forbiddenSDK/app/runtime modules loaded0. Every other module AST and all3 original producer/receive/send ASTs are exact, whole-byte inverse restores baselinebc46fafce5010b4fd5f5787d48a923037fc56814586a2efd1dbe5baa4032d93f. Original7assertions retain exception identity, exactHTTP/WS messages, factoryname/version, one log, exception/event payload and telemetry-scope retirement; standard call records replace custom lists. Ruff/Black120 baseline/currentPASS. Valid regular-file Bandit baseline/current21LOW B101only/natural1both,0M/H/errors/skips and no suppression. Earlier driver relative-path setup failure and stdinBandit TrojanSource FileNotFoundError were invalidated, not genuineRED/securityPASS; regular-file correction is the valid scan. No SDK/app-main/provider/server/browser/model/native initialization or install; API1.45.3 from already-approved privateoverlay, sharedSDK1.45.1 metadata remains unchanged/unimported. SourceSHA6c3396e45ed274744e006148889d025af8c63441d594d117c03dc0c948f58bae. Existing quality analyzer/baseline, dependency constraints, production, timeouts/admission and all unrelated routes unchanged. Full committed quality ratchet, independent review/finalindex/normalpublication and actual new native gap12 remain pending; no whole-product/native pass claimed.

### 2026-12-04 verified follow-up evidence

2026-12-04 (LA), follow-up combined full test-quality enforcement PASS0 with the unchanged Helper_Scripts/ci/test_quality_triage.py --enforce:5725 scanned files,991 baseline-flagged files, stub_injection325->324, no offenses beyond the unchanged baseline. All nine changed Python source inputs were individually byte-bound to the no-ref fc056dfd46b44268621a3c020258424430de3d24 snapshot; this qualifies the current combined source census, not all raw tests or native CI. The only test_fastapi_routes.py change remains stdlib create_autospec of the actual OTel Logger/LoggerProvider in the one telemetry test; sourceSHA6c3396e45ed274744e006148889d025af8c63441d594d117c03dc0c948f58bae, all seven original assertions/other function ASTs preserved and whole-byte inverse exact. Actual-body causal RED and corrected GREEN already recorded, baseline=current Bandit21LOW assertions/no M/H/errors; independent ACTUAL source review CLEAR. No SDK import/alignment/install, app start, baseline/classifier/suppression change or unchanged test replay. Final staged review, normal Native publication and new-head hosted qualification remain OPEN; this metadata update does not promote old-head results.


## Combined repair-batch quality verification — 2026-12-05 UTC

Full unchanged quality ratchet PASS:5727files,991flagged,no offenses beyond baseline,stub_injection324. All32owned Python source hashes and detector/baseline remained unchanged. Later fixture/partition/cleanup controls are included; earlier5725 scan is overlapping history. Native/new-head full-owner acceptance remains OPEN.
