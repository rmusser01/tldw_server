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
