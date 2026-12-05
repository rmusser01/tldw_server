# Resource Governance typed outage fixture follow-up

Associated task: `TASK-13260.278.18.83`. Root recorded this association through
official backlog-py before edits and owns the shared task/global plan.

Old-fcab Windows Python 3.13 reported one warning assertion failure: the exact
expected `ConnectionError` message instead contained `TimeoutError`. The fixture
claims every command raises Redis `ConnectionError`, but its unmodified port-1
client has a 0.2s connection timeout. Production logs the actual exception type;
no warning-cadence or production mapping defect is established. The source-only
causal repair is to override only that returned client's `execute_command` with
an async function raising the already-imported `RedisConnectionError`, retaining
the constructor, options, instance and all unrelated tests/assertions.

## Stage 1: Demonstrate the fixture's error-identity dependence

**Goal**: Exercise its actual body with an owned constructor boundary whose
original command transport raises an actual-source-projected Redis timeout.

**Success Criteria**: The unchanged full warning assertion fails on exception
identity. The command/error/logging bodies are selected from fixed source; no
Redis/app/SDK package, full source module or conftest is imported.

**Tests**: Immediate coroutine protocol driving only, refusing any suspension;
fatal network/process/thread/FFI/app/SDK/explicit-GC startup guards. Real ordinary
Loguru sinks use their existing synchronous default and are removed by the
original test's `finally` block. No socket, event loop or service is created.

**Status**: Complete

## Stage 2: Realize the fixture's promised typed outage

**Goal**: Add the smallest per-instance command seam to `_redis_down_client`.

**Success Criteria**: Return the same constructed client with identical options;
commands raise the exact projected connection-error class. The original warning
body/assertion passes, and timeout identity, duplicate emission and missing
emission negatives fail at that exact assertion.

**Tests**: Same-profile RED/GREEN; actual installed command-dispatch bodies and
actual production purge/check/logging bodies, with explicit constructor and
upper-reserve graph seams. The projected exception classes are source bodies,
not imported or fabricated installed modules. This proves the local fixture and
connected warning path, not full Redis governor integration.

**Status**: Complete

## Stage 3: Preserve contracts, verify and freeze

**Goal**: Retain unrelated definitions, constructor inputs, assertion ASTs and
all production bytes while documenting the bounded profile.

**Success Criteria**: Whole-byte one-function inverse; explicit source-projection
inverse; scoped syntax/Ruff/Black/Bandit/quality checks; frozen candidate manifest.
No task/global-plan/Git/index/ref changes or evidence GETs.

**Tests**: Only the focused pure CI controls, privately collected without package
parents/conftest/autoload/faulthandler/GC cleanup. Any raw trusted-AST finding is
reported unsuppressed for independent review. Black uses one-file stdin checks.

**Status**: Complete

ADR assessment: no new ADR is needed for a test fixture's typed failure seam.
Production fail-mode, admission, security, warning cadence, budgets and accepted
architecture remain unchanged. Hosted Windows/full-owner acceptance stays open;
the original operating-system/transport timing cause is not reproduced locally.
The separate Visual Identity three-file unit and Task155 remain frozen.

The relevant accepted context remains [ADR-078](../ADR/078-concurrency-leases-count-per-worker-while-redis-is-unreachable.md)
and [ADR-081](../ADR/081-resource-governor-stops-calling-an-unreachable-redis-for-a-cooldown.md).
Their error/fail-mode and cooldown rules are unchanged; no accepted ADR is edited.

TDD: controlled original warning body **1 FAIL in 0.26s** at its unchanged full
warning assertion; same-profile helper repair **9 PASS in 1.19s**, zero forbidden
import/startup attempts. Four command/receiver/constructor-option controls and
wrong-type, duplicate and missing-warning negatives retain exact consumer
failure. The warning function's actual 60-second constant and exception catch
tuple are loaded from source. A deterministic clock verifies suppression at
59.999s, emission at 60s, independent namespaces and type-only exception privacy.

Local qualification deliberately excludes Redis construction/network and the
upper reserve/admission graph: the constructor returns one owned receiver, and
an explicit reserve seam invokes the actual client/purge/check/error/log bodies.
The original warning body's one exact application import is removed and its
known async marker is stripped; restoring those nodes gives the original AST.
All other body nodes, the warning sink's real Loguru calls and original `finally`
are retained. Redis exception/command class bodies come from the installed
public dependency's files, with source fingerprints recorded separately from
hosted versions; no Redis module is imported or injected into `sys.modules`.

Private collection changes only the control's fixed `ROOT` literal, with exact
byte inverse. Plugin autoload, conftest, faulthandler, unraisable-exception GC
cleanup, thread-exception plugin and cache provider are disabled. The guarded
process fixes `LOGURU_ENQUEUE=0` and `LOGURU_AUTOINIT=0` for synchronous owned
logging only. No source/project/host setting is changed by this profile. No
event loop is created: immediate coroutine driving refuses any suspension.

Final verification: **9 PASS in 1.07s**, forbidden attempts **0** after the new
control's formatting and live-global check. The control's formatting retained
its AST exactly. The local source profile is Redis **8.1.0** exception/command
bodies and real Loguru **0.7.3**; selected file fingerprints were read before and
after the final run and are exact. This records local inputs, not any installed
hosted version or a Redis SDK execution/connection.

The helper-only byte inverse restores original fixture SHA256
`c9b4d94fedbaadb3665c479414a1c98dd9e32c7af256fc77563226ef28e08720`.
All **21 original assertion ASTs**, the complete original warning test body and
the constructor call AST are unchanged. Production governor SHA256 remains
`f22beec8b33d2e46dc90d9120126b6012b05a14aa795077439351048e24ce99c`;
policy evaluation remains
`8350d2b7f7d7ce850ec184dac31e6b3c2600cf1949520a2cf957415218939262`.
Both Python files compile without imports; scoped quality reports zero flags
for baseline, current fixture and new control. Ruff baseline/current are clean.

The changed helper and new control pass Black via individual stdin checks. The
complete fixture has inherited baseline formatting differences; no unrelated
formatting is applied. A byte inverse of Black's rendered baseline/current
outside the helper is exact, proving those formatter differences are unchanged.
No manager/listener formatter mode is invoked for this unit.

Raw Bandit is **21 LOW B101 -> 37 LOW B101 + 1 new MEDIUM B102**, no HIGH,
scan errors or suppressions. The explicit trusted-AST execution site selects
only fixed named repository functions and installed dependency classes/methods;
no environment/user code or external source is accepted. Known decorators and
the one app import are removed before execution, with inverse proof; annotations
are postponed and selected runtime defaults are source-reviewed constants.
Constructor and upper-reserve seams are owned test values, not SDK/app modules.
This intended test operation is disclosed for independent security review before
publication; it is not an untrusted-code sandbox.

Frozen evidence under `/private/tmp/rg-outage-fixture.LY0i6M/` includes execution
receipts, source snapshots/fingerprints, projection/inverse proofs, raw static
reports, actual diff and manifest. The Visual Identity candidate's three hashes
and modes are unchanged. No task/global plan, production, CI/policy/budget,
accepted ADR, Git/index/ref, protected lock, Task155 or other frozen unit was
changed. No Redis/network/service/app/SDK/native engine/model/FFI/thread/socket/
listener/signal/explicit-GC startup or evidence GET occurred. Hosted full-owner
acceptance and the historical timeout mechanism remain open.
