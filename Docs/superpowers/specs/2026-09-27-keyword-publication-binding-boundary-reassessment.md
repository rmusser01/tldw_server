# Keyword Publication Binding Boundary Reassessment

Date: 2026-09-27
Tracking: TASK-12020.50.2
Status: Approach A and its continuation plan are approved. The Stage 1 runtime
gate is blocked by owner-permission and registry-provenance findings below. Task 2A remains
incomplete; approval is not certification of driver/runtime provenance.
Parent: [Connection Controls Addendum](2026-09-27-keyword-publication-connection-controls-addendum.md)

2026-09-28 continuation: the user approved correcting the two design boundaries
and changed the minimum to Python 3.12. The proposed
[owner-dispatch correction](2026-09-28-keyword-publication-owner-dispatch-design.md)
removes registry identity as an atomicity dependency rather than introducing an
undocumented hook. It explicitly revises the native-adapter no-callback claim;
written review is pending before plan revision or production edits. Historical
3.11 measurements below remain unchanged.

## Verified Current State

The explicit control, trace/progress eligibility, and sequential native-rollback
changes pass 63 focused root-runtime cases (two genuine Python 3.12-only skips),
54 named regressions, scoped Ruff, and production Bandit with zero findings.
Controller's fresh actual Python 3.12.11 run passes all 65 focused cases without
skips. Existing warnings are recorded in the SDD runtime context. These results
do not cover or invalidate the remaining independent review finding.

Independent scoped review reproduced an actual parameter __conform__ callback
which catches INSERT OR ROLLBACK during binding. That ends the native transaction
after preparation; the outer prepared INSERT then autocommits. Post-dispatch
refusal and owner failure correctly detect loss but cannot undo the durable row.

Three native-loss implementation steps have already been tried and verified
for their narrower cases: before/after dispatch plus settlement, validation after
authorizer return, and validation before each lazy batch row. Stop further
incremental production patches and reassess the boundary rather than add another
post-effect check or weaken the failing guarantee.

Plan review identified two further callback-ordering windows. CPython releases
an authorizer's returned Python object after the wrapper returns its decision;
an object finalizer can therefore run outside the current `callback_scope`.
CPython also resets a pending statement on a reused cursor before obtaining a
cached statement and binding its parameters; an unfinished window function can
invoke Python `finalize()` during that reset. Independent review reported late
durable writes through both windows on Python 3.11 and 3.12. The execution plan
must reproduce them with the official observer before declaring the boundary
green; source ordering alone does not certify any proposed repair.

### Stage 1 Runtime Finding, 2026-09-28

Fresh official-fixture tests on actual Python 3.11.13, 3.12.11 and 3.13.13 each
report five observer-backed safety failures, eighteen passes and zero skips.
The original adaptation, immediate authorizer-result and pending-window reset
failures are reproduced. A new deferred-finalizer regression also leaves a
durable `late` row after owner failure on every covered runtime.

Releasing a result inside `callback_scope` controls only the wrapper's reference.
The new test returns exact built-in `SQLITE_DENY` while a caller retains an
int-subclass result, then releases it during owner rollback. No driver methods
or private state are changed. Public `execute` inherits the ambient rollback
permit's generation-validation exemption, permitting native rollback followed
by an autocommit write. Exact binding types and immediate result consumption
alone cannot close this path.

Before Stage 2, correct and review how permission is bound to the actual owner
settlement call, including starting/settling ordinary SQL and deferred callback
reentrancy. Retain one admission authority and unchanged inactive semantics;
no GC disabling, silent callback removal or post-effect check. The intended
owner-only contract remains authoritative, but the current mechanism and
continuation steps have not yet established it. Stop production edits at this
gate rather than certify the narrower passing subset.

Independent Stage 1 review confirms a second blocker: replacing both public
adapter aliases does not redirect the native driver's original dictionary.
The observed `_sqlite3.adapters` anchor is undocumented, and public aliases
cannot certify an already-replaced registry at first capture. The current
no-undocumented-hook constraint therefore leaves native lookup provenance
unestablished. Agree on a supported provenance contract before implementation;
do not infer a trusted native registry from a passing alias-identity check.

Both findings are Important and remain open. Correcting owner dispatch alone
does not clear Stage 1. The callback-registration characterization now forwards
keywords and executes a reverse collation; it is not proof of full inactive
API parity or active registration refusal, which require production coverage.

Evidence: `tldw_Server_API/tests/DB_Management/test_sqlite_publication_bindings.py` and
`.superpowers/sdd/2026-09-27-keyword-publication-sqlite-bindings/task-1-report.md`.
Independent findings are in the same workspace's `task-1-review.md`.
SQLGlot 25/29 placeholder characterization passes through the existing public
`Dialect.tokenize` API; this does not resolve the owner-permission blocker.

## Mechanism And Existing Patterns

Python supports both custom self-adaptation and registered adapter callbacks.
CPython's cursor execution obtains/prepares the statement, then adapts/binds
parameters, then steps SQLite. An authorizer or before-row check therefore
does not guard every callback between preparation and mutation.
[Python adaptation documentation](https://docs.python.org/3.12/library/sqlite3.html#how-to-adapt-custom-python-types-to-sqlite-values),
[CPython binding/step implementation](https://github.com/python/cpython/blob/3.12/Modules/_sqlite/cursor.c).

Repository scan found datetime adapter registration in Evaluations_DB.py and
Evaluations/user_rate_limiter.py. No ChaCha __conform__/adapter registration was
found, but that scan is not proof about every supplied parameter or process-global
adapter. Do not disable those ordinary adapters or mutate their registry to make
publication tests pass. Exact native types, custom parameter containers and
registered adapters for native types need a considered contract, not isinstance
checks or a claim that primitives can never be adapted.

## Options

| Approach | What Changes | Cost / Risk |
| --- | --- | --- |
| A: Narrow publication binding contract (recommended) | Armed publication accepts already-normalized native SQL values and covered built-in parameter containers; reject custom objects/containers and incompatible native-type adapter paths before preparation/binding effects. Domain conversion happens before publication. Ordinary SQLite use stays unchanged. | Must prove callback-free bind provenance across supported runtimes and preparation reentrancy; inspect existing caller values. Unknown provenance fails closed. No claim that one pre-call registry check handles concurrent global mutation. |
| B: Broader adapter compatibility | Design an explicit preparation phase which performs custom conversion outside the armed publication, snapshots command data, and separately proves the remaining native bind path is callback-free. | Larger API/caller changes, bounded batch memory and stale-data handling. Pre-adapting alone does not solve adapters registered for the converted native type. |
| C: Driver-level before-step interception | Evaluate a driver or lower-level execution layer exposing a proven hook after binding and before mutation. | New dependency/driver and pool/error/callback parity work; conflicts with current no-new-dependency scope unless separately approved. |

## Recommended Next Design Work

Choose A for the bounded SQLite publication interface, not a general SQL sandbox
or transaction framework. Define exact value/container eligibility, immutable
snapshots where needed, adapter provenance and preparation-callback rechecks,
and the unsupported global-mutation boundary. Require actual runtime evidence
before assuming an exposed registry or private hook is a stable supported API.
Keep mode/callback/pending-work preservation and single admission authority.

Required acceptance evidence:

- Original __conform__ native-loss probe must be refused before callback effects,
  with a whole-row independent observer proving no late durable write.
- Registered custom adapters, registered adapters for otherwise native values,
  custom sequence/mapping access, cached statements and executemany binding.
- Prior authorizer result objects are consumed and released within the protected
  callback scope; active results are exact built-in SQLite decisions, without
  changing ordinary inactive authorizer behavior. No finalizer can cause a late
  durable write during preparation or settlement.
- Reusing a cursor with unfinished callback-capable window/aggregate work cannot
  reset/finalize into a native rollback followed by a late durable bind. If
  normal registration APIs cannot be covered by connection-local eligibility,
  stop before claiming publication safety; no global cursor registry.
- A named placeholder/sequence mismatch cannot invoke a warning hook after
  admission, including `$name` and the declared SQLGlot floor.
- Ordinary adapter/converter behavior remains unchanged outside publication;
  normal domain values and batches remain usable when explicitly eligible.
- Rejected active binding cannot succeed after being caught; owner rolls back,
  retires state and allows a subsequent fresh generation.
- Actual Python 3.12 baseline and supported 3.13 focused binding/control evidence, current
  named regressions, lint/Bandit, parent whole-slice gates and independent scoped
  review before Task 2A completion or Task 2B dispatch.

Later Sync writer activation must convert SQLite deleted flags to exact `0`/`1`
before armed binding, while retaining native PostgreSQL booleans. Both Sync
conversation upsert and tombstone need admitted regression coverage. This is a
writer-task compatibility handoff, not a widening of Task 2A binding types.

Implementation follow-up: [SQLite Binding Boundary Plan](../plans/2026-09-27-keyword-publication-sqlite-bindings.md).
Preserve the selected subagent-driven execution method. No production patch,
PostgreSQL dispatch, commit/push or merge occurs before plan review and the
plan's runtime/provenance gate. Existing native-loss fixes remain preserved.
