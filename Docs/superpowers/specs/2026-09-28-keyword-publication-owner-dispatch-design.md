# Keyword Publication Owner Dispatch Correction

Date: 2026-09-28
Tracking: TASK-12020.50.2; runtime-policy companion TASK-13393.
Status: Written revision approved by the user on 2026-09-29. Owner-dispatch
Stage1 and lifecycle/outcome Stage2 cleared independent spec and quality review.
Stage3 bindings/capability/configuration and Stage4 whole SQLite acceptance
are reviewed complete. The final whole-task review's four findings were closed
by one consolidated fix and scoped re-review. Parent TASK-12020.50.2 remains
In Progress: PostgreSQL publication, writers and routes are not certified.
Parent: [Binding reassessment](2026-09-27-keyword-publication-binding-boundary-reassessment.md).

ADR check: required, [ADR-319](../../ADR/319-keyword-publication-native-owner-dispatch.md)
records the user-approved durable ownership correction. Existing ADR-020's
database boundary/storage defaults remain governing. Implementation acceptance
is separately gated by the tests and reviews below.

## Intent And Revised Baseline

Preserve atomic workspace metadata and keyword publication: a failed owner
must not leave a callback's late autocommit write, and success must describe the
actual native settlement outcome. Ordinary inactive SQLite remains unchanged.
This is application correctness, not a hostile-Python or cross-connection
sandbox. Retained handles issued by the configured factories remain covered;
deliberate base-class/private-driver bypass remains outside the boundary.

The user explicitly made Python **3.12** the minimum supported version.
Future acceptance uses actual 3.12 as baseline and actual supported 3.13, not
the old root 3.11 environment. Existing 3.11 measurements remain historical.
Psycopg >=3.1 and SQLGlot >=25 remain unchanged.

TASK-13393 separately aligns packaging, installer/preflight checks, first-party
images, active CI and current setup guidance. This revision does not silently
claim those operational changes have already landed. Pin documented
`autocommit=sqlite3.LEGACY_TRANSACTION_CONTROL` in both SQLite creation paths;
boolean modes remain ineligible. No 3.11 fallback is required by new work.
[Python transaction control](https://docs.python.org/3.12/library/sqlite3.html#transaction-control).

## Why The Previous Mechanism Is Insufficient

The existing rollback permit exempts every public dispatch in the same owner
execution. Deferred finalization can borrow that exemption, end the native
transaction and issue a literal late write. Consuming the wrapper's reference
cannot control a caller's retained object lifetime.

The original bind-only repair also requires certifying the native adapter
registry. Replaced public aliases do not establish its identity, and the
observed `_sqlite3.adapters` anchor is not a documented contract. Moving the
same ambient permission or taking another registry snapshot does not solve
either root issue. Five observer-backed failures established the pre-correction
baseline; their original assertions remain acceptance cases for this revision.

## Approaches

| Approach | Consequence |
| --- | --- |
| **Closed native dispatch and internal owner transitions (recommended)** | Prevent callback SQL from reaching the driver while a native command or transition is in flight. Registry identity is no longer an atomicity dependency. Keep exact input snapshots; native registered adapters may run under the fence. |
| Native registry anchor plus owner correction | Adds an implementation-specific exception and runtime maintenance without removing the need to fix owner privilege. Not selected. |
| Different driver or lower-level before-step hook | Adds driver/pool/callback parity work and a dependency for a problem addressable at the existing public interface. Not selected. |

This changes the earlier Approach A's means, not the owner's atomicity goal.
**It withdraws the claim that registered adapters for exact native values never
run.** Custom input adaptation remains refused before preparation; registered
native adapters retain native behavior, but cannot reenter the covered DB path.
No registry getter, provenance cache, adapter invocation for validation,
registration monkeypatch or global adapter lock is introduced.

## One Authority And Two Dispatch Paths

The existing admission record owns connection/generation/execution/phase,
rollback-only state, one in-flight native dispatch marker and owner transition
state. The actual connection carries only that record's reference. No second
registry, owner token authority, cursor registry or transaction engine.

**Public driver path:** only active application work between native calls may
start a command. Check current connection, generation and owner execution;
refuse while starting/settling or while another native dispatch is in flight.
Retained cursors consult the live record. The fence surrounds native prepare,
bind, cursor reset, stepping and result conversion, not just SQL authorization.
Reentrant calls cannot reset the outer command's refusal attribution. A caught
active refusal still marks the generation rollback-only, and the enclosing
dispatch reports its own failure even if a callback returns a valid value.
Cursor allocation, close/reset and connection shortcuts are covered too.
Shortcuts use private native delegates inside one public dispatch, not a nested
public `cursor().execute()` that either refuses itself or borrows owner privilege.
Returned cursors remain the configured covered type; inactive signatures and
keyword forwarding remain native-compatible.

**Internal owner path:** the outer manager calls narrowly scoped private
connection operations for fixed BEGIN IMMEDIATE, the FTS5 checkpoint below,
commit, rollback and disposal.
These operations verify the same record and invoke documented sqlite3 native
methods directly. They do not call public wrappers under an ambient permit.
Structured authorizer decisions recognize only the currently executing internal
owner operation; public reentry is refused before reaching that authorizer.
Public generation validation never contains a rollback/commit exemption.

The owner start uses the already-pinned admission connection, not a health-probe
SQL path through `get_connection()`. Recheck that it is transaction-free before
the actual BEGIN. If a pre-start borrower appeared, reject and detach the
provisional record without settling/discarding that borrower's pending work.
Track whether the native owner actually began before applying owner cleanup.

Rollback/disposal remain available through the internal path after native loss
or rollback-only failure. Preserve the fence through actual settlement and
callback/cache cleanup. Verify transaction end before healthy retirement;
discard uncertain checkouts through existing backend policy.

### SQLite FTS5 Pre-Commit Checkpoint

Approved on 2026-12-11 after Task 3 exercised real keyword and flashcard
writers. SQLite FTS5 can defer index segments or row totals to native commit.
The owner flushes these writes **before** settlement. It observes writes to
the built-in ChaCha FTS5 storage tables and confirms execution in the same
dispatch. Normally the native change count is enough. A successful DML
`RETURNING` can buffer index work before updating that count, so the
executing statement's result metadata confirms its own observed writes.
Statements that only prepare trigger code do not require a checkpoint.
SQLite can execute virtual-table updates and deletes under a prior IGNORE,
so detection does not treat IGNORE as a no-op or change the prior decision.
The owner uses one fixed nested checkpoint (savepoint then release) on the
already active transaction. The checkpoint never publishes rows, introduces a new
owner, or opens a public savepoint API. Advisory locks and PostgreSQL
settlement are unchanged.

Private dispatch verifies the same live connection, execution and admission,
with no in-flight command, callback, or rollback-only state. Only the fixed
savepoint actions and the engine's bounded operations on the observed FTS5
shadow tables are authorized for this dispatch. Ordinary SQL, callback
reentry, caller-issued savepoints (including the reserved name), and later
settlement SQL remain fenced. A prior authorizer must return exact OK for
checkpoint actions; both DENY and IGNORE abort the publication. Renew native
authorizer decisions before checkpoint dispatch so cached FTS statements
cannot inherit older approvals.

If the checkpoint fails or is interrupted, use the existing owner rollback
and checkout-retirement rules. Never attempt commit after a failed or denied
checkpoint. A rollback failure discards the checkout without replacing the
original process-control exception. Verify that concurrent readers cannot see
base or index changes before owner commit, that failure preserves both, and
that tokenless writes and indexed terms pass on the supported SQLite runtimes.

## Checkout Identity Survives Cleanup

A connection-only fence is insufficient if public teardown detaches that
connection and a callback reacquires an unarmed one through the same store.
Current `close_connection()` and pool `clear_thread_local_connection()` clear
cached state in `finally`, even after guarded close is refused. This is a
supported lifecycle path, not the excluded independent-connection bypass.

Before any public lifecycle mutation, consult the existing state/connection
admission. Refuse close, release, invalidation, cache detachment/replacement and
backend shutdown while that generation is live. Check before entering a
clearing `finally`, changing pool flags, releasing a managed backend reference,
or replacing thread-local state. Cover the shared release/return helpers and
pool pruning as well as the named close methods; do not patch only one caller.
Ordinary inactive failed-close detachment remains unchanged.

Public acquisition may return the same pinned checkout only between active
native commands. Starting, settling, in-flight dispatch and lost-generation
acquisition refuse before health-probe SQL or allocation. No public fallback
may replace a live admitted checkout. Use the existing pool lock for short
admission attachment/retirement and teardown checks where pool-managed; shutdown
preflights all affected handles before changing `_closed` or detaching any.
Do not hold that lock across the owner body or add a second lock hierarchy.

Only the internal owner disposal path can close/invalidate the pinned handle.
Keep the original state's admission reachable until native close and callback
cleanup finish, including when disposal fails; only then retire and detach an
unusable checkout. A deferred callback that catches teardown refusal still
cannot reacquire or autocommit through this store. After retirement, normal
acquisition and a fresh admitted generation work. Reuse the existing admission
reference and checkout policy, not a new store-wide connection registry.

## Commit Outcome Must Not Be Rewritten After Authorization

Owner transition privilege and callback lifetime are separate problems.
During the tracked prior-authorizer callback, consume only exact built-in
OK/DENY/IGNORE decisions and release the wrapper's result inside that scope.
Recheck failure state before returning an owner COMMIT authorization. A prior
denial/ignore remains authoritative; non-exact decisions fail closed. Refused
reentry before COMMIT authorization prevents successful owner publication.

Record the final COMMIT authorization point on the same admission record.
After that point, public SQL/control/configuration reentry is still refused
before effect, but must not poison an already-authorized settlement into a
false failure result with committed rows. These late refusals are isolated
callback errors, not a new owner-body failure. Actual native commit failure
still follows rollback/disposal policy. This is an outcome boundary, not a
second owner permit or permission for callback SQL.

Test both sides: reentry inside the prior-authorizer decision aborts COMMIT;
deferred finalization after the final decision cannot write and cannot turn a
successful native COMMIT into a reported rollback. Keep trace/progress handlers
ineligible and native callback-capability registration tracked/refused; this
revision does not silently expand those unsupported configurations.

## Durable Outcome And Cleanup Failure

COMMIT authorization is not proof of COMMIT completion. Keep the native outcome
on the same admission separate from authorization and checkout health. Mark
`committed` only after native COMMIT succeeds and transaction end is verified;
mark `rolled_back` only with verified owner rollback or verified automatic
rollback. If settlement raises after the transaction disappears and its result
cannot be established, report `unknown`, discard the checkout and do not claim
rollback merely because a later native rollback returned without work.

Cleanup failure must still be surfaced. After confirmed COMMIT, raise a narrowly
scoped `KeywordPublicationCommittedCleanupError(CharactersRAGDBError)` with a
fixed sanitized committed-but-cleanup-failed message, without driver causes or
callback text. It does not change the committed outcome. Known rollback and
unknown settlement retain distinct fixed failure diagnostics; neither receives
the committed subtype. Preserve the fence and invalidate unsafe checkouts in
all three cases. This is one domain error, not a generic transaction-result API.

Before writer activation, audit publication exception consumers. They must
recognize the committed subtype before broad DB-error handling: keep the durable
domain result, surface/log the cleanup diagnostic, and never translate it to
`publication_failed`/rolled-back or blindly replay writes. Optional postcommit
work still follows only confirmed COMMIT. The existing cleanup regression that
expects a DB error alongside a durable row must gain an explicit committed-error
assertion, not be replaced with a rollback assertion or suppressed exception.

The parent's strict-failure rule continues to cover owner-body/native commit
failures before confirmed settlement. A late refused callback and an actual
checkout-cleanup failure are distinct: the former cannot manufacture owner
failure; the latter is reported with the already-established durable outcome.

## Configuration Entry Points

Refuse public connection configuration changes throughout the live generation
before native conversion, callback release or effect. This includes Python 3.12
`setconfig()`, `setlimit()`, mode setters and callback/capability registration,
not only SQL PRAGMAs and the currently overridden methods. In particular,
`SQLITE_DBCONFIG_ENABLE_TRIGGER` can disable main-schema triggers through native
configuration. Test this actual entrypoint and argument-conversion reentry;
retaining the SQL authorizer alone does not cover it. Preserve inactive native
configuration behavior and do not silently toggle options to obtain eligibility.
[Python connection configuration](https://docs.python.org/3.12/library/sqlite3.html#sqlite3.Connection.setconfig),
[SQLite configuration options](https://www.sqlite.org/c3ref/c_dbconfig_defensive.html).

## Binding And Inactive Compatibility

Keep owned exact tuple/list/dict snapshots and exact native leaves, full finite
batch validation before first dispatch, and existing tokenizer style checks.
Reject custom objects/containers, unsafe lazy batches and named-sequence warning
paths before their callbacks. Trusted bool/date/UUID normalization occurs in
later domain writers before entry, not inside the armed binder.

A registered native adapter may transform a value as in ordinary sqlite3.
Harmless adapters work; nested SQL, transaction/context, mode/callback or
registration changes are refused by the current dispatch/transition fence.
No distinction between supposedly harmless and dangerous registry entries is
used for admission. Adapter alias replacement and malformed key comparison
must not bypass the fence. Concurrent process-global registration does not
gain a deterministic value-conversion guarantee from this DB transaction.

Inactive native signatures, keyword forwarding, adapters, converters, callbacks,
pending work and ordinary retained cursor behavior remain unchanged. No GC
settings or callback registrations are disabled to achieve publication safety.
Callbacks released after retirement are ordinary later work, not an extension
of this generation; do not claim arbitrary retained-object lifetime control.

## Acceptance Evidence

| Input/window | Required assertion |
| --- | --- |
| Deferred finalizer during rollback, literal SQL | Independent whole-row baseline unchanged; no public borrowed cleanup privilege; later fresh generation works. |
| Starting transition and callback allocation | Public DML/control cannot run before BEGIN; actual borrower-side pending work and transaction stay intact after refused entry, not merely an unchanged external observer. |
| Active native adapter and custom registry key comparison | Zero nested driver effects, caught reentry poisons the owner, observer baseline unchanged; harmless native adapter still commits correctly. |
| Both adapter aliases replaced before first capability use | Same atomicity results without reading a registry or native identity anchor. |
| Immediate/non-exact authorizer result, retained window reset | Existing observer-backed regressions preserved; reject incompatible capability before owner SQL where required. |
| Pre-authorization and deferred post-authorization COMMIT reentry | First aborts; second performs no extra write and reports the actual successful owner outcome, not false rollback. |
| Competing shutdown at final COMMIT permission/record boundary | Refusal and final authorization use the existing pool RLock atomically; refusal-winning schedules roll back, authorization-winning schedules remain effect-free and report native truth. No lifecycle lock spans native settlement. |
| Deferred same-store close/release/invalidation then reacquisition | Each public lifecycle path refuses without cache/state detachment; subsequent same-store acquisition or retained-handle write cannot leave a late durable row. Normal fresh acquisition works after retirement. |
| Pool shutdown/pruning and admission attachment | No live-generation cache detachment or flag change; preflight/attachment use existing synchronization, including shutdown from another thread. |
| Confirmed COMMIT then callback/cache cleanup failure | Observer contains exactly intended owner rows; committed-cleanup subtype survives broad error consumers without rollback labels or blind retries; unsafe checkout is not reused. |
| Failed/uncertain settlement then cleanup failure | No false committed subtype or fabricated rollback result; original atomicity fault assertions remain enforced. |
| KeyboardInterrupt/cancellation after native COMMIT before verification | Preserve the process-control exception object, report the unverified internal outcome as unknown, discard/retire the checkout and allow fresh publication; do not fabricate rollback from transaction absence. |
| Process-control interruption during verified committed cleanup | Preserve committed truth and the original process-control exception while discarding the unsafe checkout. |
| Cached statements, shortcuts, cursor allocation/close/reset, fetch/iteration | Same live-generation and in-flight fence; native loss cannot be followed by autocommit work; ordinary shortcut delegation does not refuse itself. |
| Native `setconfig`/`setlimit` and argument conversion | Armed changes refuse before configuration/conversion effects; trigger option stays unchanged, owner failure is sticky before authorization, and inactive behavior remains native. |
| Caught refusal, unrelated policy deny/ignore, cleanup, reuse | Per-command attribution does not erase sticky failure or mislabel an unrelated driver error; no healthy reuse of uncertain checkout. |

Run official fixtures and independent observers on actual 3.12/3.13, preserve
the original failure cases rather than replacing them with mocks, and verify
current named backend regressions. Ruff, touched-scope Bandit, shard coverage
and independent full Task 2A review remain completion gates. PostgreSQL
publication, writer activation, routes, commit/push and merge remain gated.

## Feasibility Evidence And Limit

One disposable actual Python 3.12.11 / SQLite 3.49.1 probe used documented
Connection/Cursor subclasses, an in-flight public-command fence and internal
native rollback. A native int adapter attempted duplicate INSERT OR ROLLBACK
and then a late INSERT after both public registry aliases were replaced.
Both calls were refused; the owner transaction stayed alive until rollback.
An independent connection saw only the original row. Public SQL after native
rollback, while still settling, was also refused. No registry was inspected.

Another disposable native 3.12 probe checked the obvious settlement endpoints:
public SQL inside the pre-authorization policy caused native COMMIT denial and
rollback, leaving only the original row. After successful native COMMIT, a real
GC callback released a caller-held finalizer during settling; its late INSERT
was refused without marking the owner failed. The observer saw only the original
and intentionally committed owner rows. GC registration was restored.

This is evidence for the mechanism, **not production certification**. The probes
do not establish complete callback registration, the full post-authorization /
pre-native-effect window, cleanup parity or every driver entrypoint. Those are
the acceptance tests above.
The five established pre-correction safety REDs remain preserved acceptance
cases, not a claim that all five still fail after implementation. At the
Stage1 handoff, binding/capability cases and whole-checkpoint review remained
open. The disposable probes are not certification; subsequent production
acceptance is recorded below.

## Review And Handoff

Self-review must resolve phase/commit timing, fresh borrower preservation,
shortcut nesting, refusal attribution, same-store checkout lifecycle and
committed cleanup reporting without a second authority. Independent initial
review found the lifecycle escape and cleanup-outcome ambiguity; this revision
adds their explicit boundaries and acceptance cases. Those written-design
reviews alone did not establish production proof or close later parent gates.
Narrow independent re-review on 2026-09-28 found no additional written-design
finding and confirmed both corrections at the contract level only. Lifecycle,
authorization-to-effect timing, real consumer outcomes and inactive compatibility
remain actual implementation verification gates.
The user approved this written revision on 2026-09-29. Revise the existing
binding continuation plan to implement owner/public dispatch isolation first,
then binding/compatibility, with actual 3.12 baseline gates. Preserve the
already-selected subagent-driven execution; do not redispatch completed
parent Task 1 or reset the repository's three-attempt rule.

## SQLite Implementation Acceptance

On 2026-09-29, all four approved implementation stages completed. Final
publication matrix: 483 cases each on actual Python 3.12.11 / SQLite 3.49.1 /
SQLGlot 30.20.0, Python 3.13.13 / SQLite 3.53.4 / SQLGlot 29.0.1, and
Python 3.12.11 / SQLGlot 25.0.0. Each retains the original 465 and all 18 final-fix cases;
zero failures/errors/skips. Named regressions 146 on 3.12 and 121 on 3.13 include
the official ordinary PG cases and unchanged sibling cleanup coverage.

The whole-Task2A review found final authorization/refusal interleaving,
process-control unknown retirement, sibling premutation and six owned style
sites. One consolidated fix and same-reviewer scoped re-review addressed all
four, with no new fix-diff breakage. Production Bandit 0 findings/errors, no new
Ruff findings, scoped formatting/compile/whitespace and shard guard clear;
inherited lint/format/test-harness findings are explicitly classified.

Exact frozen runs, warning/quality classifications and handoff are recorded in
the [implementation plan](../plans/2026-09-27-keyword-publication-sqlite-bindings.md#final-sqlite-acceptance).
Controller and reviewer parsed all five actual XMLs and verified all 41 frozen
inputs before documentation closeout; protected parent slices/index/HEAD remain
unchanged. This closes SQLite Task2A only, not PostgreSQL publication, writer
participation, committed-cleanup consumer mapping, route enablement, operational
Python-floor migration or overall TASK-12020.50.2. No commit/push/CI action.
