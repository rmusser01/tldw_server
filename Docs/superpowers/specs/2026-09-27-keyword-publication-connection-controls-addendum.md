# Keyword Publication Connection Controls

Date: 2026-09-27
Tracking: TASK-12020.50.2, under TASK-12020.50
Status: Written revision approved by the user on 2026-09-27 after self-review
and independent re-review. Task 2A implementation is in progress; its actual
trace-callback evidence led to the fail-closed eligibility clarification below.
No keyword writer is activated.
Parent: [Keyword Publication Coordination](2026-09-26-keyword-publication-coordination-design.md)

## Purpose And Verified Gap

Enforce the parent's fresh-generation and unsupported-savepoint contracts at
the actual connections used by publication. Do not mistake managed depth or
driver transaction status for transaction identity.

The new `tests/DB_Management/test_keyword_publication.py` characterization uses
real SQLite and PostgreSQL connections. Four cases pass: raw savepoints and
rollback/BEGIN restarts leave the existing identity/depth/status checks unchanged.
These tests do not yet exercise a publication guard and do not prove that a
new guard is impossible. Six initial publication contracts remain RED because
the private entry is not implemented. Task 1's 40 passing tests remain separate.

Concrete surfaces:

- `CharactersRAGDB.get_connection` returns the actual SQLite connection and a
  PostgreSQL wrapper exposing its raw `_connection`.
- SQLite pool and direct backend creation use standard `sqlite3.connect`; ChaCha
  manager entry/exit and checkout disposal cannot observe intermediate raw control.
- PostgreSQL uses psycopg 3: cover every supported creation path. See the
  acceptance matrix for the current pool, constructor fallback, and direct
  backend `connect` paths.
- Driver contexts, properties, cursors, and scripts can initiate settlement
  independently of the ChaCha context manager.

An after-admission savepoint does not inherently release locks acquired before
it. Whole-transaction settlement ends the generation and releases those guards.
Nevertheless, savepoint composition stays unsupported inside publication;
this addendum does not weaken the parent's atomicity contract.

## Decision And Alternatives

Use capability-aware driver connection/cursor subclasses through the existing
factories, with a publication-only control fence referencing the same managed
generation as admission. Keep pool policy, authentication, tenant reset, row
factories, and ordinary transaction semantics intact.

Rejected alternatives:

- A proxy around the returned private handle misses retained raw connections
  and cursors. It is not sufficient as the enforcement point.
- Driver-status or server-transaction-ID checks alone may detect an ended
  generation, but cannot undo an early commit. They are supplementary checks,
  not permission to reuse an admission record.

No new transaction engine, savepoint stack, global connection/cursor registry,
dependency, scheduler, or public API is introduced. Connection-local capability
and callback bookkeeping are permitted; they are not a second authorization
or admission authority.

## Supported Boundary And Capability

This is an application correctness boundary, not a sandbox for hostile Python
code. AuthNZ, selected-owner predicates, RLS, and database permissions remain
the security boundaries. Arbitrary native-library calls, deliberate base-class
descriptor bypass, private driver mutation, or direct libpq transport use are
not supported publication interfaces.

Supported paths include `db.get_connection`, its raw PostgreSQL connection,
connection shortcuts, and cursors created through the repository's configured
factories, including cursors retained before entry. Their checks consult the
connection's current fence, not a token captured when the cursor was created.

Before its own SQL or guard acquisition, fresh publication entry must prove:

1. No ordinary, raw, native, implicit, or borrowed transaction is active.
2. The actual connection has the required control capability and known callback
   provenance. Unknown capability fails closed; do not wrap or replace it late.
3. No unsupported cursor factory, external queued pipeline, native transaction
   context, or connection mode can bypass the supported command path.

Eligible settlement modes are explicit:

- SQLite: transaction-free, `isolation_level=None`, and
  `autocommit=sqlite3.LEGACY_TRANSACTION_CONTROL` on the user-selected Python
  3.12 minimum (updated 2026-09-28). Boolean autocommit modes are not publication interfaces:
  `True` makes native settlement methods no-ops; `False` continuously opens
  transactions. Pin legacy mode explicitly in covered creation paths when that
  parameter exists on supported runtimes, preserving explicit BEGIN IMMEDIATE.
- PostgreSQL: transaction-free with `autocommit=False`; the existing manager
  owns the implicit or explicit transaction start and native settlement. Do not
  silently toggle an idle autocommit connection or upgrade an existing native
  context to make it eligible.

Reject incompatible modes before arming, without changing caller configuration
or pending work. After owner commit/rollback, verify that the actual transaction
ended before healthy retirement; a method returning is not sufficient evidence.

For PostgreSQL, if a factory issues a cursor without control coverage, mark
that connection ineligible for publication for the rest of its checkout life,
even if the default factory is later restored. A retained unguarded cursor
must not become safe merely because the current factory looks safe. Ordinary
use of that connection remains available; retire it normally before retrying
publication. Do not silently discard pending work to obtain a capable checkout.

Custom factories are not automatically trusted because they are callable.
Allow only the implementation's explicitly covered cursor types. Directly
constructing foreign driver cursors is unsupported; repository call sites must
be audited for that pattern before claiming coverage.

## Generation And Owner Settlement

One managed admission record remains authoritative. The raw connection carries
only a reference to that record's control fence; no duplicated owner/key state.
The fence identifies its actual connection, fresh generation, owner execution,
phase, and rollback-only state. Existing ConnectionState or legacy thread-local
state owns the record and checkout lease.

Phases:

| Phase | Allowed control | Required behavior |
| --- | --- | --- |
| Inactive | Existing ordinary behavior | No publication policy; prior callbacks and driver semantics remain effective. |
| Starting | Exact owner start only | Arm before BEGIN or psycopg's implicit start; one fresh generation. No commit/savepoint/restart. |
| Admitting / Active | None from callers | Authority SHARE and advisory locks precede product work. Reject raw controls before execution. |
| Settling | Exact outer-manager settlement | Commit only if not rollback-only; rollback on failure. Keep the fence armed until settlement finishes. |
| Retired | No admitted joins | Clear managed and raw references; a later owner creates a different generation. |

The existing outer manager stays the only commit/rollback owner. Its narrowly
scoped internal permit is bound to the connection, generation, execution, and
operation (start, commit, rollback, or disposal). A connection-wide Boolean
allowing arbitrary control during a mutation body is forbidden. No permit is
held while yielding application work. Driver-invoked callbacks, including the
prior SQLite authorizer during owner settlement, remain unprivileged: their
return decisions still apply, but reentrant connection controls cannot use the
owner's permit. Deny reentrant control before driver effects and test that path.

Rejected entry/join does not poison or settle another caller's pending work.
A forbidden raw-control attempt within an active admitted body is different:
deny it, mark that generation rollback-only, and prevent success even if the
caller catches the error. Strict nested mutation failures retain the same rule.

Commit failure triggers only the owner's permitted rollback. If rollback or
control cleanup fails, invalidate/discard the checkout through existing backend
policy; never return uncertain state as a healthy connection. Retirement,
operation disposal, failed acquisition, commit, and rollback clear all references.

## SQLite Mechanism

Use a connection subclass through the existing SQLite pool and direct backend
`factory` parameters. Track authorizer ownership from connection creation, rather than
guessing whether a plain connection has a callback. Do not install enforcement
on an externally supplied opaque connection.

SQLite's structured authorizer transaction/savepoint actions provide the SQL
control check, including commands executed by retained cursors. Compose with
the caller's tracked authorizer: publication may deny more, never turn an
existing denial or ignore decision into permission. Outside publication,
delegate existing decisions unchanged. Callback replacement/removal through
`set_authorizer` remains supported outside publication; reject it while active
before changing the installed callback. Do not log callback arguments or SQL.

Before arming a generation, reinstall the owned dispatcher through the real
`set_authorizer` operation so statements prepared while inactive cannot retain
an old permission decision. Reinstall again on retirement as needed to preserve
the caller's tracked policy. Cache invalidation is an acceptance-test requirement,
not a claim that changing a Python flag alone reauthorizes prepared statements.

Cover direct `commit`, `rollback`, connection-context exit, `close`,
`isolation_level`, and Python versions exposing `autocommit`, as well as SQL
BEGIN/COMMIT/END/ROLLBACK/SAVEPOINT/RELEASE. Do not change SQLite's device-label
or per-file BEGIN IMMEDIATE contract.

Reject connection and cursor `executescript` during publication before its
implicit commit or first script statement. The authorizer remains the fallback
for supported retained cursors; tests must show no implicit commit or script
mutation occurs. Do not split script text or add a SQL parser for SQLite.

Authorizer denial records a sanitized control violation on the active record.
Do not misclassify a prior authorizer's unrelated refusal as publication busy
or as a newly invented control violation. Preserve existing callbacks across
successful publication, failure, reuse, and owner settlement. If preserving or
reinstalling the dispatcher cannot be guaranteed, reject before entry or discard
after a failed cleanup; never clear an unknown security callback.

### Settlement-Time Callback Eligibility

Task 2A's real-driver regression proved that SQLite invokes a trace callback
after authorizing COMMIT. Refusing a reentrant control there can mark the
generation rollback-only too late to prevent the already-authorized commit.
Post-commit error reporting cannot restore atomicity. Progress callbacks can
also run inside settlement and have not established a before-effect abort path.

Therefore an enabled trace callback or progress handler is an incompatible
publication configuration. Track those registrations through the covered
connection methods and refuse fresh admission before owner SQL or guard
acquisition, preserving the registrations, mode, and pending work. Do not
silently remove, disable, or restore callbacks around settlement. Callback
registration/removal during publication is refused before changing driver state
and marks the current generation rollback-only. Ordinary callback behavior is
unchanged; after the caller explicitly removes an incompatible callback while
inactive, a fresh publication may be admitted. The supported prior-authorizer
composition and reentrancy tests remain mandatory.

Acceptance: replace the unsupported trace-settlement attempt with an actual
pre-admission refusal test proving no pending publication row is durable and
the trace registration still works outside publication. Cover an enabled
progress handler, explicit inactive removal/reuse, and attempted callback
replacement inside an admitted body. This narrows capability eligibility rather
than weakening rollback-only or claiming an uncertified callback is safe.

## PostgreSQL Mechanism

Use a psycopg Connection subclass and covered default Cursor subclass via
documented connection/pool factories. Configure the same connection class in
both pool-constructor branches, fallback `_new_connection`, and direct backend
`connect`. Keep every existing reset/configure hook and row factory.

Guard actual connection settlement/mode methods and context entry/exit. Guard
native `transaction()` at context entry, including contexts constructed before
publication, so denial occurs before psycopg savepoint bookkeeping changes.
Do not build another psycopg transaction stack.

The covered cursor checks `execute` and `executemany` before dispatch, including
prepared queries and retained cursors. Use the existing sqlglot PostgreSQL
tokenizer to recognize statement boundaries and leading control commands.
Require `standard_conforming_strings=on`, using documented connection parameter
status before owner start, not a SQL probe that could open a borrowed transaction.
Missing/unknown/off status refuses admission unchanged. Recheck before and after
covered dispatch and before owner commit; an unexpected change marks rollback-only.
Reject SET/SET LOCAL/SET SESSION/RESET affecting this parameter, plus RESET ALL,
while publication is active. This also detects indirect changes through
`set_config` without inspecting or interpolating its data parameters. Owner
rollback remains available after a mode violation. Ordinary connections may
still use other modes; this is not a server-wide configuration change.

No regex-only parsing, substring ban on quoted words, or new parser dependency.
Reject multi-statement commands before their first statement; product batches
use individual statements or executemany. Accept supported str/bytes/Composable
inputs after driver-compatible rendering, without interpolating data parameters
or retaining/logging SQL. Classification failure is a fixed, fail-closed error.

Reject `BackendConnectionWrapper.executescript` while publication is active,
before its existing semicolon split or first dispatch, just as SQLite scripts
are refused. Raw-cursor classification alone cannot protect that wrapper from
partially executing a script. Keep its ordinary behavior unchanged; do not add
a script parser or imply that a split script is a supported publication batch.

Reject BEGIN/START TRANSACTION, COMMIT/END, ROLLBACK/ABORT, SAVEPOINT/RELEASE,
PREPARE TRANSACTION and prepared-transaction settlement during publication.
Also reject SQL SET TRANSACTION and SET SESSION CHARACTERISTICS AS TRANSACTION,
and deny native two-phase methods before state changes. Do not ban unrelated
SET commands: the existing bounded admission timeout setup must still work.
Commented, mixed-case, semicolon-containing, quoted and parameterized forms need
behavioral tests. This is command control, not inspection of arbitrary stored
functions or a replacement for database permissions.

Advanced server cursors, stream/copy entrypoints, externally managed pipelines,
custom cursor factories, and changes to transaction characteristics are not
publication writer interfaces. Reject them while active or reject entry when
their retained/queued state lacks proven control coverage. Preserve ordinary
behavior outside publication. Driver-internal executemany pipeline use is not
a public pipeline bypass: it must finish within the covered method and have
behavioral rollback/commit coverage.

Prefer documented extension points and public APIs. A private psycopg hook is
not silently assumed stable; if implementation needs one for an actual uncovered
path, record the exact path and add a supported-version contract before expanding
this design. Do not add a low-level libpq proxy or prepared-query registry.

## Errors And Unchanged Policies

Use a fixed-message backend control-violation type and map it through the
existing ChaCha domain-error boundary. An active violation marks rollback-only
before raising; owner exit cannot commit after a swallowed violation. Do not
expose SQL, parameters, callback diagnostics, or driver exception chains.

Admission-busy remains phase-aware: only structured SQLite busy or sanitized
PostgreSQL 55P03 during authority/advisory acquisition maps to busy. Control
violations, normal row timeouts, cancellation and deadlocks do not map to busy.
The stable namespace, five-second total PG budget, stricter prior deadlines,
authority-before-product order, owner/RLS checks, and immutable Sync conflicts
are unchanged.

## Implementation Boundaries

Extend Task 2, rather than add a parallel workspace implementation:

- Original private `chacha/keyword_publication.py`, ChaCha delegates/errors and
  existing manager hooks, `chacha/operation_scope.py`, and publication contracts.
- A focused private `backends/publication_control.py` for the minimal control
  protocol/error; driver-specific subclasses stay beside their existing backend.
- `backends/sqlite_backend.py` and `backends/postgresql_backend.py` connection
  and cursor creation/control plumbing; base error exports only if necessary.
- Focused `tests/DB_Management/test_publication_connection_controls.py` plus
  existing backend factory/pool reset, transaction, redaction, and disposal tests.

Keep backend modules free of imports from the ChaCha DB or domain stores;
connect through the private protocol/reference. No keyword writer activation
or unrelated backend refactor belongs to this addendum.

## Required Acceptance Evidence

Tests run on actual admitted transactions on SQLite and official-fixture PG,
not just the old validators. Preserve the existing characterization as historical
evidence, and add the new refusal/atomicity tests without deleting coverage.

1. Retained connection/cursor and `db.get_connection` cannot commit, rollback,
   restart, savepoint, release, or implicitly settle an active publication.
   Observe pending rows and guards from an independent connection.
2. Controls are refused before driver effects; swallowed errors force complete
   owner rollback. Raw/native/ordinary borrowed rejection leaves pending work
   and connection configuration unchanged.
3. Connection-context settlement, property setters, transaction contexts created
   before entry, scripts, custom factories and PG advanced modes follow the
   supported-boundary rules. Check driver bookkeeping and connection reuse.
   Incompatible SQLite/PG autocommit modes are rejected unchanged before entry;
   supported owners actually end the transaction on commit and rollback. Include
   Python 3.12+ real-mode cases rather than mocking those settlement semantics.
4. SQLite prior allow/deny/ignore callback decisions survive success, rollback,
   commit fault, disposal and reuse. Active callback removal is refused.
   A callback cannot reuse an owner settlement permit for reentrant control;
   refusal by the callback itself is preserved, including cleanup failure.
   Warm cached controls before entry and prove they remain refused while active;
   prepared permission must not survive into a later generation.
5. PG pool, constructor fallback, and direct creation paths all provide
   capability. The original no-pool path was retired on dev before the
   December port; psycopg-pool is required and the old path stays removed.
   Verify tenant reset/RLS, actual SQL statement classification and
   covered executemany behavior; no gate passes on a mock-only capability flag.
   With standard-conforming strings off, refuse entry without changing the
   setting. With it on, verify ordinary/escape/dollar-quoted strings against
   actual PG, deny attempts to change/reset it, and detect parameterized indirect
   changes. Verify wrapper scripts are refused before their first mutation.
6. Sole-owner start/commit/rollback succeed with the exact internal permits;
   permits never authorize another execution. Failed start/acquisition/commit/
   cleanup cannot leave a reusable token or healthy-but-uncertain checkout.
7. Inactive connections retain ordinary commit/rollback/savepoint/script/native
   context behavior and existing custom-factory/authorizer semantics. A failure
   in these regressions is not waived as a publication-only test concern.
8. Run original Task 2 fresh/join/generation/rollback-only/timeout/property/race
   contracts and named transaction/operation/redaction regressions, then review
   shared control plumbing before integrating any writer.

No commit/push while the preserved merge gate fails. No route enablement, CI
cancellation, or fabricated human Change summary. User approval of the written
addendum precedes revision of the implementation plan and Task 2 execution.

## Design Review Record

Self-review clarified callback reentrancy and SQL transaction-characteristic
commands. Independent review identified lexical-mode and autocommit eligibility
gaps plus the PostgreSQL wrapper script boundary; the requirements above address
all three. SQLite direct creation is included alongside its pool path.
Independent re-review approved these corrections with no residual design finding.
These are written-design corrections, not passing implementation evidence.
Supported-version behavior, including Python 3.12+ modes and psycopg deferred
contexts/internal pipelines, remains a required Task 2 verification gate.

## Primary References

- [Python SQLite API and transaction control](https://docs.python.org/3/library/sqlite3.html)
  documents connection factories, authorizers and script settlement behavior.
- [SQLite authorizer contract](https://www.sqlite.org/c3ref/set_authorizer.html)
  describes one callback per connection and prepare-time checks.
- [SQLite authorizer implementation](https://github.com/sqlite/sqlite/blob/master/src/auth.c)
  expires prepared statements when the authorizer is installed. Runtime tests
  still verify this on supported Python/SQLite versions.
- [Psycopg connection API](https://www.psycopg.org/psycopg3/docs/api/connections.html)
  and [pool connection classes](https://www.psycopg.org/psycopg3/docs/api/pool.html)
  provide the supported extension points.
- [PostgreSQL string parsing modes](https://www.postgresql.org/docs/current/runtime-config-compatible.html)
  and [Psycopg parameter status](https://www.psycopg.org/psycopg3/docs/api/objects.html)
  explain the lexical-mode invariant and its transaction-free inspection.
- [SQLGlot tokenizer](https://github.com/tobymao/sqlglot/blob/main/sqlglot/tokens.py)
  is already a repository dependency; no new parsing package is required.

Historical read-only inspection: Python 3.11.13, SQLite 3.49.1, psycopg 3.3.3
and sqlglot 29.0.1. At that checkpoint the project permitted Python >=3.11,
psycopg >=3.1 and sqlglot >=25. The user raised the Python minimum to 3.12 on
2026-09-28; installed-version inspection is not support-range certification.
