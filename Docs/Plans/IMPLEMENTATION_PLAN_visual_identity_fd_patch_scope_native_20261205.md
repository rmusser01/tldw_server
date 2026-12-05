# Visual identity descriptor spy scope follow-up

Associated task: `TASK-13260.278.18.83` (Root recorded the association before these edits).

The old-fcab macOS Python 3.13 owner reported two observed closes where
`test_same_dir_temp_write_closes_fd_when_fdopen_fails` expected one. Its two
monkeypatches change the shared stdlib `os` module. The production helper has one
owned close on the forced `fdopen` exception path. The historical extra close's
origin is unknown; no production defect or flaky-test classification is claimed.

## Stage 1: Preserve source and demonstrate observer interference

**Goal**: Execute only the actual named helper/test bodies with a distinct owned
ordinary descriptor closed at the delegating `mkstemp` boundary.

**Success Criteria**: The original fixture fails its original one-close assertion.
Both descriptors are live and distinct before the noise close. Cleanup tracks
successful real closes and never closes an already-released numeric descriptor.

**Tests**: Strict isolated AST projection; no application, PIL, SDK, conftest, DB,
model, engine, FFI, thread, socket, listener, signal, GC, or network startup.

**Status**: Complete

## Stage 2: Narrow the fixture and retain discriminating assertions

**Goal**: Replace only this fixture's shared-module patches with a lexical
`storage.os` `SimpleNamespace`, and compare the opened and closed descriptors.

**Success Criteria**: Original raises, close-count and tempfile-absence assertions
remain. The actual body passes with the same interference. Missing owned close,
wrong still-live descriptor, and leaked tempfile mutants fail their intended
actual-body assertions.

**Tests**: Positive actual-body control and three exact negative mutants. The
helper executes with the live carrier dictionary as its globals. No installed
module is fabricated. Module alias isolation does not claim concurrent safety
for callers of this same storage module.

**Status**: Complete

## Stage 3: Verify the scoped candidate and freeze for review

**Goal**: Preserve production and all other test bodies while recording truthful
local evidence and the remaining hosted qualification gate.

**Success Criteria**: Whole-byte one-function inverse, original assertion ASTs,
syntax, scoped baseline/current Ruff/Black/Bandit and quality checks recorded;
actual candidate hashes frozen. No staging, commits, pushes, hosted operations,
or protected `.llamacpp.lock` reads.

**Tests**: The pure CI control only, with autoload/conftest/faulthandler disabled
and fatal import/startup guards. No local full-module collection. Original
production SHA256 is
`9a6aa45c77fbda7e5e665221898e5db50777106c80972ad3a23e59d1b8b221ee`;
original test SHA256 is
`916fc0b02f8c648dbae1898f575db2497f2178280ffad470c19ab6e9e8762cde`.

**Status**: Complete

ADR assessment: no new ADR is required. This changes a test observer's scope,
without changing storage architecture, ownership, security, or production
behavior. Root owns shared parent tracking and Git/publication. Actual macOS
Python 3.13/full-owner qualification remains open after the local proof.

Local TDD: the original actual body failed its one-close assertion under the
controlled distinct descriptor close (one failure, 0.09s); the lexical fixture
then passed all four controls (0.09s). The three negatives are accepted only when
the traceback terminates at their intended actual-body assertion: original
close count, new descriptor identity, or original tempfile absence.

The first collection attempt was refused before application code loaded because
pytest tried to import the package parent; its cleanup also attempted explicit
GC and was refused. A metadata-prefix projection then hit pytest's file-identity
check. Neither setup result is counted as RED. The successful private projection
changes only `ROOT` to the fixed repository literal; its exact byte inverse is
checked. Plugin autoload, conftest, faulthandler, unraisable-exception GC cleanup,
thread-exception plugin and cache provider are disabled. The application/SDK/FFI
import and process/thread/socket/signal/explicit-GC guards recorded zero attempts
for the actual-body RED/GREEN. This is a fixed trusted-code boundary, not an
untrusted-code sandbox or full-owner/native qualification.

Final scoped controls: **4 PASS in 0.10s**, zero forbidden import/startup
attempts. The close tracker forwards other owners' closes unchanged and disarms
only successfully closed descriptors from its own known set. Original test
module assertions are **23 -> 24**, adding only descriptor identity; the original
raises block and two target assertions are AST-exact. Replacing the one changed
function with its baseline bytes restores the entire original module SHA256.
Production bytes are exact. Both changed Python files compile without imports.
The private control copy's sole fixed-`ROOT` projection has an exact byte inverse.

Scoped `test_quality_triage.analyze_file` reports no flags for the baseline,
current test, or new control. Ruff retains the baseline `I001` at line 1 of the
existing test and has no new findings; its unrelated import order is preserved
for the one-function byte inverse. Baseline and both current files pass Black
using separate stdin invocations. An earlier two-file Black invocation attempted
a multiprocessing manager's local socket bind and was refused by the sandbox;
it exited with an infrastructure error and is not a formatter/test pass. That
manager mode was not retried or escalated, and no process was signalled.

Raw Bandit: baseline **23 LOW B101 + 2 MEDIUM B108**; current **37 LOW B101 +
2 unchanged MEDIUM B108 + 1 new MEDIUM B102**, no HIGH or scan errors and no
suppression. The B102 is the explicit trusted-AST execution site in the pure
control. Its inputs are only the two fixed named checked-in functions, with
decorators/defaults refused, fixed stdlib/pytest namespaces and three literal
negative mutations. No user/environment code, application import, fake installed
module, or external source enters it. This is an intended trusted-test operation;
independent security review remains required before publication.

Evidence is frozen under `/private/tmp/visual-identity-fd-scope.0D5oTk/` with raw
execution receipts, baseline snapshots, inverse/static summary, source diff and
candidate manifest. These local controls qualify the fixture observer and its
cleanup discrimination only. The historical extra-close origin, actual macOS
Python 3.13 rerun and full-owner acceptance remain open. No shared task/global
plan, production, CI/admission/budget, Git/index/ref, Task155 source, or protected
lock was edited or read outside the authorized scope. Root owns publication.
