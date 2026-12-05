# Jobs encryption fixture key and skip diagnosis repair

Associated task: `TASK-13938`, officially activated and refined through
backlog-py before edits. The archived `TASK-13938.1`, original acceptance
criteria, definition of done and historical notes remain intact.

The D9 Jobs reports contain two skipped encryption cases. All three fixture key
expressions decode to 33 bytes; production requires exactly 32. The existing
probe conflates every `None` result with backend unavailability. Root also bound
two neighboring valid-key encryption cases as passing in the same SQLite
report. These facts support this fixture repair; they do not establish backend
availability for another context or promote any skipped case to verified.

## Stage 1: Prove invalid inputs and the broad skip

**Goal**: Exercise the actual strict decoder bodies and original setup prefixes
without importing the application, crypto SDK, Jobs manager or database.

**Success Criteria**: Original 33-byte keys fail the required literal 32-byte
expectations. An available-backend `None` probe fails the new control because
the original setup skips. The exact import projection and constructor boundary
are explicit; no fake AES or installed modules are provided.

**Tests**: Fixed named trusted AST selection, real stdlib Base64, an inert error
logger, owned capability/probe carriers and a constructor sentinel. Fatal local
app/SDK/process/thread/event-loop/socket/FFI/signal/explicit-GC guards; private
pytest collection without package parents, conftest or plugin autoload.

**Status**: Complete

## Stage 2: Correct only the two fixture setups

**Goal**: Use deterministic Base64 of `A * 32` for acquisition/old rotation and
`B * 32` for replacement; skip only the actual module's false `_HAS_CRYPTO` flag.

**Success Criteria**: Preserve the original skip reason and all functional
success assertions/actions/inputs/budgets. A declared-unavailable backend makes
zero probe calls; available `None` asserts, exceptions propagate by identity,
and an opaque non-None result reaches only the first constructor sentinel.

**Tests**: Same-profile GREEN plus malformed/31/33-byte decoder refusal,
distinct rotation keys, scoped environment restoration and equal-key mutation.
The probe is an explicit guard seam, never an encryption implementation.

**Status**: Complete

## Stage 3: Preserve, check and freeze the candidate

**Goal**: Bind the four owned files and disclose the exact local proof limits.

**Success Criteria**: Whole-byte inverse of only the two changed function
setups; all original success assertions and all other function ASTs unchanged;
production crypto/manager bytes exact. Syntax, scoped baseline/current Ruff,
Black stdin, raw per-source Bandit and independent source review are recorded.
No suppressions or unrelated formatting changes.

**Tests**: Meaningful guard/key mutations and source/projection inverses, without
runtime collection of the original Jobs module. Frozen private manifest and
receipts; no Git/index/CI/network/evidence reads or shared tracking edits.

**Status**: Complete

## Stage 4: Independent review and hosted owner qualification

**Goal**: Execute the original real encryption tests and affected Jobs cohort
after reviewed publication under Root's ownership.

**Success Criteria**: Actual available-backend encryption assertions execute;
legitimate declared-import-unavailable behavior remains supported. Required
hosted portions of AC2/AC4 remain open until that evidence exists.

**Tests**: Independent ACTUAL/final-index review, normal configured checks and
hosted original/affected Jobs tests. Root completed that separate hosted
verification after normal reviewed publication; pure controls remain local.

**Status**: Complete

ADR required: **no**. This test-only repair retains the existing strict key,
Jobs ownership and persistence contracts. Governing context remains
[ADR-058](../ADR/058-jobs-completion-row-identity.md),
[ADR-082](../ADR/082-jobs-completion-persistence-boundary.md) and the official
tracking workflow [ADR-059](../ADR/059-backlog-py-task-editor-cutover.md).
Accepted ADR rationale and all production behavior remain unchanged.

Local evidence: the original source produced **8 FAIL / 12 PASS in 0.56s**;
three key expectations, invalid rotation distinction, two unwanted probes and
two available-None skips failed. After the minimal setup repair the same
profile produced **20 PASS in 0.15s**. Self-review then restricted each projected
import to only its declared binding. The final control against original source
again produced **8 FAIL / 12 PASS in 0.17s**, followed by final current-source
**20 PASS in 0.16s**. Every credited run used Python **3.12.13** and recorded zero
forbidden import/startup attempts. Current input hashes were recorded before
the final GREEN and remained exact afterward.

Meaningful private mutations: equal valid rotation keys cause **1 FAIL** at the
distinct-decoded-key assertion; replacing only the two new probe assertions
with the old skip causes **2 FAIL**; changing only the two imports to the wrong
binding causes **2 FAIL** with `NameError` before the constructor sentinel.
Malformed, 31-byte and 33-byte input controls exercise both real decoder bodies.
Unavailable capability, probe-call count, exception identity, opaque-positive
constructor boundary and scoped environment restoration are separately covered.

A preliminary import-negative preparation incorrectly assumed its import text
occurred only twice in the whole module. Its preparation assertion failed; the
subsequent unchanged-source **2 PASS** is not credited as a negative. The
corrected mutation selects only the two owned functions, with exact byte inverse.
No fixture/source rollback or application execution occurred.

The whole-byte approved-delta inverse restores original fixture SHA256
`df07f9227ab40dafbcdc025112229ba8fa7e7557e94b122034965fb01d63671b`.
All **176 original assertion ASTs**, all **53 other top-level function ASTs** and
both complete database/action suffixes remain exact. The only new fixture
assertions are its two explicit probe preconditions. Both exact app imports
are projected into owned carriers before execution; the first constructor
raises a sentinel before any DB work. Reinserted imports and omitted suffixes
reconstruct the original function AST. Private collection changes only the
control's fixed `ROOT` literal, with exact byte inverse.

The decoder projection selects the unchanged `_get_key_from_env_var`,
`_decode_key_b64` and their actual strict Base64 exception tuple. Real stdlib
Base64 and scoped environment values are used; only its error logger is inert.
No crypto encoder/AES implementation, module import, fake installed module or
real Jobs constructor is involved. These controls qualify fixture data and
setup behavior, not encryption, database acquisition, rotation or hosted skips.

Syntax compilation without imports and scoped Ruff are clean for baseline,
current fixture and new control. The new control passes Black via a single
stdin invocation. The complete fixture has inherited Black differences; no
unrelated formatting is applied. Baseline/current Black-rendered files have an
exact inverse outside the two owned functions. Scoped test-quality analysis
retains the same two inherited fixture flags (`stub_injection` and
`tautology_suspect`) and reports zero flags for the new control.

Raw per-source Bandit: fixture **176 LOW B101 + 1 LOW B105** becomes **178 LOW
B101 + 1 LOW B105**; the new control adds **24 LOW B101 + 1 MEDIUM B102**, with
zero HIGH or scan errors. No suppressions are added. The B105 is unchanged.
The B102 is the explicit fixed-source `exec` site: it receives only selected
checked-in assignments/functions, rejects decorated functions, removes only
the declared app import, uses postponed annotations and a restricted builtins
dictionary, and accepts no user/environment code. This intended trusted-test
operation is assessed as a non-vulnerability and remains visible for independent
security review; it is not an untrusted-code sandbox.

Production crypto SHA256 remains
`ec6754deea5f68c3e6cb8222f3a7ed70c13f26f2eadec17d44c016d07ba14869`;
Jobs manager remains
`f52927fc6c96374cb6da779c94ab5e6f6e1b5e9a4e9370545a2bdbf310d5422f`.
No original Jobs module/conftest, app/SDK, database, event loop, thread, socket,
process child, FFI, signal, model/cache or network activity is permitted inside
the pure controls. Static tools and official task CLI run separately in their
approved environments. No Git/index/CI/evidence operations occur. All local
commands terminate normally with no retained worker or reader. At the local source freeze, review and hosted Stage 4 were **Not Started**;
the task remained **In Progress** with original checkbox bytes preserved.
The separate hosted closeout below supersedes those pending labels.


## Hosted closeout verified by Root

At exact `d3b8caa731e015ed8177da2dd94d90bf52995e2e`, Jobs run `47510852730` completed successfully. The complete run/jobs binding is `bec4937c870fd2ac4f0efb38418f3d808e91ccdd38dd4f6d001403f374f1621f`. All admitted steps completed SUCCESS/SKIP. Both original real-encryption cases, `test_acquire_decrypts_payload` and `test_rotate_encryption_keys_respects_filters_sqlite`, passed in the SQLite report.

The two once-read reports reconcile: SQLite 2,579 passed / 2 skipped; PostgreSQL 1,577 passed / 3 skipped, zero failures/errors/duplicate nodes in each. The two repaired cases are subsets of the SQLite count. Cross-report uniqueness was not computed. Exact ZIP/XML hashes and artifact IDs are recorded in TASK-13938; all raw reports remain in the original RAM reader, with no retry or refetch.

All four acceptance criteria and six DoD items for TASK-13938 are complete. The five inherited CI/SSE and opt-in PostgreSQL outbox/stress skips remain unverified. This bounded closeout does not qualify the full Native matrix, Windows storage, cold workloads, unavailable provider replays or release acceptance. The original assertion/workload/budget and production crypto/manager preservation proofs remain as recorded above.
