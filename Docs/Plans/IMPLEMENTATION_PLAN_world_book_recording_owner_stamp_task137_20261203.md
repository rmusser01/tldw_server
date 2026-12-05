# World Book recording owner-stamp contract

Task: `TASK-13260.278.18.83.137`.

Goal: make the recording test require the existing owner-bound parent version
update followed by the unchanged entry INSERT RETURNING, without changing
production behavior, ownership checks or transaction semantics.

Owned files are this plan, the canonical Task137 record and
`tldw_Server_API/tests/Character_Chat_NEW/unit/test_postgres_backends.py`.
The application source remains unchanged. Root owns Git, publication and native
qualification. No local services, listeners, models, installs or native replay.

ADR required: no. This fixture-only correction changes no durable rule. Existing
World Book owner/cache contracts and ADR-080 transaction ownership remain intact;
ADR-059 and ADR-084 govern canonical task editing and identity.

## Stage 1: Reproduce the unchanged expectation
**Goal**: bind the current file to the diagnosed immutable source and reproduce
the original target failure before changing the test.
**Success Criteria**: original entry tuple and owner-read assertions retained;
target RED shows the legitimate `(world_book_id, client_id)` stamp parameters
precede the original entry tuple. Capture source fingerprints and static baseline.
**Tests**: unchanged `test_world_book_entry_insert_uses_returning_clause` under
APPENV3.12, the approved FastAPI overlay and normal offline/private fixtures.
**Status**: Complete

## Stage 2: Require the exact transaction protocol
**Goal**: repair only the stale assertion and add meaningful mutation controls.
**Success Criteria**: require exactly the owner-bound stamp UPDATE and the entry
INSERT RETURNING in order, with both complete parameter tuples. Preserve every
original test and assertion except extending the one stale parameter sequence.
**Tests**: the same real test contract accepts the untouched service and rejects
wrong/missing stamp owner, changed entry argument, omitted stamp and extra query.
No slicing or filtering of recorded statements or parameters.
**Status**: Complete

## Stage 3: Verify connected ownership, rollback and cache behavior
**Goal**: prove the bounded fixture correction leaves the existing service guards
and connected real SQLite behavior intact.
**Success Criteria**: complete recording, owner-isolation, lifecycle and cache
reuse modules finish naturally with original watchdogs. Official PostgreSQL
unavailability is an explicit unqualified skip, never a PostgreSQL pass. Baseline
and current syntax/Ruff/Black/Bandit evidence disclose inherited findings.
**Tests**: complete `Character_Chat_NEW/unit/test_postgres_backends.py`,
`DB_Management/test_world_book_owner_isolation.py`,
`DB_Management/test_world_book_lifecycle_backends.py` and
`Character_Chat/test_world_book_service_reuse.py`; test-only mutation controls;
APPENV syntax and static-primary Ruff/Black/Bandit, without suppression changes.
**Status**: Complete

## Stage 4: Independent review and normal publication
**Goal**: hand the exact source/record/plan hashes to root for actual review and
normal same-PR publication.
**Success Criteria**: independent review and actual publication are recorded.
Native Windows, real PostgreSQL and whole-CI acceptance remain separately open
until observed; do not infer them from local tests or a source review.
**Tests**: root-owned exact-source review and normal publication checks.
**Status**: In Progress

## Local evidence and handoff

The unchanged target reproduced the hosted assertion: 1 failed/6 warnings in
3.65 seconds, natural exit 1. The new six protocol controls on the old assertion
then gave 2 failed/4 passed in 3.01 seconds, natural exit 1: the valid transaction
was rejected, and the omitted-stamp mutation was incorrectly accepted. After the
bounded expectation correction, the complete recording module passed 17 cases
in 4.04 seconds, natural exit 0.

The final four complete modules collected 97 distinct cases: 61 passed,
36 official PostgreSQL-unavailable skips, 6 warnings, 103.25 seconds, natural
exit 0. Recording:17 passed; owner isolation:29 passed/30 skipped;
lifecycle:6 passed/6 skipped; cache reuse:9 passed. The prior 17-pass run is a
repeat/subset, not added to these totals. Real PostgreSQL remains unqualified;
the PostgreSQL recording stub is not an actual backend.

Every original entry value and owner-read expectation is retained. The exact
two complete parameter tuples and two SQL statements are required in order,
without discarding any record. The protocol controls reject wrong or missing
stamp owner, changed entry content, omitted stamp and an additional query; the
valid control executes the same original test. The entire original module AST
restores after inverting only the one changed parameter assertion and removing
the two new assertions plus the new mutation function. Original assertion
count39 becomes41. The production manager and all three connected modules are
byte-exact to the pinned Native3331/frozen5ed sources.

APPENV3.12.13/pytest9.0.3 used the existing approved FastAPI dependency overlay,
named asyncio/timeout/mock plugins, original300/thread watchdog and normal
offline/private fixtures. Each process used its own TMPDIR, pytest base, model
cache variables and Jobs path, with noDocker and model downloads disabled.
No service, listener, browser, model, install, Git or network/API/log fetch was
started by this unit. The official PostgreSQL fixture's unavailable skips are
retained; no replacement database setup was introduced.

Static-primary3.11 baseline/current Ruff0/0 and Black0/0. Bandit39→41 LOW B101
test assertions only, no MEDIUM/HIGH/non-assertion findings/errors/nosec,
actual exit1 both; no suppression or baseline change. Raw JSON SHA256 baseline
309480ee094533e94d65fd3e0ed8b21fff3b5e46aab2e17e2dadfdb3ae330973,
current73dd7ae00b7523b9c542aa83e1050e2f6ba5a701cc839cfe82b05bf76f3f50e3.
APPENV3.12 syntax passed.

Final test source12927B/SHA256
c6df1f1a1fff2a73a53338157648a2f6c7c473f3f6da443d41e7eb8db8e51da9.
Final complete tool-returned output11302B/SHA256
4acef56620962601bcb04d9ea37764fcc7dd292f50187e90f9127bf30a24bdbf;
private local JUnit29503B/SHA256
aedc4afaee1f4444d682c1bd24745ee9b5731bd1964203bc1c8eae0025173330.
Full tool results and natural exits are retained. Independent root actual review
is CLEAR at the frozen source hash: complete actual delta and real owner-stamp,
INSERT and caller-transaction paths inspected; whole-module AST inverse and the
original entry tuple independently confirmed exact. Normal same-PR publication
is pending; no Windows/native/real-PostgreSQL/full-CI acceptance is inferred.
Stage4 and canonical AC3/DoD1 remain open for actual publication.
