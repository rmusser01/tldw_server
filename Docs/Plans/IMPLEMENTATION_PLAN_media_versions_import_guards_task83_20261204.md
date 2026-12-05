# Task83 Media Versions import-guard follow-up

Associated before edits with existing `TASK-13260.278.18.83.83`, reopened only for this bounded follow-up. Its prior implementation, local verification and review history remain historical. Root owns publication and hosted qualification.

The current endpoint is byte-exact to Task83 published `d696f54` and calls the public `media_db.api` module at all four getter sites. Two unchanged DB tests still assert the removed endpoint-level getter import. The public API implementation and separate media-package compatibility export remain intact. Only these two guard assertions may change; no compatibility alias or production repair is proposed.

Allowed files: `test_media_db_api_imports.py`, `test_media_db_legacy_document_version_imports.py`, this uniquely named plan, and the official Task83 record. Every other assertion, fixture, decorator, parameter and budget stays exact. Task79/111 and all other owned files remain frozen.

ADR assessment: **No new ADR required.** Existing canonical collaborator ownership under `TASK-13950.20` and `TASK-13950.113` is unchanged. No durable module rule, public API, persistence, authorization or runtime behavior changes.

## Stage 1: Prove the stale boundary
**Goal**: Retain source baselines and obtain actual-test-body RED before changing assertions.
**Success Criteria**: Both original guards raise the observed missing-attribute error against the exact current import shape; source proves all four canonical receivers and the existing API chain.
**Tests**: Fixed private import-node and test-body extraction, fatal app/SDK/model/process/thread/socket/loop/native-start refusal. No broad module collection or application imports.
**Status**: Complete

## Stage 2: Adapt only the two guard identities
**Goal**: Check the current canonical module owner without restoring the retired alias.
**Success Criteria**: Each old direct-getter assertion becomes `_api is media_db_api`; every other original assertion and fixture stays exact. Wrong owner, same-function lookalike and missing alias are rejected.
**Tests**: Same pure source-bound cohort; immediate actual `get_version` body with a closed getter spy and unchanged arguments, no event loop or application runtime.
**Status**: Complete

## Stage 3: Verify and freeze
**Goal**: Provide exact source, tracking and limitation evidence for independent review.
**Success Criteria**: Two-line inverse reproduces both baselines; production fingerprints unchanged; syntax/scoped Ruff/Black/raw Bandit comparisons and canonical task checks recorded; final four-file manifest frozen.
**Tests**: Pure boundary controls only. Full affected DB modules, global fixture lifecycle and fresh hosted/native qualification remain open. No original budget or admission gate changes.
**Status**: Complete for the bounded local candidate; independent review and hosted qualification remain open

## Verification record

The original two actual test bodies failed before assertion edits: **2 FAIL, 1 warning, 0.01s, natural exit1**. Both failures were the observed missing endpoint-level `get_document_version` attribute. After the two identity replacements, the complete private cohort returned **13 PASS, 1 warning, 0.02s, natural exit0**, with no skips or deselections. The13 are the two actual guards, six wrong-owner/lookalike/missing-alias controls, four actual source-receiver cases and one actual consumer-body case. They are not a whole DB-module or hosted result. Both runs retained a private-harness `PytestAssertRewriteWarning` because `pytest_timeout` was pre-imported to restrict thread startup to its exact original300/thread watchdog; no warning was suppressed.

The fixed extractor executes only the three actual relevant import declarations against inert closed module objects. Both test bodies are AST-exact copies of the selected original/current functions; the broad test modules are never imported. Wrong-owner modules and same-getter lookalikes fail module identity, and omission of `_api` fails closed. A separate actual `get_version` body retains its exact body AST and reaches a closed getter spy with `db`, `media_id=42`, `version_number=2`, `include_content=True` unchanged. The owned coroutine is advanced once and closed without an event loop; the spy exits before database, response-model or later error handling. All four real source functions use `_api.get_document_version`. This is lookup/import-boundary evidence, not full route, DB or API-chain runtime validation.

The private process refuses application/SDK/model/DB/asyncio imports, subprocess/socket/native operations and all thread starts except the source-owned pytest300-second watchdog. No application module, SDK, service, resolver, database, socket, worker or event loop starts. Exact scripts, outputs and receipts are retained under `/private/tmp/task83-media-import-guards.8wqtjqw7`; private AST `exec` is not committed. No real dependency module is replaced in the repository or an application process.

Whole-byte inverses replacing only the two new assertion expressions reproduce both baselines exactly. Assertion counts remain338: **336 unchanged, two adapted identities**. Every other source byte, fixture, decorator, data item and budget in the two test files is exact. Connected production fingerprints remain unchanged: endpoint `c4e3a98fb02ec8a8f338d013c59ee1b4b4f139aa700c4a63dc3e416e3c479028`; public API `a4356e9acb433e29c5bc184fdddcf7fbdc075b30e93559f859930d4ded196a33`; legacy wrappers `64f77b55b2c29ed20436d2399b56e1351067649d07cc3d0e3b21148a6c03eb6d`; media package `f13dfb2046e9156b47c8cbe117d4922673c91b6fc050c06b790c3f5e688cf827`.

Python3.12 baseline/current compilation without execution passes. Configured Ruff retains the exact three inherited diagnostics in `test_media_db_api_imports.py` (two I001 and one F841, natural exit1); the legacy import module remains clean (exit0). Whole-file Black reports the same inherited two nonconforming files before/after (exit1 each); the two changed assertion lines are Black120-clean, and formatting both snapshots still yields exact two-line inverses. Raw Bandit remains **338 LOW B101 + 2 MEDIUM B108**, natural exit1 on each snapshot, with exact issue fingerprints, zero HIGH, scan errors or skipped tests. No new finding or suppression exists. No broad formatter or whole-quality pass is claimed.

Full affected DB-module collection, global fixture lifecycle and fresh native-hosted qualification remain open. The recorded prior Task83 application/ratchet results remain historical and are not added to these13 controls. Task79's four manifest files remain exact. Task111 production/test/plan remain exact to its frozen successor; root separately authorized a NativeFinal deadline-diagnostic append to its task metadata, which this unit neither edited nor rolled back. No aggregate Task111 metadata equality is claimed. Earlier source-only triage used authorized read-only local Git objects for immutable5ed, publishedTask83d696 and currentHEAD; no fetch or mutation occurred. No further Git command ran after implementation approval. Root owns independent actual/index review and publication; no Git/index/ref mutation, network, evidence-fetch, install or CI action occurred.
