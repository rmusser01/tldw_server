# Phase1 document projection fixtures — Task3499

Task: TASK-15721.3499; parent TASK-13260.278.18.83; Native PR4264. Official backlog-py follow-up association precedes edits. Keep prior PR4156 evidence, acceptance criteria, DoD, notes and historical summary intact.

Root-bound old-fcab Ubuntu3.13 job145413569946/run47438334852 reports2FAIL4692PASS43SKIP; the same two assertion nodes occur on Windows145413560979. The once-consumed1081331B log SHA is `a158d99d87eb202f73e3e60ee40c95d1b0b63c6e38394cc701863bba862a70af`; no evidence GET is needed. Both affected `TestDocumentGenerationIntegration` methods patch legacy DB retrieval, while the actual consumer reads `message_store.get_recent_conversation_text(id,limit)`. An empty real store returns the no-messages result before the existing LLM mock.

## Minimal design

Only these two methods replace both obsolete retrieval mocks with the canonical projected-store seam. Supply newest-first copies of the original or processed messages, keeping every original content/timestamp and adding `has_image=False`. Preserve original dictionary creation/add/process actions, all document calls/responses and every original assertion. Add nonvacuous inspection of the actual `user_prompt` keyword argument to require chronological timestamps and corresponding input text. Do not mock `get_conversation_context`, restore aliases, alter production or accept a no-messages result as success.

Local proof executes the actual two test bodies and actual production context, formatting and generation bodies through fixed checked-in source projections. Initialization/cache/persistence/provider boundaries remain owned and inert. An explicit dictionary-producer Mock supplies distinct fixed processed input rows and records the unchanged producer actions; this is solely a handoff seam, not a dictionary algorithm, DB or provider qualification. No processing algorithm is recreated. Original sample data and other test methods remain unchanged.

ADR required:no. [ADR080](../ADR/080-chacha-postgres-checkouts-owned-by-entry-points.md) and the existing document text projection remain unchanged. No database ownership or durable storage/provider decision changes. Four owned paths: `tests/integration/test_phase1_integration.py`, new `tests/CI/test_phase1_document_projection_fixtures.py`, this plan and the official task (application paths relative to `tldw_Server_API/`).

## Stage 1: Establish original source/body RED
**Goal**: prove old mock scopes leave the current consumer without messages.
**Success Criteria**: actual old bodies fail their existing assertions before `_call_llm`; no setup error or application/SDK/DB start substitutes for RED.
**Tests**: strict before-import/start BaseException guard; fixed source projections with empty canonical store and inert constructor/config/persistence/provider boundaries. The dictionary input seam is explicitly outside algorithm qualification.
**Status**: Complete

Final exact original-body controls:2methods,2original assertion failures,0errors/0skips,0.162s/natural exit1. The actual current consumer sees the empty unpatched canonical store and returns the no-messages result, before the existing provider mock. No setup/SDK/DB error is counted as RED.

## Stage 2: Correct only the two fixture boundaries
**Goal**: hand chronological timestamped original/processed content through the real consumer.
**Success Criteria**: original actions/verdicts remain; canonical newest-first rows restore provider invocation; wrong order, stale processed input or lost timestamps fail strengthened assertions.
**Tests**: actual method/body RED→GREEN and bounded one-change negatives, with no local app, SDK, provider, DB, server, PG, browser, native, loop/thread/socket start, install, homemade DB or operator SQL.
**Status**: Complete

The same2actual method bodies pass with the corrected fixture in0.164s,0errors/0skips/natural exit0. Real production `get_conversation_context`, `format_context_for_llm`, `generate_document`, normalization and cached-default prompt selection execute. Production construction, DB persistence and provider calls remain inert boundaries; annotations are deferred only in the trusted projection to avoid loading unrelated application type dependencies. Actual exception types and text extraction are selected from their checked-in source. The dictionary producer Mock supplies fixed distinct processed rows solely to prove the handoff; no dictionary algorithm, database or provider pass is claimed.

Three one-change private negatives each fail one actual assertion with0errors: wrong newest-first order, dropped timestamps and stale original rows in the processed fixture. All31original module assertions remain in order;8new LOW assertion sites require nonvacuous provider calls and chronological timestamp/content kwargs. Every original generation/create-dictionary/add-entry/process-text action is exact. A reversible two-scope/row-handoff/assertion/dedent inverse recovers the complete original file byte-for-byte and as a module AST. Original sample content/timestamps and all other methods remain unchanged.

## Stage 3: Freeze and obtain independent/hosted review
**Goal**: deliver a minimal independently reviewable candidate and honest evidence bounds.
**Success Criteria**: original assertions/actions/other-body inverse, syntax, scoped baseline/current Ruff/Black/Bandit, quality/canonical guards and frozen manifest; Root actual/security/index review before normal publication.
**Tests**: controlled fixture-consumer qualification only locally. Unchanged complete new-head hosted owners, real dictionary/DB/provider paths and full Native qualification remain OPEN.
**Status**: In Progress

Source SHA256 `0dc3fbdad80483166b38794fab7a78797108acc4d90adfe0fde6d039a8a10cd5`; control SHA256 `4c0457b529e23a86c11f777ac95a2e68f6fdff12150f764484ff443cce7d5d1f`. Python3.12 syntax passes. Ruff baseline/current11inherited fingerprints (code/message/original source line) are exact after line shifts; new control Ruff0/BlackPASS. The whole original module retains its inherited Black formatting failure; new additions use project120formatting. Scoped quality ratchets for CI54files and integration20files pass with0new offenses; detector/baseline unchanged.

Project-venv Bandit1.9.3 baseline31LOW B101 → current39LOW B101 plus one new unsuppressed MEDIUM B102 at control:96/errors0/nosec0. The8LOW additions are the strengthened context assertions. The exec site selects only fixed checked-in named source, with full builtins rather than a sandbox; Root independent security disposition is required before publication, without suppression/baseline growth. Canonical task check and frozen manifest follow. Private evidence directory: `task3499-docgen-fixtures-hoapk19y`.

No application/SDK/SQLAlchemy/PostgreSQL DBAPI/model/provider module or actual DB connection/server/native/browser/socket/thread/child process/event loop is started. All assertions above describe the controlled fixture-consumer profile. The complete unchanged hosted owners, actual dictionary/DB/provider paths, full Native qualification and independent review/publication remain OPEN. Existing JSON and Task63 candidates remain frozen.
