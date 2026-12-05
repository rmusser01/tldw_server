# Prompt scope fixture request-connection cleanup — Task63

Task: TASK-13260.278.18.63; parent TASK-13260.278.18.83; Native PR4264. Official backlog-py follow-up association precedes source/test/plan edits. Preserve prior24-error evidence, old47-case local verification, criteria, DoD and historical final summary.

The new old-fcab Windows3.12 product-prompt-studio job145413557395, run47438334852/attempt1, reports4teardown errors,1216passed106skipped. Root-bound closed traceback/summary facts identify WinError32 at `conftest.py:116` unlink, after outer DB close, for `test_prompt_expected_user.py::test_matching_and_absent_scope_headers_keep_existing_reads`. The once-consumed319465B/3315line log SHA is `d33e9c2f7be22010ba54115c988c0891135d89ffec86fa48365165e930c08f15`; do not refetch it. A current-head Windows owner run remains required.

## Design and scope

Replace only `scoped_routes`' plain DB-returning lambda with the same async try/yield/finally override already present in Task63's `route_client` sibling. Call the public `isolated_db.close_connection()` in that finalizer. The affected studio reads are async endpoints; the SQLite facade delegates to `PromptsDatabase.close_connection()`, which closes only the current thread-local connection. Do not close other threads, force global database shutdown, mask conftest unlink errors, alter library cleanup or modify production.

All route/auth/tenant setup, parameters, requests, assertions, resource identities and budgets remain exact. Four owned paths: the sibling test module, new CI lifetime controls, this unique plan and the existing official task. ADR required:no; [ADR055](../ADR/055-prompt-studio-db-single-implementation.md) is unchanged. This is test-owned request lifetime cleanup using an established sibling pattern, not a durable DB architecture change.

## Stage 1: Bind the source and establish a causal lifetime RED
**Goal**: reproduce the absent request finalizer using actual fixture bodies without starting the application.
**Success Criteria**: saved original fixture leaves the independent request-handle oracle open; no real DB, app, SDK, server, thread, loop, socket or filesystem fixture is created.
**Tests**: fixed checked-in fixture AST and actual inherited `PromptsDatabase.close_connection` method, owned inert client/library objects and a ContextVar logical-local boundary. Real stdlib asynccontextmanager is advanced without an event loop. Logical ownership does not qualify actual Windows/thread retirement.
**Status**: Complete

Final exact controls against the saved old fixture:6methods,6assertion failures,0errors/0skips,0.099s, natural exit1. Failures are missing close calls/open request markers and an unexpected close fault not being raised. No setup error, fabricated WinError32 or actual DB/file/thread lifetime is used as the RED oracle.

## Stage 2: Apply the minimal sibling finalizer
**Goal**: close the request-owned connection after normal completion or failure.
**Success Criteria**: success, request error, cancellation, close error and interleaved logical owners preserve the correct resource/exception behavior; no premature close or cross-owner cleanup; complete original source inverse remains exact.
**Tests**: actual fixture dependency registration and actual close method, external handle/identity/lifetime oracles and bounded one-change negatives. Original route/auth/verdict bodies are preserved rather than simulated as passing HTTP tests.
**Status**: Complete

The same6methods pass on the corrected fixture in0.100s,0errors/0skips, natural exit0. One method covers both original request RuntimeError and CancelledError identity. Actual inherited close code selects only the current logical-local slot; the main fixture handle and other request remain untouched. Unexpected RuntimeError close faults escape without masking. Existing client-before-library teardown and principal/user3/project identifiers remain unchanged. Three private one-change mutants are rejected with assertion failures/0errors: premature close1, wrong-object cleanup1 and missing-finalizer request error/cancellation2. These are oracle-sensitivity counts, not additional HTTP or native cases.

Strict pre-import BaseException guards deny application/SDK/SQLAlchemy/PostgreSQL DBAPI imports and DB/socket/thread/child-process/event-loop creation. Controls load only the stdlib SQLite exception class/module and run no connection. No installed module is fabricated and no watchdog thread is used. The actual fixture and close method are selected by fixed checked-in paths/names and executed in an owned namespace with full builtins; this is trusted execution, not a sandbox.

## Stage 3: Freeze and obtain independent/hosted verification
**Goal**: deliver a bounded reviewed candidate while retaining native qualification limits.
**Success Criteria**: syntax, baseline/current Ruff/Black/Bandit, scoped quality/canonical checks, original-body inverse and frozen manifest; Root independent actual/security/index review before normal publication.
**Tests**: allowed pure controls only locally. Unchanged new-head Windows product-prompt-studio owner remains OPEN, alongside full Native qualification. No SDK/model/provider/app/native run, install, homemade DB, operator SQL, evidence GET or Git/index mutation.
**Status**: In Progress

Source SHA256 `cd31b1f3600cfcf1dce36ea15fb5bf4e0cf84c018bc7aa415cd72c208dfc6daf`; control SHA256 `0d3cfa7bd785b74df9ae12efeb9c18cfa7dc5d070c9c8d97331af150e915df27`. Complete source byte/module-AST inverse is exact after removing only the new nested override and restoring its original lambda registration. Both original test bodies/decorators and all10assertions/10existing nosec comments remain exact; no new suppression is added. Python3.12 syntax passes. Ruff baseline/current/new-control0; new-control BlackPASS, whole source has the same5 inherited Black changes. Scoped CI quality ratchet scans53files and passes with0new offenses; detector/baseline unchanged.

Project-venv Bandit1.9.3 baseline/current source0findings/errors0; new control has one unsuppressed MEDIUM B102 at line42/errors0. Identical inherited nosec-comment parser warnings occur on source baseline/current. The exec site compiles only the actual named fixture and inherited close function; independent Root security disposition is required before publication, without suppression/baseline growth. Private evidence directory: `task63-prompt-scope-ucb15flw`.

Normal publication, independent actual/security/index review, actual unchanged new-head Windows owner and whole Native qualification remain OPEN. No repository production, conftest, global DB teardown, route/auth/tenant/verdict/budget or existing sibling repair was changed. Historical task criteria, DoD, notes and summary remain intact.
