# Embeddings A/B PostgreSQL JSON adaptation — Task15721.1374

Existing task: TASK-15721.1374. Parent qualification: TASK-13260.278.18.83, Native PR4264. Official backlog-py association completed before these edits; historical summaries, acceptance criteria and DoD remain intact.

The once-consumed old-fcab Ubuntu3.13 job145413560349 (run47438334852, attempt1) fails before deletion, while creating an A/B record. The closed exception projection is `sqlalchemy.exc.ProgrammingError` wrapping `psycopg.errors.DatatypeMismatch`: public column `config_json` expects `jsonb`, but its expression has type `character varying`. Log SHA256 `52f6d3e2bcca292111fb2f5705c828c2df296e9ad3230376533340fe74f56d28`; no refetch, raw SQL, values or parameters are required. Source stack: test receipt:198 → Evaluations_DB:1293 → repository:526 → flush:197. This does not establish later delete/replay behavior or native qualification.

## Bounded design and compatibility

Keep all existing TEXT schema declarations and existing JSON-string writers. Apply one repository-local PostgreSQL-only type variant to the exact13 structured fields already declared JSONB by the native Evaluations bootstrap. Its bind expression casts serialized text to JSONB; its outer result projection casts the column to TEXT. SQLite receives the original TEXT type with no casts or serialization changes. This avoids double encoding, preserves SQL NULL separately from the JSON document `null`, and retains quoted scalar strings.

The result projection handles both existing native JSONB and older standalone repository-first TEXT tables. PostgreSQL permits assignment coercion from JSONB to a string-category target; this is verified against the actual PG18 primary parser source, rather than inferred from SQLAlchemy compilation. Existing TEXT reads retain their text; new PostgreSQL writes pass through JSONB and can use PostgreSQL canonical formatting. JSON semantic values, not previous PostgreSQL whitespace/key ordering, are preserved. No migration, data rewrite, table introspection, global serializer, fallback or provider switch is introduced. Actual PG18 execution of both schema histories remains a hosted qualification requirement.

Primary references: [SQLAlchemy SQL-level bind/result processing](https://docs.sqlalchemy.org/en/20/core/custom_types.html#applying-sql-level-bind-result-processing), [PostgreSQL18 assignment coercion implementation](https://github.com/postgres/postgres/blob/REL_18_0/src/backend/parser/parse_coerce.c), and [PostgreSQL CREATE CAST notes](https://www.postgresql.org/docs/18/sql-createcast.html#SQL-CREATECAST-NOTES). SQLAlchemy applies column projection to outgoing outer SELECT columns; connected repository operations must be checked for structured-field comparisons before relying on that boundary.

ADR required: no. [ADR120](../ADR/120-backend-aware-evaluations-persistence.md) and [ADR020](../ADR/020-db-management-per-user-paths-and-content-backend.md) govern existing representations and backend ownership. This corrects an adapter to the existing contract; it does not alter accepted rationale or introduce a durable storage rule.

Owned paths: `app/core/Evaluations/embeddings_abtest_repository.py`, new `tests/Evaluations/unit/test_embeddings_abtest_json_types.py`, this plan, and the official existing task. Application paths are relative to `tldw_Server_API/`. All endpoint, native DDL, receipt, identity, cleanup, timeout, workflow and existing test bodies remain unchanged.

## Stage 1: Prove actual dialect mismatch and safe scope
**Goal**: establish genuine missing-cast RED and the compatibility boundary before production changes.
**Success Criteria**: actual SQLAlchemy bind/projection controls fail for PostgreSQL and retain existing SQLite behavior; independently derived native JSONB inventory is exactly13; actual PG18 coercion source and connected comparisons are assessed.
**Tests**: fixed trusted repository projection, real installed SQLAlchemy dialects, closed JSON values, and existing official `_make_repo` SQLite factory only. No local PG, SDK, app, server, model, real loop/thread/socket, operator SQL or bespoke database fixture.
**Status**: Complete

The direct repository import follows `db_path_utils` into application configuration. Local controls therefore execute the fixed actual repository definitions/imports while omitting only that unrelated import. They do not create fake installed modules, invoke its path helper, or claim to sandbox trusted code. A private pre-import BaseException guard blocks application/SDK/model imports and forbidden starts; pytest conftest/autoload remain disabled for local qualification. Full hosted import and native owners remain separate.

Actual PG18 `REL_18_0` parser source confirms assignment-to-string I/O coercion at lines3102–3109. Connected repository predicates/orderings use IDs, status, collection hash, timestamps and arm index, with no structured-field comparison/operator dependency. Initial original-source controls produced40 missing-cast assertion failures with0errors; the expanded final10-method controls against the saved byte-exact original produced80 assertion failures,0errors/0skips in0.064s, natural exit1. The additional PostgreSQL driver coverage is actual SQLAlchemy psycopg3 dialect compilation, without loading a DBAPI or opening a connection.

One early private guard calibration stopped before tests because it mistook a relative SQLAlchemy `psycopg2` shim import for the absolute DBAPI. Resolving relative imports to their actual package fixed that calibration; the strict absolute DBAPI/application/SDK denial remains. This setup refusal is not counted as product RED or application execution.

## Stage 2: Apply only the13-field adaptation
**Goal**: make the actual dialect contracts pass without changing writers, schema or callers.
**Success Criteria**: PostgreSQL bind and outgoing projection casts are present for every structured field; SQLite casts are absent; serialized strings, object/array/Unicode/scalar/null semantics and SQL NULL are preserved; existing official memory-factory SQLite positives pass.
**Tests**: actual SQLAlchemy compilation and bind/result processing, exact native mapping inventory, dialect isolation, preservation checks and meaningful one-change negative controls.
**Status**: Complete

Final actual candidate controls:10 methods PASS,0errors/0skips,0.064s, natural exit0 on Python3.12.13/SQLAlchemy2.1.6. A final strengthened profile additionally denies event-loop construction before initialization and repeats the same candidate10methods PASS/0errors/0skips in0.061s, natural exit0. These include the two original official SQLite bodies and their unchanged `_make_repo` memory factory; they are not12 distinct cases. Exactly2 approved in-memory SQLite connections were observed and both engines disposed by the test-owned wrapper. No application/SDK/model/PostgreSQL-DBAPI module was imported and no forbidden product socket, thread, child process or event loop was started; the approved SQLite DBAPI is used. No watchdog thread was used. Six private one-change mutants were rejected with assertion failures and0errors: missing bind26, missing projection26, omitted field2, SQLite dialect leak13, double encoding338 and SQL NULL collapse26. Those are oracle sensitivity counts, not additional product cases or PostgreSQL execution.

The complete source byte/module-AST inverse is exact after removing only the adapter/imports and reverting13 type references. All45 original definitions, all existing writer/serializer bodies and all original assertions remain unchanged. Native DDL, official tests and receipt/owner/cleanup/workflow/budget code were not edited.

## Stage 3: Freeze and obtain independent/hosted review
**Goal**: deliver a bounded reviewable candidate with honest evidence and open native limits.
**Success Criteria**: scoped baseline/current syntax, Ruff/Black/Bandit, original-body inverse, canonical task/quality checks and frozen manifest; independent actual/index review by Root before normal publication.
**Tests**: allowed local pure/official-memory scope only. The unchanged official PostgreSQL receipt owner and standalone/native schema compatibility must run hosted; no local pass substitutes for them or for full Native CI.
**Status**: In Progress

Source SHA256 `3348a74e6183aab03e061d1e1e28d5abbf4632c9dfe91367f73efe6b553ee85d`; control SHA256 `363cec42a81261f1dd53f230971fa20bf10e380b042daef567041f7ee0c5500e`. Python3.12 syntax passes. Same-filename Ruff baseline=current: one inherited F401 (`pathlib.Path`), no new finding; new control Ruff0/BlackPASS. Whole source Black reports the same six inherited formatting changes, with no new changed-block formatting issue. The scoped Evaluations/unit quality ratchet scanned34files and passed with0new offenses; baseline/detector remain untouched. Canonical task check passed before final append and is repeated at freeze.

Raw project-venv Bandit1.9.3 baseline production0findings/errors0; current production0 plus one new unsuppressed MEDIUM B102 at control:99/errors0/nosec0. That site compiles only the fixed named checked-in repository and official SQLite factory/test definitions, with reviewed import allowlist and an owned namespace. Full builtins mean trusted execution, not an untrusted sandbox. Independent security disposition is requested from Root before publication; no suppression or baseline increase is proposed. Private evidence directory: `task15721-1374-jsonb-free5ylx`.

Independent actual/index review, normal publication and actual new-head PostgreSQL/native qualification remain OPEN. In particular, source/document-supported compatibility with historical PostgreSQL TEXT tables is not a hosted execution claim. All original acceptance criteria, DoD and historical final summary in the official task are retained.
