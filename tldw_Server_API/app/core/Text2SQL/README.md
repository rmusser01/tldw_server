# Text2SQL

Text2SQL runs guarded, read-only SQL against registered data sources. The package centralizes connector lookup, canonical source registration, SQL policy checks, execution budgeting, and service-level orchestration used by the Text2SQL API and RAG database retrieval paths.

The mounted `POST /api/v1/text2sql/query` endpoint accepts one explicit SQL statement
beginning with `SELECT` or `WITH` for the authorized `media_db` target. Natural-language
questions return HTTP 422 with code `sql_input_required`. SQL rejected by the policy
guard has the separate code `sql_policy_violation`.

The default RAG SQL retriever uses the same explicit SQL generator and skips
non-SQL input. Natural-language generation requires both an injected service
with a capable generator and `allow_nl_generation=True`. The flag alone does
not configure a provider.

## Start Here

- `explicit_sql.py` defines the default input contract.
- `service.py` contains the core Text2SQL service orchestration.
- `sql_guard.py` enforces read-only SQL policy and query normalization.
  The executor supplies the SQL dialect for both parsing and output. SQLite
  queries can use bracketed identifiers and native functions such as
  `strftime`. Executors without a declared dialect retain SQLGlot's generic mode.
- `executor.py` defines the executor protocol and SQLite read-only executor.
- `source_registry.py` normalizes canonical source identifiers.
- Related API surface: `app/api/v1/endpoints/text2sql.py`.
- Related tests: `tests/Text2SQL/`.

## Responsibilities

- Register and resolve Text2SQL sources through a connector registry.
- Generate or accept SQL, then guard it as a single read-only statement before execution.
- Apply result-size and query-budget constraints to returned rows.
- Normalize source identifiers so endpoint, RAG, and ACL logic agree on source names.
- Execute SQLite queries through a read-only executor boundary.
- Surface policy violations as explicit service errors instead of silently mutating SQL.

## Module Map

- `service.py` - high-level Text2SQL orchestration.
- `sql_guard.py` - read-only statement validation, normalization, and policy violations.
- `executor.py` - executor protocol and SQLite implementation.
- `connectors.py` - connector registry and source connector types.
- `source_registry.py` - canonical source registration and normalization helpers.

## How It Connects

- `app/api/v1/endpoints/text2sql.py` exposes query and source APIs.
- `app/api/v1/schemas/text2sql_schemas.py` defines request and response contracts.
- `app/core/RAG/rag_service/database_retrievers.py` and the unified RAG pipeline use Text2SQL source registry behavior for database retrieval.
- Security tests cover RBAC and source ACL behavior around the endpoint surface.

## Architecture Notes

### Core Flow

- The endpoint resolves an internal target id through ACL-aware source logic,
  creates a read-only SQLite executor for the target path, and passes request
  SQL through `Text2SQLCoreService`.
- `Text2SQLCoreService` asks a SQL generator for a statement, guards it with
  `SqlGuard`, executes it through the `SqlExecutor` protocol, and applies row
  and cell budgeting before returning shaped results and guardrail metadata.
- RAG database retrieval uses the same canonical source registry so endpoint,
  retrieval-plan, and ACL behavior do not drift.

### Reading query results

REST rows and RAG SQL documents use the selected column labels as JSON keys.
The first occurrence keeps its label. Repeated labels receive the first available
suffix starting at `_2`, skipping names already present anywhere in the query.
For example, selecting `id, id, id_2` yields `id, id_3, id_2` in that order.

`row_count` counts returned rows. The default response limit is 100 rows with
a maximum of 500. A RAG document limit or a narrower configured operator cap
can reduce it. The executed SQL may allow one additional row to determine
whether more results existed. An explicit SQL limit still defines the extent
of the query, including its offset.

`guardrail.result_budget` reports the applied row and text-cell limits.
`rows_truncated` means at least one matching row was omitted. `cells_truncated`
counts returned text cells shortened to `max_cell_chars`. Either condition
sets the top-level `truncated` flag.

### Security And Operations

- `SqlGuard` must remain fail-closed: it rejects empty SQL, parse failures,
  multiple statements, and non-`SELECT`/`WITH` statements before execution.
- `SqliteReadOnlyExecutor` is the execution boundary for SQLite paths. Do not
  add write-capable executors to endpoint or RAG flows without a separate
  design and tests.
- Result budgeting protects downstream prompt/context and API response size;
  changes to row or cell truncation must update API metadata tests.

### Extension Checklist

- New source: update `connectors.py`, `source_registry.py`, endpoint ACL
  handling, and RAG retrieval-plan tests together.
- New SQL policy rule: update `sql_guard.py` and add positive/negative cases in
  `tests/Text2SQL/test_sql_guard.py`.
- New execution backend: implement the `SqlExecutor` protocol, keep it
  read-only by construction, and add endpoint/RAG integration tests.

## Extension Points

- For a new data source, add connector behavior in `connectors.py`, register a canonical source in `source_registry.py`, and add source-registry tests.
- For SQL policy changes, update `sql_guard.py` and `tests/Text2SQL/test_sql_guard.py`.
- For execution changes, update `executor.py` and result budgeting tests.
- For endpoint contract changes, update `text2sql_schemas.py`, `text2sql.py`, and security/ACL tests together.

## Testing

- `tests/Text2SQL/test_connectors.py`
- `tests/Text2SQL/test_source_registry.py`
- `tests/Text2SQL/test_sql_guard.py`
- `tests/Text2SQL/test_sql_executor_read_only.py`
- `tests/Text2SQL/test_result_budgeting.py`
- `tests/Text2SQL/test_service.py`
- `tests/Text2SQL/test_imports.py`
- `tests/Security/test_text2sql_rbac_and_acl.py`

## Gotchas

- SQL guarding must fail closed. Do not bypass `sql_guard.py` for endpoint or RAG execution.
- Source names must remain canonical across endpoint, RAG, and ACL layers.
- Result budgeting is part of the resource-control boundary and should be tested when query execution changes.
