# Document access audit for standard RAG search

A standard search with security filtering enabled applies its request-local access policy and optional redaction before recording views. SQLite receives one view for each visible document, including its user and resource ID. Each result page commits in one transaction on a worker thread. If the audit store cannot write the page, the batch rolls back, the server logs the exception type, and the response retains the documents allowed by the filter. Direct single-event logging reports storage errors to its caller.

The default audit file is `security_audit.db`. The default size threshold is 100 MiB, the active retention period is 90 days, and the maintenance interval is one hour. Writes and audit-trail reads both check the persisted interval. Idle databases are checked when traffic resumes. The maintenance owner uses SQLite's writer lock, so concurrent workers retain the same live database file throughout rotation. Other audit writes may wait for this lock subject to SQLite's connection timeout.

When the logical database size exceeds the threshold, maintenance publishes a consistent SQLite snapshot alongside the active file. The page count includes committed WAL content. The active database retains the most recent 30 days, or the configured retention period when shorter. If only recent rows remain, further size checks wait until rows can age out before rotating again. Normal age cleanup uses the configured retention period. Deletions commit before optional compaction.

Archives use a timestamp and a unique identifier followed by `.archive.gz`. If compression fails, the published `.archive` file remains readable with SQLite. A snapshot publication failure leaves the live history intact for a later check. Operators manage the retention of published archive files separately.

## Search request diagnostics

Ablation applies the same expected-user, rate, `media.read` and scoped-token checks as standard search before loading content. A permitted call still compares four retrieval conditions.

The standard, simple and advanced search handlers log the route, request ID, query length, elapsed milliseconds and document count or failure. Topic monitoring still receives the query. Client debug options do not enable raw server logging of result metadata, stage timings or exception details.

Partial results retain evidence and bounded error codes. Unstructured stage errors are replaced with a diagnostic placeholder, and per-stage timings and optional diagnostic fields may be empty. Unexpected downstream server errors keep their HTTP status with a generic public message. Use the request ID to correlate logs.
