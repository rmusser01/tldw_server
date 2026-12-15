# Document feedback analytics

Explicit feedback stores the user's response in their conversation database. The analytics store counts one vote per distinct document in an accepted submission. Replaying its idempotency key returns the existing feedback ID. If an analytics write fails, the user can still retrieve the committed feedback.

Each analytics row identifies a document by the first 16 hexadecimal characters of the SHA-256 digest of its identifier. Positive votes, negative votes, citations and retrievals have independent counters. A relevance rating contributes one sample to the running score sum and count. As in search-quality analytics, a star rating contributes its stars divided by five. A helpful-only vote, citation or unscored retrieval leaves the mean unchanged. A document with zero observed scores has a NULL mean.

The document writes for one explicit submission use one worker handoff and one transaction. Each upsert carries up to 250 document hashes. If a later chunk fails, the analytics transaction rolls back its earlier chunks.

## Existing analytics databases

On first startup after upgrading, SQLite and PostgreSQL migrate the document table in a transaction. Historical rows stored a mean without its sample count, and some old unscored writes stored zero. The migration preserves every non-NULL historical mean, including zero, as one sample. A NULL mean contributes zero samples. It cannot recover the original number or values of older observations.

If multiple rows share a hash, their counters, known score samples and most recent access time are combined. The oldest row retains its identifier, timestamp, document type and chunk size. A unique index then enforces one row per hash.
