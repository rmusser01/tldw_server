# Vector Stores API - Admin and Query Filters

This document describes vector store administration endpoints and advanced query filters.

## Endpoints

- GET `/api/v1/vector_stores/{store_id}/vectors`
  - List vectors with pagination and optional filtering/sorting.
  - Query params:
    - `limit` (int, default 50)
    - `offset` (int, default 0)
    - `filter` (JSON-encoded object; see Filter Grammar)
    - `order_by` (`id` or `metadata.<key>`)
    - `order_dir` (`asc` or `desc`)

- GET `/api/v1/vector_stores/{store_id}/admin/index_info`
  - Returns backend index info.
  - For PG: `{ index_type: 'hnsw'|'ivfflat'|'none', ops, dimension, metric, ef_search }`
  - For Chroma: `{ backend: 'chroma', index_type: 'managed', dimension, count }`

- POST `/api/v1/vector_stores/admin/hnsw_ef_search`
  - Body: `{ "ef_search": 128 }`
  - Sets session-level HNSW `ef_search` for PG. No-op for Chroma.

- POST `/api/v1/vector_stores/{store_id}/admin/rebuild_index`
  - Body: `{ "index_type": "hnsw"|"ivfflat"|"drop", "metric": "cosine"|"euclidean"|"ip", "m": 16, "ef_construction": 200, "lists": 100 }`
  - Drops existing embedding index and creates requested type (or drops only).

## Import existing media embeddings

Send a POST request to `/api/v1/vector_stores/create_from_media` with `use_existing_embeddings` set to `true`. Select media with `media_ids` or `keywords`. The import copies the owner’s stored chunks, including their IDs, vectors, documents and metadata, to a new store or to `update_existing_store_id`. It recognizes both current string and historical numeric media identifiers. A selection with no matching vectors completes with `upserted` equal to zero.

The response includes `store_id`, `batch_id` and the number of acknowledged upserts. A failed source read or destination write returns HTTP 500 with these fields in `detail`. Read progress at `GET /api/v1/vector_stores/{store_id}/vectors/batches/{batch_id}`. To retry, send the selection again with the returned `store_id` as `update_existing_store_id`. Each retry upserts the same source chunk IDs.

## Vector batch status

`POST /api/v1/vector_stores/{store_id}/vectors/batches` returns the saved record after the write completes. Poll `GET /api/v1/vector_stores/{store_id}/vectors/batches/{batch_id}` using its `id` and the original store. Both responses include `id`, `store_id`, `user_id`, `status`, `upserted`, `error`, `created_at`, `updated_at` and `meta`. Workers sharing the same per-user database see the same history.

If a request is cancelled before the provider acknowledges the write, the server records `failed` when batch storage is available. Some vectors may already have been written. Inspect the destination before retrying. After acknowledgement the server finishes recording `completed` even if the client disconnects.

Polling returns HTTP 404 if the batch is absent or belongs to another user or store. A storage outage during lookup or initial batch creation returns HTTP 503. Creation must succeed before any vector write. If the vectors were written but completion could not be confirmed, HTTP 500 includes the batch ID. Check the store before retrying because the batch may still say `processing`.

## Filter Grammar

Filters are JSON objects applied against metadata. The adapter supports a simple grammar:

- Logical operators:
  - `$and`: list of subclauses
  - `$or`: list of subclauses
- Field operators:
  - `$eq` (or plain value)
  - `$neq`
  - `$in` (array of values)
  - `$gt`, `$gte`, `$lt`, `$lte` (numeric comparisons)

Examples:

- Equality on a field
```json
{"genre": "sci-fi"}
```

- Numeric comparison
```json
{"score": {"$gte": 0.8}}
```

- IN list
```json
{"tag": {"$in": ["a", "b", "c"]}}
```

- AND
```json
{"$and": [ {"genre": "sci-fi"}, {"score": {"$gte": 0.8}} ]}
```

- OR
```json
{"$or": [ {"author": "alice"}, {"author": "bob"} ]}
```

Ordering:
- `order_by=id` sorts by vector id.
- `order_by=metadata.<key>` sorts lexicographically by the metadata field.
- `order_dir=asc|desc` controls direction.

Notes:
- PG backend compiles filters into SQL (`metadata @> ...` plus basic operators).
- Chroma backend forwards simple `where` filters where supported; advanced operators fall back to basic semantics or client-side processing.
