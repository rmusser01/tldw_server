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

## Direct vector write limits

Set positive integer environment variables to control store creation and direct upserts. Missing, invalid or non-positive vector limits use the defaults below. A request at the limit is allowed.

| Variable | Default | Applies to |
| --- | ---: | --- |
| `VECTOR_STORE_MAX_RECORDS` | 2048 | Records per direct or batch upsert |
| `VECTOR_STORE_MAX_DIMENSIONS` | 8192 | Declared store width and each vector width |
| `VECTOR_STORE_MAX_VALUES` | 2097152 | Record count times vector width, including generated rows |
| `VECTOR_STORE_MAX_TEXT_CHARS` | 2097152 | Total Unicode characters in all record content, including documents supplied alongside vectors |

Both `POST /api/v1/vector_stores/{store_id}/vectors` and its `/batches` variant return HTTP 413 when a ceiling is exceeded. If the width is available only from storage, the server checks it after reading collection metadata. For example, 1,000 records of width 1,536 fit the default value budget. Split larger writes into smaller requests.

Text rows use the existing `EMBEDDINGS_MAX_BATCH_SIZE` runtime setting (default 100). The server validates all texts against model token limits before embedding and submits provider batches sequentially. It sends one ordered write to storage after every batch succeeds. A non-positive provider batch size returns HTTP 503 for text embedding requests.

## Import existing media embeddings

Send a POST request to `/api/v1/vector_stores/create_from_media` with `use_existing_embeddings` set to `true`. Select media with `media_ids` or `keywords`. The import copies the owner’s stored chunks, including their IDs, vectors, documents and metadata, to a new store or to `update_existing_store_id`. It recognizes both current string and historical numeric media identifiers. A selection with no matching vectors completes with `upserted` equal to zero.

The response includes `store_id`, `batch_id` and the number of acknowledged upserts. A failed source read or destination write returns HTTP 500 with these fields in `detail`. Read progress at `GET /api/v1/vector_stores/{store_id}/vectors/batches/{batch_id}`. To retry, send the selection again with the returned `store_id` as `update_existing_store_id`. Each retry upserts the same source chunk IDs.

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
