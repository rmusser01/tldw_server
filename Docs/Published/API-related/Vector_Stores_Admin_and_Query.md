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

## Generate embeddings from media

When generating embeddings for a new store, the API checks token limits across the selection in bounded pages before reserving its name or calling the provider. It reads the selection again and validates each slice as it writes. A failed import leaves the new store unpublished.

For an existing store, the API validates and writes one slice at a time. If a later slice fails, earlier acknowledged writes remain in the store. Retry with the same destination and selection to upsert those chunk IDs again.

## Import existing media embeddings

Send a POST request to `/api/v1/vector_stores/create_from_media` with `use_existing_embeddings` set to `true`. Select media with `media_ids` or `keywords`. The import copies the owner’s stored chunks, including their IDs, vectors, documents and metadata, to a new store or to `update_existing_store_id`. It recognizes both current string and historical numeric media identifiers. A selection with no matching vectors completes with `upserted` equal to zero.

The response includes `store_id`, `batch_id` and the number of acknowledged upserts. A failed source read or destination write returns HTTP 500 with these fields in `detail`. Read progress at `GET /api/v1/vector_stores/{store_id}/vectors/batches/{batch_id}`. For a failed new store, retry with the original `store_name` and omit `update_existing_store_id`. The failed destination ID remains unpublished. For an existing store, retry with the same `update_existing_store_id`. Acknowledged rows remain in place and the retry writes the same source chunk IDs. Batch metadata identifies the destination as `new` or `existing` and reports retained writes in `applied`.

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


## Names, metadata and publication

Create and rename reserve a trimmed, case-insensitive name per owner. A conflicting request receives HTTP 409. Change a name with the top-level `name` field. Including `embedding_model` or `embedding_provider` in `metadata` rejects the entire PATCH with HTTP 400. The name and all other metadata stay unchanged. Otherwise PATCH merges custom metadata and ignores nested changes to `openai_id`, `owner`, `name`, `created_at` and `embedding_dimension`.

For managed stores, PATCH and DELETE share one writer claim. A concurrent change returns HTTP 409, including when an edit is based on a stale registry snapshot. Read the latest store before retrying the edit. A failed rename keeps its claim until the provider rollback attempt finishes. If deletion finishes while PATCH is reading provider metadata, PATCH returns HTTP 404. A delayed edit cannot recreate the deleted store.

Duplicates retain source metadata and vector width. A conflicting explicit width returns HTTP 400 before allocation. Before publishing a duplicate, the server checks that the source and page counts agree and the destination contains the expected number of vectors. If verification fails, the destination stays hidden and its name is released for retry. New media imports appear in the API after the final write succeeds. When a new Chroma store accepts generated or copied media vectors, the API publishes their actual width so the store can be duplicated even if you omitted `dimensions`. Keep store IDs opaque.

Each owner's `vector_store_meta.db` is part of the durable data for both Chroma and pgvector. All workers must share it. Back it up with the vector data. See [ADR-329](../../ADR/329-vector-store-publication.md) for upgrade and recovery considerations.
