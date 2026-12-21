# Retrying data table regeneration

Send `POST /api/v1/data-tables/{table_uuid}/regenerate` with an optional
`Idempotency-Key` header. Use a new key for each intended regeneration. Without
the header each request starts a new generation, even with an identical body.

```http
POST /api/v1/data-tables/8f0caa85-f652-4025-b67a-613ac260df04/regenerate HTTP/1.1
Content-Type: application/json
Idempotency-Key: 9c396a4c-fa07-4a63-a791-e3b62adef1ff

{"prompt":"Extract facts","max_rows":20}
```

- Use a nonblank key of at most 256 characters. Keys are scoped to the caller,
  table owner and table UUID. Repeat the same request body after a lost response.
- A retry can change `wait_for_completion` or `wait_timeout_seconds`. The default
  response is HTTP 202 with the job identity and current table summary. Waiting
  for a successfully published result returns HTTP 200 with table details.
- HTTP 503 means the queue or its receipt lookup was unavailable. Retry with
  the same key. A confirmed enqueue failure marks the matching reservation
  failed. If the outcome is unknown, the reservation stays in place until a
  worker or retry resolves it.
- HTTP 409 can indicate a changed request, a newer regeneration, an edit that
  invalidated a pending reservation, or a rejected job. Read the current table
  before deciding whether to start another regeneration.

Retries rely on the current Media reservation and retained Jobs receipts,
including archived jobs. Once both are gone, the server cannot recognize a
previous request. Deploy updated workers before enabling keyed requests so
they can read the additional retry information on pending reservations.
