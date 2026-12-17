# Reverse image search

The optional `image_search` research module exposes three separate operations over
one application-owned service. Each call uses one configured backend. There is no
implicit provider selection, fallback, pagination, queued search, or AI-overview
follow-up. Provider results are untrusted references, not verified authorship or
universal confidence scores.

| Purpose | REST POST | MCP tool |
| --- | --- | --- |
| Find copies and source pages | `/api/v1/research/image-sources` | `web.image_sources` |
| Find visually similar images/products | `/api/v1/research/image-similar` | `web.image_similar` |
| Identify a named entity with evidence | `/api/v1/research/image-identify` | `web.image_identify` |

## Enable and select a backend

Use the image entry in
[`mcp_modules.local_opt_in.example.yaml`](../../tldw_Server_API/Config_Files/mcp_modules.local_opt_in.example.yaml)
as a settings example; merge that entry into your module configuration. The other
entries in that file enable local filesystem and command tools and are independent
of image search. Point `MCP_MODULES_CONFIG` at the resulting YAML. Set the image
entry's `enabled: true` or `MCP_ENABLE_IMAGE_SEARCH_MODULE=true` explicitly.
The feature is disabled by default. An explicit false environment flag disables it
even when YAML enables it. `IMAGE_SEARCH_CONFIG`, when present, is a JSON object
replacing the image settings block; it does not itself enable the feature.

Configure backend IDs, credentials through `credential_ref: env:VARIABLE_NAME`,
operation defaults, and explicit `allowed_user_ids` or `allowed_roles`. Both grant
lists default to empty, so every backend is denied until granted. Core tool
permissions, API-key scopes, current profile policy and enforced governance still
apply. Cached provider capabilities never cache user grants. Unknown and
inaccessible backend IDs have the same `backend_not_found` behavior.

Query `GET /api/v1/research/image-backends` with the same authentication as search,
or list/read the MCP resource `image-search://backends`, before choosing a backend.
Inventory filters current grants and operation permissions. It exposes effective
`submission_methods` (including compatible input types and limits), `operations`,
`options`, `max_results`, `default_limit` and `default_operations`. These last two
fields distinguish the default number of results from the operations for which
this backend is the configured default. Inventory neither refreshes capabilities
nor consumes an approval. Custom capabilities refresh at startup and on the
existing maintenance worker; expired/unavailable snapshots hide the backend.

Search accepts exactly one non-null source: public `image_url`, positive integer
`upload_id`, or strict `image_base64` with `mime_type`. `upload_id` is a numeric
`MediaFiles.id`, not a media `db_id`, insertion UUID or filesystem path. Unknown
fields, null source fields, boolean integers, control-corrupted base64 and multiple
sources are rejected. Optional `backend` selects an explicit ID; omission uses
that operation's configured default. There is no implicit choice when no default
exists. `limit` is 1–25; omission resolves to `min(10, effective backend maximum)`.
Explicit limits above that maximum fail. `query` (500 characters) is only usable
for similar/identify when advertised; `language` (16 characters) likewise needs
support. Backend IDs are at most 64 characters and URLs at most 8,192.

## Upload an owned original, discover its file ID, then search

The existing upload path works even when image search is disabled and no backend
or provider credential is configured. It retains validated static images without
OCR, generation, embedding, claims extraction, indexing or search-provider work.
Use multipart files, `media_type=image`, `keep_original_file=true`, and
`perform_analysis=false`. Image URLs and incompatible/missing retention or analysis
form values are rejected. Non-image ingestion retains its existing behavior.

```bash
curl -H "X-API-KEY: $TLDW_API_KEY" \
  -F media_type=image -F keep_original_file=true -F perform_analysis=false \
  -F 'files=@sample.png;type=image/png' http://127.0.0.1:8000/api/v1/media/add
curl -H "X-API-KEY: $TLDW_API_KEY" \
  http://127.0.0.1:8000/api/v1/files/reference-images
```

A successful upload result contains `status: "Success"`, `db_id` and
`original_file_id`. Match `original_file_id` to discovery's `items[].file_id`.
The two numeric ID namespaces may coincidentally contain the same value; never
substitute `db_id`. Discovery/search resolve the authenticated owner's database
and exclude deleted or trashed originals. Deduplication preserves the owned
original. Failed new storage/DB persistence compensates newly created resources.

For example, if the returned `original_file_id` is 42:

```bash
curl -H "X-API-KEY: $TLDW_API_KEY" -H 'Content-Type: application/json' \
  -d '{"upload_id":42,"backend":"custom_local"}' \
  http://127.0.0.1:8000/api/v1/research/image-sources
```

For MCP, authenticate to `/api/v1/mcp/request`, send `initialize`, retain the
returned `mcp-session-id`, then send the existing initialized notification and a
`tools/call` request. See [client examples](../MCP/Unified/Client_Snippets.md).
The domain arguments are identical:

```json
{"jsonrpc":"2.0","id":2,"method":"tools/call","params":{"name":"web.image_sources","arguments":{"upload_id":42,"backend":"custom_local"}}}
```

Replace the route/tool with the similar or identify operation as needed. MCP adds
its ordinary content/evaluation envelope around the shared domain result.

An interrupted upload can leave an active media record before its original file
is published. A repeat upload of the same bytes then returns an unavailable
original while that record remains active. Investigate and retire an incomplete
record through normal media management after confirming the original writer has
stopped. Automatic repair of an interrupted original publication is pending.

### Upgrade PostgreSQL deployments with separate database roles

1. Stop the old API and workers. From the updated checkout, configure the same
   PostgreSQL Media database with its content schema-owner connection in
   `TLDW_CONTENT_PG_DSN`. Activate the project virtual environment and open the
   Media database once to reconcile its full-text trigger and clear old vectors
   for metadata-only images.

   ```bash
   TLDW_CONTENT_DB_BACKEND=postgresql python - <<'PY'
   from tldw_Server_API.app.core.DB_Management.media_db.api import create_media_database
   from tldw_Server_API.app.core.DB_Management.scope_context import scoped_context

   with scoped_context(user_id=None, is_admin=True):
       db = create_media_database("schema-owner-upgrade", db_path=":memory:")
       db.close_connection()
   PY
   ```

2. If public staging uses PostgreSQL AuthNZ, run the existing AuthNZ initialization
   once with the AuthNZ schema-owner credentials configured in `DATABASE_URL`.
   `python -m tldw_Server_API.app.core.AuthNZ.initialize` creates and seeds the
   staging tables. Give the AuthNZ serving role `SELECT`, `INSERT`, `UPDATE` and
   `DELETE` on `image_search_staging`, and `SELECT` and `UPDATE` on
   `image_search_staging_quota_lock`, through your existing database grants.
3. Restore the regular serving credentials and start the API and workers. Media
   startup checks the owner-reconciled trigger before admitting a serving role.
   Staged image search also checks the AuthNZ staging tables at startup.

## Providers and limits

| Backend provider | Operations | Direct original bytes | URL input |
| --- | --- | --- | --- |
| `serpapi_google_lens` | sources, similar | 500,000 bytes; multipart `/image`, then one `/search` by image ID | Service ceilings |
| `serpapi_bing_visual` | sources, similar, identify | Unsupported | Service ceilings and at most 4,000 × 4,000 pixels |
| `tineye` | sources | 1,000,000 bytes, conservative local integration policy | Service ceilings |
| `custom_http` | Advertised subset | Advertised `image_base64` limits | Independently advertised `image_url` limits |

Commercial base URLs are `https://serpapi.com` and
`https://api.tineye.com`. SerpApi uses the referenced API key; TinEye sends it as
`X-API-KEY`. Lens sources map `exact_matches`; Lens similarity maps
`visual_matches`, with supported query refinement. Bing maps
`pages_with_this_image`, `related_content`, and `looks_like` respectively. Lens
identification is absent and fails before acquisition. TinEye similarity and
identification are unsupported. TinEye's 1,000,000-byte direct cap is local policy,
not a currently documented upstream maximum. No live commercial request is part
of default tests; production request/response behavior remains unverified without
an explicitly configured benign-image live check.

All inputs must be static JPEG, PNG or WebP, at most **3 MiB (3,145,728 bytes)** and
**16,000,000 pixels**. Administrator `max_image_bytes` and `max_image_pixels` are
strict positive integers that can lower these ceilings, never raise them. They
also govern `/media/add`, independently of feature/backend enablement; invalid
cap configuration fails safely before durable storage. Search intersects these
limits with both configured and provider-declared limits for the selected method.
There is no resize, re-encoding or switch to staging after a direct cap failure.
Image-format compression is supported; nonidentity HTTP content coding is rejected
before allocation for source images and provider bodies.

The REST JSON body is streamed with a **4,210,688-byte wire cap** (3 MiB base64
allowance plus 16 KiB overhead). Escaping, encoding and excess JSON overhead can
hit that cap sooner; prefer `upload_id` for large originals. Existing MCP transport
envelope limits remain unchanged and can be smaller. These wire limits do not
increase decoded image caps. Provider decoded responses are bounded to 2 MiB,
and the public domain result to 256 KiB, 25 results, 20 warnings and five evidence
references per identification candidate.

## Private data, approvals and deployment

`private_submission` defaults to `disabled`. `direct` permits external byte
submission; `staged` additionally permits temporary public URLs. A trusted
non-forwarding self-hosted custom backend can accept direct bytes while external
submission stays disabled. Its independent `allow_private_images` must still be
true. **Every public staging operation requires `staged`, including a local
URL-only recipient.** A source presented as public cannot be an authenticated
server file/media/staging URL; use its owned upload reference instead.

A private custom collection is **one shared collection visible to all configured
grant holders**, not per-user row isolation. Set `collection_scope` to
`{kind: private, name: ...}` and attest `collection_credential_scoped: true` only
when the endpoint/credential really scopes that collection. Upstream capabilities
cannot expand local grants or collection scope. Private identification with the
bundled commercial adapters needs Bing plus working, consented public staging.
A direct-only deployment needs a compatible custom byte-identification backend;
no such search engine is bundled.

Current approval scopes and existing exact matching decisions are checked
transiently, including original validated image arguments/options. Legacy broad
tool-only decisions do not qualify. **Creating new image approvals is unsupported
in this release.** Unmatched ask/ask-every-time fails closed with safe
`permission_required` / `image_approval_unavailable` information; there is no
supported UI flow that creates a new argument-bound image approval. Ordinary
sibling-tool approvals keep their existing behavior.

REST and MCP share the existing Resource Governor: initially 10 logical requests
per user per minute and three concurrent calls per configured backend. Memory
mode requires `RG_BACKEND=memory`, explicit `single_worker: true` and one application instance. Multiple
workers/instances require real shared Redis, failing closed on outage; local
fallback/stub Redis is insufficient. A safe proven-unsent retry belongs to the
same logical request; ambiguous submission failures are not retried.
Use `RG_BACKEND=redis` for that topology and configure the existing Redis connection
as described in the [Resource Governor guide](../../tldw_Server_API/app/core/Resource_Governance/README.md).
Keep the shipped `image_search.requests` and `image_search.backend` policies in the
selected file/DB policy store; unsafe or missing policies deny search before work.

Public staging also requires an HTTPS `staging_base_url` reachable by the provider
(for example `https://images.example.org`; the service appends
`/api/v1/research/image-staging/{token}`).
Tokens have at least 128 bits of entropy, expire after ten minutes, and allow
repeated reads until revoked. Responses use `Cache-Control: no-store`. The default
64 MiB byte-weighted quota counts pending, live and revoked resources until bytes
are physically reclaimed. The bundled filesystem transient implementation is
POSIX and **single-serving-instance only**: stable advisory locks, exact final/tmp
objects and expiry checks under lock provide recovery. Distributed staging requires
PostgreSQL shared records **and an explicitly conforming shared-byte storage
implementation**. No remote/shared-filesystem implementation is bundled; shared
fake-backend tests are contract evidence only. Distributed search without staging
still requires Redis.

Execution has a 60-second whole-call budget encompassing authority, admission,
acquisition, staging and provider work. Owned cleanup runs afterward under one
total ten-second budget including staging revocation and lease release. Caller
cancellation retains owned cleanup custody; incomplete reclamation remains counted
for expiry/restart recovery and the startup/every-minute sweeper. A safe
`cleanup_pending` warning can accompany a successful result. Deleting local staging
does not delete a provider's copy or cache. Provider upload retention/expiry is
controlled upstream; review provider terms separately before permitting submission.
SerpApi documents ten-minute Lens image-ID expiry; that upstream identifier's
lifetime is separate from local staging revocation and does not prove erasure.

## Custom HTTP v1 contract

Configure a fixed administrator-controlled base URL. HTTPS is required for remote
backends; explicitly self-hosted endpoints may use HTTP. Optional credentials use
`Authorization: Bearer <resolved credential>`. Redirects and ambient client
credentials are not allowed. The adapter requests `GET <base>/v1/capabilities` at
startup/refresh; snapshots expire after 300 seconds and credential rotation
invalidates them. Example response:

```json
{
  "schema_version":1,
  "operations":["sources","similar","identify"],
  "max_results":5,
  "input_limits":{
    "image_base64":{"mime_types":["image/png","image/jpeg","image/webp"],"max_image_bytes":1048576,"max_image_pixels":4000000},
    "image_url":{"mime_types":["image/png","image/jpeg","image/webp"],"max_image_bytes":3145728,"max_image_pixels":16000000}
  },
  "options":{
    "sources":{"query":false,"language":false},
    "similar":{"query":true,"language":false},
    "identify":{"query":true,"language":false}
  }
}
```

All fields are strict; unknown versions/fields and incomplete per-input limits
fail closed. Options must contain exactly the advertised operations. This response
contains facts, never grants, credentials or collection metadata. POST to
`<base>/v1/sources`, `/v1/similar` or `/v1/identify` with exactly one image source:

```json
{"schema_version":1,"request_id":"0123456789abcdef0123456789abcdef","image_url":"https://images.example.org/photo.png","limit":5}
```

For direct submission, replace `image_url` with the original bytes encoded as
`image_base64` and their validated `mime_type`. Optional supported `query` and
`language` are included when requested. `request_id` is a new 32-character opaque
hex value. User IDs, backend IDs and upload IDs never cross this boundary.
HTTP 200 success must contain all five envelope fields below. Example typed results:

```json
{"schema_version":1,"ok":true,"results":[{"title":"Copy of the image","page_url":"https://example.org/source","match_type":"modified","score":{"value":92,"scale":"provider match score, 0–100"}}],"truncated":false,"warnings":[]}
```

```json
{"schema_version":1,"ok":true,"results":[{"title":"Similar lamp","page_url":"https://example.org/lamp","product":{"name":"Lamp","price":"$14.99","currency":"USD","availability":"in stock"}}],"truncated":false,"warnings":[]}
```

```json
{"schema_version":1,"ok":true,"results":[{"name":"Example landmark","entity_type":"landmark","evidence":[{"title":"Landmark reference","page_url":"https://example.org/landmark"}]}],"truncated":false,"warnings":[]}
```

Private collections may use opaque `asset_id` in place of `page_url`; filesystem
paths are invalid. Identification candidates require a name, supported
`entity_type` and nonempty evidence. A valid response with insufficient evidence
can explicitly return `results: []` plus an `insufficient_identification_evidence`
warning. An ordinary visual-match title is not an identity. A nonempty custom
typed candidate missing evidence is invalid; malformed/nonempty all-malformed
data must never be converted to a successful no-match result.

For HTTP 400–599 errors, return the strict v1 failure envelope:

```json
{"schema_version":1,"ok":false,"reason_code":"rate_limited","message":"Capacity unavailable"}
```

Allowed custom failure reasons are `unsupported_image`, `image_limit_exceeded`,
`unsupported_option`, `unsupported_capability`, `backend_unavailable` and
`rate_limited`. Provider text is replaced with safe local messages. A valid 429
may supply bounded Retry-After metadata. The public failure contains `ok: false`,
`operation`, `reason_code`, `message`, and optional finite nonnegative
`retry_after_seconds` at most 3,600; this is advisory, not an automatic sleep/retry.
REST maps denied policy to 403, missing images/backends to 404, quota to 429,
invalid provider data to 502, unavailability to 503 and execution deadline to 504.
Native authentication/schema/wire-limit failures retain their transport envelopes.

CLIP Retrieval is a possible future adapter for an operator's own index. It is
neither a bundled web-scale backend nor an implementation of this v1 protocol.

## Observability and release checks

Image arguments, URLs, upload IDs, hashes, credentials and raw provider bodies are
excluded from generic hooks, audits and error capture. Safe operation/backend,
count and duration metrics remain. Literal/percent-escaped reflections of the
current staging token are removed from output; this is not a general decoder for
arbitrary malicious encodings.

Automatic native/contrib FastAPI capture excludes the three image POST routes,
the whole staging prefix, and generic MCP ingress `/api/v1/mcp/tools/execute`,
`/api/v1/mcp/request` (including batch) and `/api/v1/mcp/ws`, including suffixes.
Consequently sibling tools also lose automatic HTTP/WS MCP envelope spans and
pre-dispatch failure traceback detail. Safe application/protocol MCP traces and
metrics and ordinary research/web-route traces remain.

Native FastAPI has independent original-body/value/error telemetry. The
application composes its `exclude(scope)` first, preserving existing exclusions;
an unknown native shape fails startup with `Image search unavailable: native
tracing exclusions are not verified`. Older FastAPI with both native attributes
absent is supported. Externally pre-installed contrib instrumentation without the
application's verified exclusion marker fails startup before image clients or
staging with `Image search unavailable: tracing exclusions are not verified`.
OTel remains optional. Release tests exercise native SDK span and log capture.
The contrib FastAPI integration test also verifies that sibling spans remain and
image exception details stay excluded.

Run deterministic `tests/Image_Search`, the MCP image module tests, and the named
reference-image/files/ingestion/governance regressions from the project venv.
Use real configured Redis/PostgreSQL fixtures where available. No default test
submits a paid image. Live Lens/Bing/TinEye smoke checks require explicit credentials
and a benign image; absent those inputs, report each as unverified. An AI-authored
PR still needs the human requester's own rationale-bearing Change summary before
merge; see the [merge policy](../superpowers/AI_GENERATED_PR_CHANGE_SUMMARY_POLICY_2026_04_17.md).

See [TASK-16399](https://github.com/rmusser01/tldw_server/blob/dev/backlog/tasks/task-16399%20-%20Port-reverse-image-search-to-current-dev.md)
for the dev port's test and security results, review, and deployment limits.
