# External_Sources

## 1. Descriptive of Current Feature Set

- Purpose: Connect external providers to import and sync content into local media collections.
- Capabilities:
  - OAuth linking, account listing/removal
  - Browsing remote sources (Drive folders/files, OneDrive folders/files, Notion pages/databases, Gmail labels/messages)
  - Reference-manager imports for Zotero collections in v1
  - Creating sources with per-org policy enforcement; queuing import jobs
  - Source-level sync cursors, webhook state, and legacy-import rescan markers
  - Canonical remote-to-media bindings and append-only item sync events
  - Shared file-sync reconciliation for Google Drive and OneDrive:
    - bootstrap import into `Media`
    - delta sync into `DocumentVersions`
    - archive on upstream delete
    - degraded state when a new upstream revision fails ingestion
  - Manual sync status/trigger endpoints and webhook-triggered incremental sync
  - APScheduler bridge that enqueues renewal, replay, and incremental sync jobs
  - Org policy admin: allowed providers, paths, domains, quotas
  - Sync status summaries that surface duplicate and metadata-only reference-manager counts
- Inputs/Outputs:
  - Inputs: OAuth code/state, provider selection, source path/IDs, policy documents
  - Outputs: accounts, sources, sync status, import/sync job descriptors; ingested content in Media DB v2
- Related Endpoints:
  - Connectors API: `tldw_Server_API/app/api/v1/endpoints/connectors.py:46` (providers/catalog, authorize/callback, accounts, sources, jobs, policy)
  - Sync status: `tldw_Server_API/app/api/v1/endpoints/connectors.py:685`
  - Manual sync trigger: `tldw_Server_API/app/api/v1/endpoints/connectors.py:723`
  - Provider webhooks: `tldw_Server_API/app/api/v1/endpoints/connectors.py:753`
- Related Schemas:
  - `tldw_Server_API/app/api/v1/schemas/connectors.py:1`

### Account credentials

Multi-user and production deployments require a valid `WORKFLOWS_ARTIFACT_ENC_KEY`
for account writes. The same rule applies when `CONNECTORS_REQUIRE_TOKEN_ENCRYPTION`
is enabled. Only local single-user deployments with encryption disabled and no
configured keys can store access and refresh tokens in separate plaintext columns.
The secondary key supports reads during rotation. Writes require the primary key
once either key is configured.

A successful refresh after enabling encryption wraps both credentials and clears
the old plaintext refresh column. Providers may return a new refresh token or
omit it to retain the previous one. A failed encryption leaves the stored
credentials unchanged. Account linking returns HTTP 503 if credential storage is
unavailable. Browsing returns HTTP 503 if the stored envelope cannot be read.
Restore the correct key before retrying, or relink accounts that lost their
refresh token before upgrading.

### Reference-Manager Import Mode (v1)

- Zotero is the only shipped reference-manager provider in v1.
- Reference-manager sources are `collection` sources, not file trees.
- Collection sync is flat in v1; child collections must be linked separately.
- Import mode is one-way and non-destructive by default:
  - newly discovered upstream items can create or bind local records
  - later upstream edits do not rewrite local content or titles automatically
  - upstream deletes do not remove local items automatically
- The organization’s allowed file types and maximum file size also apply to reference attachments. The importer ranks eligible candidates by declared size, title length, then attachment key (descending). If the actual download exceeds the limit, it tries the next candidate. An item with no eligible attachment can still match existing media or retain a metadata-only binding.
- The import job result reports rejected attachment counts by reason in `attachment_skips` (`disallowed_file_type` and `file_too_large`). These count individual candidates, including rejected alternatives for an imported item. Zotero credentials stay on their original HTTP origin when a download redirects.
- Sync status surfaces `duplicate_count` and `metadata_only_count` so collection imports distinguish deduped records from metadata-only references.

## 2. Technical Details of Features

- Architecture & Data Flow:
  - Provider connectors implement a small interface; file-hosting providers also implement the sync adapter contract (`list_changes`, `download_or_export`, webhook subscribe/renew/revoke)
  - Reference-manager providers implement a separate collection/item/attachment adapter contract and keep bibliographic identity distinct from attachment identity
  - Service functions write connector account/source/binding state to AuthNZ DB tables via async pool
  - The shared sync coordinator reconciles remote change events into local `Media` and `DocumentVersions`
  - Drive and OneDrive advance a delta cursor or complete a bootstrap after all eligible files on that page or scan have been handled. A temporary transfer, conversion, or storage failure leaves the checkpoint available to another worker. The Jobs progress message records processed, failed, degraded, and deferred counts, and the job uses its configured retry budget with a 30-second backoff. After that budget is exhausted, another scheduled or manual sync can resume the source.
  - Successful delta items have short-lived AuthNZ receipts scoped to the source and page. An unsuccessful item defers its own later changes while independent siblings continue. Replacing the cursor retires that page's receipts. The native document-version UUID identifies a committed remote revision even if the binding write is interrupted or that revision recurs on another page. Without a provider revision, the worker uses the Drive change timestamp when supplied, then the observed page and event. Snapshots without a native revision use the content and preceding bound version. A policy-excluded existing binding keeps its degraded status and diagnostic.
  - OAuth state is generated on authorize, stored in AuthNZ DB, and consumed once during callback
  - Account linking, source creation, import and manual sync use the authenticated active organization. A sole membership is implicit. Multiple memberships without a selection return HTTP 400 and an out-of-scope selection returns HTTP 403. An explicit single-user principal with no memberships uses organization 1.
  - Manual jobs retain the selected organization in the job payload and recheck membership before applying its current policy. The daily usage counter is per user. An active job under a different policy scope returns HTTP 409. Scheduled and historical jobs without a saved selection stop if their membership lookup returns multiple organizations.
  - OAuth callbacks consume matching, unexpired state once, including temporary Zotero metadata.
  - Webhook callbacks only validate, dedupe, and enqueue Jobs; they never perform ingestion inline
  - The recurring scheduler scans sources and enqueues `incremental_sync`, `subscription_renewal`, or `repair_rescan`
  - Reference-manager imports write canonical scholarly `safe_metadata`, persist per-item bindings, and record metadata-only rows when no retrievable attachment exists
- Key Classes/Functions:
  - Connectors service: `core/External_Sources/connectors_service.py` (policy upsert/get, accounts/sources CRUD)
  - Shared reconciliation: `core/External_Sources/sync_coordinator.py`
  - Worker execution: `app/services/connectors_worker.py`
  - Recurring scheduler: `app/services/connectors_sync_scheduler.py`
  - Providers: `google_drive.py`, `onedrive.py`, `gmail.py`, `notion.py`; registry: `get_connector_by_name`
- Dependencies:
  - Internal: AuthNZ DB pool, policy helpers, Logging context
  - External: Google Drive API, Microsoft Graph, Gmail API, Notion APIs; tokens stored via DB
- Data Models & DB:
  - AuthNZ DB tables: `external_accounts`, `external_sources`, `external_items`, `external_source_sync_state`, `external_item_events`, `org_connector_policy`, `external_oauth_state` (SQLite/PG variants)
  - Reference-manager bindings live in `external_reference_items`, which stores provider item identity, collection identity, dedupe reason, and raw reference metadata
  - `core/DB_Management/Connectors_DB.py` records each upgrade in `external_connector_migrations` in the same transaction as the schema changes. The first request to an older store needs schema write access. SQLite serializes upgrades with its writer lock and PostgreSQL uses a transaction advisory lock.
  - Version 1 flags sources with legacy `external_items` rows missing `media_id` for a full rescan. Later reads leave cleared flags alone. A binding upsert checks only the item it changed, preserving any existing media link and marking its source if the item still lacks one.
  - `external_source_sync_state` stores cursor, webhook, retry, and active-job fence state per source
  - File content versions remain in Media DB v2 `DocumentVersions`; connector tables do not duplicate content bodies
- Configuration:
  - `CONNECTOR_REDIRECT_BASE_URL` for OAuth and webhook callbacks; required outside test mode and must be `https://` unless targeting localhost for local development
  - `CONNECTOR_OAUTH_STATE_TTL_MINUTES` to control OAuth state validity (default: 10)
  - `CONNECTORS_SYNC_SCHEDULER_ENABLED` to start recurring source scans
  - `CONNECTORS_SYNC_SCHEDULER_SCAN_SEC` to control scan cadence (default: 300)
  - `CONNECTORS_SYNC_RENEWAL_LOOKAHEAD_SEC` to renew subscriptions before expiry (default: 3600)
  - `EMAIL_GMAIL_CONNECTOR_ENABLED` to expose the Gmail provider in connector APIs
- Concurrency & Performance:
  - Import/sync jobs are queued through Jobs with source-scoped fencing and idempotent reservation
  - A new Google Drive source keeps its watch token (or a token obtained before listing) as a pending bootstrap position. The worker lists the selected file or folder and its configured descendants before promoting that position to the incremental cursor.
  - OneDrive reads the complete initial Graph delta enumeration, including repeated items and tombstones, and selects the configured subtree by item and parent IDs before downloading content. The final page supplies the replay position. An interrupted scan or transfer leaves the source eligible for another bootstrap. The next sync replays changes from the saved position.
  - Pagination and cursor-based delta sync are used for large sources
  - During import, the worker compares the strongest marker available on both copies of an item. It checks content hash first, then provider version, then modification time. A difference triggers ingestion. First-seen items and items with no comparable markers are ingested.
- Error Handling:
  - A provider request that returns HTTP 401 retries once after the connector refreshes its credentials and the new tokens are stored.
  - Outside Gmail's mailbox retry schedule, transport failures and HTTP 408, 429, and 5xx use the existing Jobs retry budget. Other HTTP client errors end the attempt. The source retains its last committed cursor and only the live Jobs attempt can settle its provider failure.
  - Cancellation releases the live attempt for another worker without consuming a retry. The worker closes its media handle on every exit.
  - The worker imports PDF text after the parser reports success or a warning with a text result. A completed blank PDF is valid. Extraction errors retain the previous revision and cursor so the failed file can be retried.
  - Failed upstream revisions keep the last good local version active and mark the binding `degraded`
- Security:
  - RBAC by role; email/workspace validations; path/domain allow/deny lists; token handling in AuthNZ DB
  - Webhook deliveries are deduped via `external_webhook_receipts`

## 3. Developer-Related/Relevant Information for Contributors

- Folder Structure:
  - `External_Sources/` (provider adapters, policy), service helpers, endpoints under `/api/v1/endpoints/connectors.py`
- Extension Points:
  - Add a provider module and wire into `get_connector_by_name`; implement browse, list, token exchange, and sync adapter methods as needed
  - New scholarly/reference-manager providers should implement the reference-manager adapter contract instead of the file-sync contract unless they truly expose file-style deltas
- Coding Patterns:
  - Async DB via pool; structured logs; keep endpoints thin (service owns DDL and logic)
  - File-hosting providers should keep provider-specific delta/webhook details inside the adapter and let the coordinator own reconciliation semantics
- Tests:
  - `tldw_Server_API/tests/External_Sources/test_policy_and_connectors.py:1`
  - `tldw_Server_API/tests/External_Sources/test_token_refresh_envelope.py:1`
  - `tldw_Server_API/tests/External_Sources/test_connectors_worker_file_sync.py:1`
  - `tldw_Server_API/tests/External_Sources/test_reference_manager_contract.py:1`
  - `tldw_Server_API/tests/External_Sources/test_reference_manager_storage.py:1`
  - `tldw_Server_API/tests/External_Sources/test_reference_manager_dedupe.py:1`
  - `tldw_Server_API/tests/External_Sources/test_zotero_connector.py:1`
  - `tldw_Server_API/tests/External_Sources/test_connectors_webhooks.py:1`
  - `tldw_Server_API/tests/External_Sources/test_connectors_worker_reference_sync.py:1`
  - `tldw_Server_API/tests/MediaIngestion_NEW/integration/test_external_file_sync_integration.py:1`
  - `tldw_Server_API/tests/MediaIngestion_NEW/integration/test_external_reference_import_integration.py:1`
- Local Dev Tips:
  - Use TEST_MODE and mock provider modules in tests; set callback base URL via env for manual flows
- Pitfalls & Gotchas:
  - Quotas per role; pagination cursors; workspace and domain constraints
  - Legacy `external_items` rows without `media_id` must be replayed before cursor-only sync is trustworthy
  - Webhook callbacks should only enqueue work; never add ingestion logic to the request path
  - Manual sync queues a job and returns immediately; it does not run inline with the API request
- Follow-up candidates:
  - Additional file-hosting providers such as Dropbox, Box, and SharePoint
  - Richer admin/source observability beyond the current per-source sync status endpoint
