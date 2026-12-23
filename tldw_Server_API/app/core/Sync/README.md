# Sync

Current servers support [Sync v2](../../../../Docs/API/sync-v2.md) under
`/api/v1/sync`. The `v1` in that path is the API version. The retired media
protocol used `POST /api/v1/sync/send` and `GET /api/v1/sync/get`. Both routes
now return HTTP 410 with the corresponding replacement URL.

## Moving from the old demo to Sync v2

The `Sync_Client.py` demo is retired. Running the file directly or running
`python -m tldw_Server_API.app.core.Sync.Sync_Client` exits with a migration
notice and a nonzero status before opening a database or contacting the server.
Changing the legacy endpoint URLs alone cannot convert sync-log entries or
numeric change IDs into v2 envelopes and cursors.

For a trial, open the running server's `/docs`, authenticate and use a test
dataset. All paths below are relative to `/api/v1/sync`.

1. Check `GET /capabilities` for supported domains, policies and limits.
2. Register a device with `POST /devices/register` and enroll a dataset with
   `POST /datasets/enroll`. Keep both IDs.
3. Use `POST /push` with a v2 envelope for an enrolled domain. Check that the
   envelope ID appears in `accepted` and review any rejections or conflicts.
4. Call `GET /pull` with the same `dataset_id` and `device_id`. Set `cursor=0`
   and `include_same_device_echoes=true` for this single-device trial. Verify
   the envelope ID and use the returned `next_cursor` for subsequent pages.

To try this flow against an isolated test API, run the existing integration
test from the repository root with the project virtual environment active.

```bash
python -m pytest -q tldw_Server_API/tests/Sync/test_sync_v2_endpoints.py::test_pull_endpoint_accepts_m1_contract_limit_and_echo_aliases
```

## Sync v2

Sync v2 is a metadata-first, domain-adapted sync substrate. Clients register a
device, enroll or join a dataset, push envelopes, pull envelopes by cursor and
domain, list or resolve conflicts, store opaque key-recovery metadata, and fetch
a restore manifest before hydrating a new device.

Core implementation:

- `tldw_Server_API/app/core/Sync_Contracts/models.py`: internal protocol records
  (`core/Sync/v2/models.py` is an alias of it).
- `tldw_Server_API/app/core/Sync/v2/store.py`: persistence facade over
  `DB_Management/Sync_DB.py`.
- `tldw_Server_API/app/core/Sync/v2/service.py`: protocol invariants,
  orchestration, restore manifests, conflict lifecycle, and key records.
- `tldw_Server_API/app/core/Sync/v2/domain_adapters/`: domain-specific
  validation and merge/conflict policy for notes, chat, workspaces,
  source-cache, and media compatibility.
- `tldw_Server_API/app/api/v1/schemas/sync_v2_models.py`: API contracts.
- `tldw_Server_API/app/api/v1/endpoints/sync.py`: legacy and v2 routes.

### Protocol Invariants

- Device IDs are scoped to the authenticated user and cannot be taken over by a
  different user.
- Approving a pending request activates its device once. A retry returns the
  original decision even if the device has since been paused or revoked.
  Revocation rejects outstanding requests for that device. To authorize it
  again, create a fresh request with a new idempotency key and approve it.
- Dataset IDs are scoped to the owning user for personal datasets.
- Pushes are idempotent by `(dataset_id, client_envelope_id)`. Reusing the same
  ID with different content is rejected.
- Envelopes must match the push dataset and device and must target an enrolled
  domain.
- Pulls support domain filters, cursors, page limits, and echo suppression.
- Private `client_private_v1` envelopes may include only routing-safe clear
  metadata. Private title/body/content values must be encrypted client-side.
- Restore manifests are metadata-only and must not include payload ciphertext,
  wrapped key blobs, or private plaintext.
- Conflict records remain visible until the client resolves or dismisses them.
- Resumable uploads accept one verified chunk per upload ID and index. Equal
  retries return the same receipt. Conflicting content returns HTTP 409.
  The session's missing indexes determine which bytes still need uploading.
  If a commit fails after file publication, the next accepted write can
  reclaim that unrecorded slot. Cancellation and expiry cleanup also remove it.

### Restore Flow

1. Client registers a device with supported domains.
2. Client enrolls a personal or workspace dataset.
3. Client pushes encrypted domain envelopes.
4. Client optionally stores a key-recovery bundle. The server stores only opaque
   wrapped key metadata and never receives the user-held recovery secret.
5. A new device registers and calls `GET /api/v1/sync/restore-manifest`.
6. The manifest returns datasets, domains, approximate counts, byte estimates,
   attachment availability, size classes, device metadata, unresolved conflict
   counts, encryption policy, and key-recovery readiness.
7. The client selects dataset/domain IDs and calls `GET /api/v1/sync/pull`.
8. The client decrypts envelopes locally and applies them through local domain
   adapters, preserving conflicts for review.

### Conflict Policy

Sync v2 does not silently overwrite divergent private content. Domain adapters
accept safe independent changes, reject malformed envelopes, or create durable
conflict records. A client resolves a conflict with:

- `accept_local`
- `accept_remote`
- `merge`
- `dismiss`

When a merge supplies a resolution envelope, the service validates and stores
that envelope before marking the conflict resolved.

### Operational Limits

`SyncV2Settings` controls batch size, pull page size, payload bytes, attachment
bytes, attachment feature support, and restore-manifest scan limits. Check
`GET /api/v1/sync/capabilities` before attempting an attachment upload.

## Compatibility with older media servers

Applications using an older server that still implements the media protocol
can import `ClientSyncEngine` from `tldw_Server_API.app.core.Sync.Sync_Client`.
Provide a local SQLite media database, a unique client ID, the legacy server
URL and a separate state file for each client.

`run_sync_cycle()` reads the local `sync_log` after `last_local_log_id_sent`,
pushes changes to `/send`, then pulls from `/get` after
`last_server_log_id_processed`. The engine applies a remote batch in a
transaction and saves its progress markers in the state file. Keep that file
separate from v2 cursors.

The compatibility tests in `tldw_Server_API/tests/MediaDB2/test_sync_client.py`
cover the importable engine. The neighboring `test_sync_endpoint_errors.py`
checks the current server's HTTP 410 responses, and `test_sync_client_demo.py`
checks both retired launch modes.
