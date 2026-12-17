# Sync v2 M2 API Contract

Date: 2026-08-13
Status: Implemented
Scope: Server-connected Chatbook personal sync with blob restore completeness

## Overview

Sync v2 M2 extends the M1 personal dataset contract. It keeps the same envelope
domains and adds server-held blob transfer for `attachment.ref` records plus
restore completeness reporting.

Chatbook can still run as a standalone local application and never connect to a
tldw_server instance. M2 applies only when an authenticated user chooses to use
tldw_server as a sync peer or dumb front-end backend.

All endpoints are authenticated and scoped to the current user:

```text
/api/v1/sync
```

M2 continues to store:

- the append-only Sync v2 envelope log for restore and audit;
- accepted materialized Notes/Chat state for dumb-front-end mode;
- committed blob metadata and bytes for uploaded `attachment.ref` payloads.

## Capabilities

M2 servers advertise blob transfer and quota fields through the existing
capabilities response:

```json
{
  "protocol_version": "sync-v2-m2",
  "domains": [
    "notes.note",
    "chat.conversation",
    "chat.message",
    "attachment.ref"
  ],
  "blob_transfer": {
    "supported": true,
    "resumable_upload": true,
    "resumable_download": true,
    "chunk_checksums": true,
    "full_checksum": "sha256",
    "storage_backend": "local_fs"
  },
  "quota": {
    "max_blob_bytes": 104857600,
    "max_chunk_bytes": 4194304,
    "max_active_uploads": 8,
    "user_blob_quota_bytes": 10737418240,
    "reserved_blob_bytes": 0,
    "used_blob_bytes": 0
  }
}
```

If `blob_transfer.supported` is false, clients must treat the server as M1 for
binary content and may still restore `attachment.ref` metadata.

Canonical Notes attachment writes require all of the following at once:

- `SYNC_V2_ENABLE_BLOB_TRANSFER=true`;
- `SYNC_V2_ENABLE_NOTES_ATTACHMENT_SYNC=true`;
- server-trusted encryption ready for the dataset;
- `attachment.ref` enrolled; and
- dataset metadata `notes_attachment_v2.state` equal to `ready`.

The Notes-specific rollout gate defaults off. When an initialized dataset later
loses write readiness, canonical metadata remains readable, while content and
mutations fail closed with stable, sanitized error codes. The server does not
fall back to legacy filename files after canonical authority exists.

Production deployments keep M2 blob transfer disabled unless explicitly enabled.
The server factory reads these environment variables:

| Variable | Default | Description |
| --- | --- | --- |
| `SYNC_V2_ENABLE_BLOB_TRANSFER` | `false` | Enables blob upload/download capabilities when truthy (`1`, `true`, `yes`, `on`). |
| `SYNC_V2_BLOB_STORE_PATH` | shared user DB root `_sync_v2_blobs` | Local filesystem root for committed blobs and staged upload chunks. |
| `SYNC_V2_MAX_BLOB_BYTES` | `max_attachment_bytes` | Optional maximum logical blob size. |
| `SYNC_V2_MAX_CHUNK_BYTES` | `4194304` | Maximum raw upload/download chunk size. |
| `SYNC_V2_MAX_ACTIVE_BLOB_UPLOADS` | `8` | Maximum active upload sessions counted by quota. |
| `SYNC_V2_BLOB_UPLOAD_SESSION_TTL_SECONDS` | `86400` | How long an unfinished upload session holds an active-upload slot and its reserved quota. |
| `SYNC_V2_USER_BLOB_QUOTA_BYTES` | unset | Optional per-user blob quota. |

## Upload Flow

The primary M2 upload path is resumable:

1. `POST /api/v1/sync/blob-uploads`
2. `PUT /api/v1/sync/blob-uploads/{upload_id}/chunks/{chunk_index}`
3. `GET /api/v1/sync/blob-uploads/{upload_id}`
4. `POST /api/v1/sync/blob-uploads/{upload_id}/complete`
5. `DELETE /api/v1/sync/blob-uploads/{upload_id}`

Upload creation requires the dataset, parent domain/object, attachment ID,
content type, size, full `sha256:<hex>` payload hash, chunk size, and chunk count.
Set `chunk_size` between 1 and `max_chunk_bytes` and `chunk_count` to
`ceil(size_bytes / chunk_size)`, up to 65,536. Where empty product files
are supported, send one zero-byte chunk. A successful chunk PUT returns
the remaining indexes in ascending order. GET returns both uploaded
and missing indexes in that order.

Both `device_id` and `idempotency_key` are optional. A supplied device must be
registered to the uploader. Retrying the same key for the same uploader, dataset,
and device (including an omitted device) returns the original upload ID and
current session state, even at full quota. Changing the content or upload
metadata under that key returns HTTP 409.

Chunk upload requires `dataset_id`, `offset_bytes`, and a per-chunk
`sha256:<hex>` hash. Completion succeeds only after all chunks and the full
logical blob verify. A chunk sent after the upload deadline returns HTTP 410
with `sync_blob_upload_expired`. Start a new upload session to send the bytes.

`POST /api/v1/sync/attachments` remains a small-blob convenience wrapper around
the same blob commit path. It is not a separate storage model.

Quota accounting is DB-backed:

- session creation reserves pending bytes;
- cancellation or expiry releases reservations: a session past its `expires_at`
  stops counting immediately, and the retention pass (`apply_blob_gc`) marks it
  `expired` and removes its staged chunks (ADR-048);
- completion moves bytes from reserved to committed usage;
- dedupe by dataset and full payload hash must not double-charge committed
  blobs.

The user byte limit covers the uploader’s active reservations and available
blobs across all datasets. Both inline attachments and resumable uploads count
toward it and respect the maximum blob size. Reusing available content already
charged to that uploader in the same dataset consumes no additional bytes.
Completing a resumable upload applies to its upload ID and returns the same
blob on retry after staged chunks have been removed.

### Canonical Notes attachment APIs

All canonical routes require `dataset_id`, stable UUIDv4 note/attachment IDs,
and owner authorization:

| Method and path | Contract |
| --- | --- |
| `GET /api/v1/notes/{note_id}/attachments/canonical` | Keyset page with `state_filter=live|tombstoned|all`, an opaque cursor of at most 512 visible-ASCII bytes, and `limit` 1–200 (default 50). |
| `POST /api/v1/notes/{note_id}/attachments/from-upload` | Body `{"upload_id":"..."}`; binds one completed upload whose trusted create/replace intent exactly matches the note and attachment. |
| `GET /api/v1/notes/{note_id}/attachments/by-id/{attachment_id}` | Returns strict canonical metadata and the strong ETag. |
| `PATCH /api/v1/notes/{note_id}/attachments/by-id/{attachment_id}` | Rename-only body `{"file_name":"..."}`. |
| `DELETE /api/v1/notes/{note_id}/attachments/by-id/{attachment_id}` | Tombstones with optional body `{"reason":"..."}` (maximum 256 characters). |
| `POST /api/v1/notes/{note_id}/attachments/by-id/{attachment_id}/restore` | Restores with the same optional reason schema. |

Every mutation requires a visible-ASCII `Idempotency-Key` of at most 128 bytes.
Rename, replace, delete, and restore also require the exact strong
`If-Match: "att-<uuid>-v<revision>-<object-hash-hex>"` validator. Stale bases
return a stable conflict without mutation; exact replays return the prior
result; reuse of a key with different content is rejected. Unknown request
fields are forbidden.

## Download Flow

Clients restore uploaded blobs through:

1. `GET /api/v1/sync/attachments/{attachment_id}/manifest?dataset_id=...`
2. `GET /api/v1/sync/attachments/{attachment_id}?dataset_id=...`

The manifest reports attachment ID, blob ID, size, content type, full hash,
availability, and each chunk’s offset, size, hash and download URL. The
optional `chunk_size` query parameter defaults to `max_chunk_bytes`. Choose
a positive size up to that maximum yielding at most 65,536 chunks. For
example, a 1 MiB file needs chunks of at least 16 bytes. An empty file
returns no chunks. Range downloads can still use `offset` and `size`.

Each worker can reuse the last 16 verified layouts across requests. File
replacement or changes to size, modification time or change time require
fresh verification. Access checks and URL generation run on every request.

Canonical Notes content is also available at
`GET /api/v1/notes/{note_id}/attachments/by-id/{attachment_id}/content`.
It supports one RFC 7233 byte range at a time:

- bounded (`bytes=2-5`), suffix (`bytes=-3`), and open-ended (`bytes=7-`)
  satisfiable requests return `206`, exact `Content-Range` and
  `Content-Length`, plus `Accept-Ranges: bytes`;
- an unsatisfied range returns `416` and `Content-Range: bytes */<size>`;
- multiple or malformed ranges return `400`;
- a mismatched `If-Range` returns the complete `200` representation; and
- a matching `If-None-Match` returns `304` before range processing.

Reads stream only from an owner-authorized, exact revision binding to an
available blob. Missing or mismatched bindings return a sanitized not-found or
not-ready response and never expose storage keys or filesystem paths.

All blob reads are scoped by authenticated user and dataset ownership.

## Restore Completeness

`POST /api/v1/sync/restore/preview` returns a profile-level `restore_status`
with per-domain and per-blob detail:

- `metadata_ready`: selected metadata can be restored, but required blobs are
  missing or intentionally skipped through `metadata_only`.
- `blocked_by_conflicts`: selected Note or Chat conversation metadata conflicts
  with local inventory and needs explicit user handling.
- `blob_incomplete`: metadata is safe, but required selected blobs are not all
  available or locally verified.
- `content_complete`: selected metadata and required selected blobs are
  available from the server.
- `verified_complete`: the client reports selected blobs are locally verified.

`selected_object_ids`, `selected_attachment_ids`, `metadata_only`,
`local_inventory`, and `attachment_availability` let clients preview first-time
restore, partial restore, and restore into an existing profile.

Restore preview uses server-derived blob object state when M2 blob transfer is
enabled. Client-authored `attachment.ref.availability` is not enough to mark a
blob as server-available.

For version-2 attachments, a restore plan includes the owning `notes.note`
before its `attachment.ref`. Selecting an attachment without its required note
dependency fails closed instead of returning an incomplete plan. Completeness
is derived from exact immutable revision bindings: `content_complete` requires
server bytes for every selected ref, while `verified_complete` additionally
requires the restoring client to report exact local verification.

## Notes Attachment Bootstrap And Storage Namespace

An existing dataset moves through `not_started`, `initializing`, `ready`, or
`failed` attachment bootstrap state. The resumable bootstrap inventories both
live and soft-deleted Notes and legacy files, imports each verified source
through the normal blob path, appends canonical version-2 refs, verifies counts,
and only then publishes `ready`. A crash resumes from an opaque hash cursor;
failed verification records a safe error code and keeps writes closed.

Bootstrap diagnostics are read-only and bounded: source candidate counts stop
at 1,000 and are marked as a lower bound when capped; cleanup samples default to
none and are capped at 100. Samples expose only source-key hashes, stable
attachment IDs, and blocker codes—not legacy paths or filenames. Legacy source
files remain rollback evidence and are never automatically removed.

While attachment Sync is inactive, ordinary Notes uploads stage their bytes in
the note directory. The filesystem must support hard links within that directory.
Each completed upload gets its own filename and URL, even when two workers receive
the same name. Clients should use the returned URL. For example, a second
`report.tar.gz` can become `report-1.tar.gz`. An uploaded `report.meta.json`
becomes `report.meta-1.json` so readers can distinguish it from a metadata
sidecar. Notes, Web Clipper and legacy Sync bootstrap keep the original URL
or source identity for an older `report.meta.json` when it has its own sidecar
and there is no adjacent `report`. On a case-sensitive filesystem, a distinct
`report.META.json` can also keep its URL alongside `report.meta.json`. If a
file could be both the base attachment’s sidecar and an older attachment,
readers keep the ambiguous file private. Deleting the base attachment
returns HTTP 409 and leaves all three files intact. Web Clipper skips a write
to an ambiguous slot with a warning. It also returns a warning for new slot
names ending in `.meta.json`. Existing identifiable Clipper slots keep their
original URLs on retry.

Every dataset receives an opaque physical storage namespace. New blobs are
written and verified inside that namespace. A legacy global-digest blob is
relocated lazily under descriptor-anchored, no-follow filesystem checks; the
source is retained, targets are never overwritten, partial/corrupt targets fail
closed, and the database storage key changes only after exact size and digest
verification. This avoids cross-dataset unlink authority while preserving safe
retry after crashes.

## Key Recovery Readiness

M2 remains `server_trusted_v1` for trusted/self-hosted deployments. Normal
authentication unlocks restore in this mode, but restore readiness still reports
whether a dataset has an active recovery bundle.

Recovery bundle writes require:

- dataset ownership by the authenticated user;
- `key_purpose: "dataset_recovery"`;
- a registered `device_id` when supplied;
- non-empty wrapping/KDF metadata with `algorithm` or `wrapping_algorithm` plus
  `salt`;
- an active non-revoked `rotation_of_key_record_id` when a rotation pointer is
  supplied.

Restore preview emits `sync_key_recovery_missing` when a selected dataset has no
active recovery bundle. Manifest and preview readiness exclude revoked records.
HTTP validation errors and logs must not expose wrapped key material or
wrapping/KDF secrets.

## Deferred To M3

M2 intentionally defers:

- client-only encrypted datasets;
- passphrase unlock;
- device-key unlock;
- full key-rotation workflows;
- workspace/shared-dataset key rules;
- background/scheduled sync;
- cloud object-store backends;
- retention release and physical blob garbage collection; those are documented
  in the implemented M3 retention contract.


### Saved personal Chat originals

The `chat_message_attachments_v2` compatibility flag and writable `chat.message` version 2 require enabled M2 byte transfer, server-trusted personal Chat and a configured `SYNC_V2_PULL_TOKEN_SIGNING_SECRET`. Existing devices add version 2 with `PATCH /api/v1/sync/devices/{device_id}`. The Chat frontier returns a freshly signed all-zero `initial_pull_cursor` for its negotiated streams. Save each subsequent token after applying its page. A client limited to version 1 receives HTTP 409 with `chat_attachment_upgrade_required` when the selected library contains binary messages.

An attachment-bearing append sets both schema and adapter version to 2. Its ordinary message payload includes an ordered `attachments` array of `attachment_id`, nullable `display_name`, `mime_type`, `size_bytes` and lowercase hexadecimal `sha256`. Each UUID is UUIDv5 in the URL namespace over compact UTF-8 JSON `[dataset_id,"chat.message",message_id,zero_based_position,sha256]`. Upload under domain `chat.message`, the exact message object ID, the attachment ID, declared MIME and `sha256:<digest>`. An empty ordinary file has one empty upload chunk and zero download chunks. The message limit is 16 files and 32 MiB combined, with a 5 MiB maximum per image. The configured M2 limits also apply.

The saved Chat API accepts `attachments` on `POST /api/v1/chats/{chat_id}/messages`. Each element supplies `mime_type`, optional `display_name` and `data_base64`. The standard history response includes ordered file descriptors. Request `include_images=true` to render the stored images as data URLs. Fetch original bytes with authenticated `GET /api/v1/chats/{chat_id}/messages/{message_id}/attachments/{position}`. Plain turns retain version 1. Native fork and document-workspace ownership follow their existing capture rules.

Upload and download manifests support up to 65,536 chunks. Use a larger chunk size for larger files.

In the WebUI, open a saved personal Chat and choose **Attach original files**. Pick the files and choose **Save originals to Chat**. The saved turn displays each original as a download, and renders its images inline. The existing document processing and retrieval options remain available for model input.
