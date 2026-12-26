# Sync v2 API

Sync v2 is the canonical client sync API for Chatbook and future clients. It
uses the existing `/api/v1/sync` route family. The older media-only
`/send` and `/get` endpoints now return HTTP 410 Gone.

## Endpoints

| Method | Path | Purpose |
| --- | --- | --- |
| `GET` | `/api/v1/sync/capabilities` | Discover protocol version, domains, encryption policies, limits, and feature flags. |
| `POST` | `/api/v1/sync/devices/register` | Register or refresh a client device. |
| `POST` | `/api/v1/sync/datasets/enroll` | Create or join a personal or workspace dataset. |
| `GET` | `/api/v1/sync/restore-manifest` | Preview metadata-only sync inventory before restore. |
| `POST` | `/api/v1/sync/push` | Push a batch of client envelopes. |
| `GET` | `/api/v1/sync/pull` | Pull envelopes after a cursor with optional domain filters. |
| `GET` | `/api/v1/sync/conflicts` | List unresolved, resolved, or dismissed conflicts for a dataset. |
| `POST` | `/api/v1/sync/conflicts/{conflict_id}/resolve` | Resolve or dismiss a conflict, optionally with a resolution envelope. |
| `GET` | `/api/v1/sync/keys/recovery-bundle` | Retrieve stored opaque key-recovery bundles for an accessible dataset. |
| `POST` | `/api/v1/sync/keys/recovery-bundle` | Store opaque key-recovery metadata for encrypted datasets. |
| `POST` | `/api/v1/sync/attachments` | Store or deduplicate a small client-encrypted attachment payload for an accessible dataset. |

## Envelope Shape

Each envelope is scoped by `dataset_id`, `domain`, `entity_id`, operation, and
adapter version. It may include:

- `routing_metadata`: server-readable identity and routing hints.
- `payload_clear`: only safe metadata for private datasets.
- `payload_ciphertext`: client-encrypted private payload.
- `payload_hash` and `payload_size_bytes`: integrity and accounting metadata.
- `dependencies`, `base_version`, and `entity_version`: lineage hints used by
  adapters for conflict detection.

For `client_private_v1`, clear payload fields are allowlisted. Note titles,
bodies, chat content, source-cache text, wrapped keys, and similar private
values must not appear in `payload_clear`, restore manifests, error details, or
logs.

### `notes.note` contract

The `GET /api/v1/sync/capabilities` response advertises the versioned payload
contract in `domain_schemas.notes.note`. A version-1 `server_trusted_v1` upsert
uses exactly these fields:

- required strings: `title`, `content`
- optional nullable strings: `conversation_id`, `message_id`

The server preserves accepted title and Markdown content exactly. It rejects
unknown fields and values beyond the advertised limits rather than trimming,
escaping, or truncating them. A tombstone remains the `tombstone` operation.

Restore is an `upsert` with the full canonical payload and
`routing_metadata.restore_intent: true`. Its base cursor, object revision, and
object hash must identify the current tombstone head. Ordinary upserts against
deleted notes, stale restores, and restore requests against active notes become
whole-object conflicts. Replaying the same accepted restore envelope is
idempotent.

## Restore Manifest

`GET /api/v1/sync/restore-manifest` accepts repeated `dataset_id` and `domain`
query parameters. It returns:

- dataset ID, scope, workspace ID, encryption policy, and selected domains
- approximate per-domain envelope counts
- per-domain byte estimates
- attachment availability counts and size-class summaries
- unresolved conflict counts
- key-recovery readiness
- registered devices and last-seen metadata
- applied filters

The manifest is safe to show before a user unlocks local keys. For private
datasets, dataset metadata is redacted and no payload ciphertext or wrapped key
blob is included.

## Restore Pull

After previewing the manifest, a client pulls selected domains:

```text
GET /api/v1/sync/pull?dataset_id=dataset-1&device_id=device-b&cursor=0&domain=notes&domain=chat
```

The response contains encrypted envelopes. The server does not decrypt them.
The client decrypts locally, applies through domain-specific local adapters, and
keeps conflicts visible until resolved.

## Key Recovery Bundles

`POST /api/v1/sync/keys/recovery-bundle` stores client-generated wrapped dataset
keys. The server stores the wrapped key blob and KDF metadata as opaque material
and returns only non-secret storage metadata from the write response.

`GET /api/v1/sync/keys/recovery-bundle?dataset_id=...` returns active recovery
bundle records for a dataset the authenticated user can access. Optional
`device_id` and `key_purpose` query parameters narrow the result. This endpoint
is the only Sync v2 response that returns `wrapped_key_blob` and `kdf_metadata`;
restore manifests continue to expose only `key_recovery_available`.

## Attachment Uploads

`POST /api/v1/sync/attachments` stores small opaque attachment ciphertext for
later restore hydration. The server validates that the authenticated user owns
the dataset, that the requested domain is enrolled for that dataset, and that
the payload is within the advertised `max_attachment_bytes` capability.

The server limits the entire JSON request body to
`6 × max_attachment_bytes + 65,536` bytes, including metadata and whitespace.
This allows six bytes per JSON Unicode escape plus 64 KiB of envelope overhead.
The limit applies while streaming, even without a `Content-Length` header.
An oversized body returns HTTP 413 with `sync_attachment_too_large`.
Malformed JSON or invalid UTF-8 returns HTTP 422.

Set `size_bytes` and `payload_hash` from the UTF-8 bytes of the decoded
`payload_ciphertext` string. JSON escaping does not change the size or hash.
Both the attachment limit and any configured blob size limit still apply.
The endpoint accepts the `server_trusted_v1` policy (the default).
The response returns only storage metadata:

- `attachment_id`
- `dataset_id`
- `stored`, which is `false` for an idempotent duplicate upload
- `size_bytes`
- `payload_hash`

The route does not return `payload_ciphertext`, and validation/storage errors
use sanitized messages so malformed or oversized uploads do not echo ciphertext.
Restore manifests summarize persisted attachment availability and size classes
without exposing attachment payloads.

## Conflict Policy

### Listing pages

`GET /api/v1/sync/conflicts` returns at most 20 matching conflicts per request.
Use `limit` (1–20, default 20) and `offset` (non-negative, default 0), keeping
`dataset_id`, `status`, and `domain` filters unchanged while paging. Results
are ordered by creation time, then conflict ID. Advance the offset by the number
returned until a short or empty page is received; a 20-item response is not a
complete inventory. Offset paging is not a snapshot: resolving conflicts while
filtering by status can shift later pages, so fetch before resolving or restart
at offset 0 after mutations.

A page containing Personal Context conflicts requires `device_id` and a valid
`personal_context_activation_epoch` / `personal_context_continuity_token` pair.
Proof verification covers the selected page before any conflict is returned.
Such responses wrap the list in `conflicts` alongside `dataset_id` and the
verified `personal_context_exchange`; pages without Personal Context entries
retain the bare-list response, including empty pages.

### Resolution

Domain adapters decide whether an incoming envelope is accepted, rejected, or
converted into a durable conflict. Sync v2 currently has adapters for notes,
chat, workspaces, source cache, and media compatibility.

Conflict resolution actions are:

- `accept_local`
- `accept_remote`
- `merge`
- `dismiss`

When a resolution envelope is supplied, the server validates that it targets the
same dataset, domain, and entity before storing it and marking the conflict
resolved.

## Legacy `/send` And `/get`

`POST /api/v1/sync/send` and `GET /api/v1/sync/get` return HTTP 410 with
`error_code=sync_legacy_endpoint_replaced`. The `replacement` field points to
`/api/v1/sync/push` or `/api/v1/sync/pull`, respectively. Register a device,
enroll a dataset and use v2 envelopes and cursors. Legacy JSON and change IDs
are incompatible with those routes.

The runnable `Sync_Client.py` demo has been retired. Its importable
`ClientSyncEngine` remains available for older servers. See the
[Sync v2 trial](../../tldw_Server_API/app/core/Sync/README.md#moving-from-the-old-demo-to-sync-v2)
for a single-device walkthrough.

## Known Limits

- Attachment upload persistence is limited to small client-encrypted payloads
  within `max_attachment_bytes`.
- Large binary media replication remains out of V1 scope.
- Embeddings and vector stores are treated as rebuildable or reference data in
  V1.
- `client_private_v1` recovery only works if the user configured and retained a
  recovery secret capable of unwrapping the stored recovery bundle.

### Research workspace sources

The compatibility flag `research_workspace_sources_v1` advertises a separate personal-library exchange under `/api/v1/sync/research-workspace-sources`. It uses the owned-workspace epoch and the enrolled device's workspace and Media libraries. After readiness and enablement, use the conditional item, scan and ancestry operations as for owned workspaces. Each record contains ordered association and Media UUID pairs plus an implicit (null) or explicit selection. If a target cannot resolve, the whole workspace list waits. Unlinking leaves the underlying Media intact. Server source edits operate on the original owned workspace and remain visible through its existing shares. [Ownership and representation](../ADR/160-owned-workspace-sync.md)

The native Research editor reads `source_revision` from the workspace and sends it as `expected_revision` when changing the layout or selection. A stale revision returns HTTP 409. The editor's workspace and source routes also accept `X-TLDW-Expected-User-ID`. A mismatch with the authenticated account returns HTTP 412 before applying the edit.

### Research workspace Chat

The `research_workspace_chat_v1` flag advertises a separate owner selection at `/api/v1/sync/research-workspace-chat`. Enable owned workspaces first. Use the same authenticated personal dataset, device and workspace epoch for readiness, enable, scan, ancestry and conditional writes. A thread is addressed by its exchange UUID under `/items/`. The body carries its original conversation ID and the portable ID of the acknowledged parent workspace. Preserve message IDs, timestamps and reply edges. An installation may write an existing thread only against a head it has observed. Replay the same mutation and body after a lost reply.

SQLite 97 and PostgreSQL 103 store per-device receipts and observed heads in the native Chat database. The owner checks the original workspace, account and conversation incarnation. The user may own shared workspaces. Incoming shares, global Chat, grants and assistant startup configuration remain outside the exchange. Each record is capped at 4 MiB and 4,096 messages. Incomplete turns and unsupported attachments, tools or sidecars hold that thread. Deleted messages carry no content. A deleted thread carries no title, state or messages. [Contract](../../tldw_Server_API/app/core/Sync_Contracts/research_chat.py) · [Native owner](../../tldw_Server_API/app/core/DB_Management/research_chat_exchange.py)

#### Files, recorded calls and citations

SQLite 98 and PostgreSQL 104 support the additional device selection `research_workspace_chat_details_v2` at `/api/v1/sync/research-workspace-chat-details`. Enable Research workspace Chat first. Use the same readiness, enable, scan, ancestry and conditional item operations with the details prefix. Both versions share a conversation history and device observations. Text retains its v1 shape. V2 messages can include `attachments`, `tools` and `citations`. A text-only scan holds a rich thread and a text-only write cannot replace it.

* Send each original to `POST /upload` before the conditional write. Include the dataset, device, owner epoch, portable workspace ID, original conversation and message IDs, zero-based position and chunk index, descriptor, mutation ID, expected head and base64 data. Split at 256 KiB, including one empty chunk for an empty regular file. Retry with the identical mutation. A successful commit clears its staging. Abandoned chunks expire in 24 hours and are pruned on upload. Staging is limited to 8,192 chunks and 64 MiB per owner, subject to remaining configured blob quota.
* Use `POST /download` with the same scope, parent IDs, position, index and observed current head to fetch base64 data. Check each size and SHA-256. The ordered descriptors bind the workspace, conversation, message, slot and digest. The limit is 16 files per message, 5 MiB per image and 32 MiB of originals per conversation.
* Recorded tool calls carry function names, arguments and matched results, either inline or in linked tool messages. No tool runs during sync. Workspace citation snapshots in `workspace_rag_sources_v1` map through acknowledged source associations and Media UUIDs. Sync Media and workspace sources before Chat, then sync Quick Notes. Unknown, unresolved and incomplete history holds the whole thread. Original files, message metadata and the conditional receipt commit together.

[Decision](../ADR/160-owned-workspace-sync.md) · [Chunk owner](../../tldw_Server_API/app/core/DB_Management/research_chat_files.py) · [Scope and integrity tests](../../tldw_Server_API/tests/Sync/test_research_chat_details.py)

### Research Studio artifacts

SQLite 99 and PostgreSQL 105 support `research_workspace_studio_v1` at `/api/v1/sync/research-workspace-studio`. Use the same authenticated personal dataset, device and owner epoch as owned workspaces. The separate **GET /readiness** and **POST /enable** calls check parent enrollment. **POST /scan** pages completed outputs in owned workspaces, including ones the owner shares. **POST /ancestry** checks the observed device history. **PUT /items/{id}** requires a fresh mutation UUID and the observed head for an edit. A retry must repeat the original intent.

* A version 1 record contains `workspace_id`, `deleted` and `artifact`. The workspace and item use portable UUIDs. A live artifact includes its type, title, rendered content, content type, optional preview and summary, source references, metadata and structured data. The total encoded record is limited to 4 MiB.
* The supported types are `summary`, `report`, `compare_sources`, `flashcards` and `quiz`. Source references pair the accepted association and Media UUID. Coverage, question source IDs and ordered Media references resolve against that workspace. Malformed, incomplete, unsupported and unresolved outputs are held individually.
* The ordinary workspace artifact API remains the product owner. A successful write and its retry receipt commit with the native artifact version. Returning a reviewed version to draft on the home is required before editing it through sync. Local generation settings, Study handles, sharing, review decisions, prior versions and export references stay at their owner.
* Removal carries `deleted=true` and `artifact=null`. A device removal archives the server output with `workspaceClient.removedFromStudio`. Native deletion retires its identity even if a new output reuses the native ID. Sync never publishes a deck, enrols a learner or invokes a model.

[Decision](../ADR/160-owned-workspace-sync.md) · [Contract](../../tldw_Server_API/app/core/Sync_Contracts/research_studio.py) · [Exchange](../../tldw_Server_API/app/core/DB_Management/research_studio_exchange.py)

### Saved Studio versions and restore

SQLite 101 and PostgreSQL 107 add [owner-private Studio history](../ADR/165-studio-artifact-history.md) for completed summaries, reports, source comparisons, flashcards, quizzes, audio and video overviews, generated images, PDF and PPTX. Editable JSON presentations keep their embedded slide history. Existing cards begin with the first eligible saved output. Private audit logs stay local.

[ADR-166](../ADR/166-studio-text-history.md) extends the same Studio artifact selection to saved `mindmap`, `timeline` and `data_table` cards. Preserve chronological text as saved. Optional `data.mermaid` carries diagram source. Optional `data.table` carries text `headers` and equally wide `rows` of text cells. Version previews show these as literal text. Specialist Data Tables projects, exports and jobs stay independent.

* Open **Studio → Saved outputs → Version history** on an owned draft. **GET** `/api/v1/workspaces/{workspace_id}/artifacts/{artifact_id}/studio-history?version={revision}` returns `workspace_id`, `artifact_id`, `version` and passive native `versions` in oldest-first order including the current draft. Each file version shows its descriptor.
* **POST** `/api/v1/workspaces/{workspace_id}/artifacts/{artifact_id}/studio-history/{number}/restore?version={revision}` takes a one-based earlier version and returns the saved card. Pin both requests to the native draft revision. A stale revision returns 409. Restore keeps later versions, source associations, structured items and verified originals. An identical state adds no version. Publishing handles, study progress and generation jobs stay local.
* A live sync record can include a nonempty `history` array of prior artifacts in chronological order. Its current `artifact` follows those versions. Validate the same type, passive fields and acknowledged source and Media pairs throughout. The whole record must fit 4 MiB with at most 4,096 prior versions. Tombstones omit history. Review selects the entire timeline.
* Under Studio file consent, send one descriptor for a single original or `{"originals":[...]}` as the upload descriptor for multiple originals. Order by first digest occurrence starting with the current artifact, then oldest to newest prior versions. Split each original independently into 512 KiB chunks and continue numbering across originals. Download uses the same order and the observed head. Distinct bytes must fit 256 MiB in total and 128 MiB per original. A missing or invalid part prevents publication. Retries must match the same manifest and bytes. The native save, verified history and receipt commit together.

### Research Studio files

SQLite 100 and PostgreSQL 106 add `research_workspace_studio_files_v2` at `/api/v1/sync/research-workspace-studio-files`. First enroll owned workspaces and Studio artifacts on the same device. Use **GET /readiness** and **POST /enable** for the additional consent. The file route supports the same scan, ancestry and conditional item endpoints as Studio. Its scan includes both text and extended outputs. The original route excludes file records and file removals.

* Version 2 carries one completed `audio_overview`, `video_overview`, `slides` or `infographic` artifact with a `file` manifest containing `display_name`, `mime_type`, `size_bytes` and lowercase `sha256`. A removal has a null artifact. Files are limited to 128 MiB. Structured deck JSON has a 4 MiB limit excluding inline base64 media. The complete encoded deck must fit the 128 MiB file limit.
* Use **POST /upload** with the device, dataset and epoch, portable `workspace_id`, `id`, `mutation_id`, `expected_head`, `descriptor`, zero-based `index` and `data_base64`. Send 512 KiB chunks except the final remainder. Repeat the same intent on retry. **PUT /items/{id}** verifies the complete original before committing the new native artifact and receipt. **POST /download** takes the same scope, workspace and item, the observed `head` and `index`, and returns `data_base64`. Verify the full digest before installation.
* The native owner can **PUT** the raw original at `/api/v1/workspaces/{workspace_id}/artifacts/{artifact_id}/file?version=…&filename=…` for a completed draft and **GET** the current file with `?version=…`. Each replacement advances the native version. These endpoints enforce owner access. The Studio web client can download synchronized originals. File sync does not grant access to another user's storage.
* The originating owner resolves stored TTS audio, output-library video or images, and exact versions of structured slide decks. Slides export as portable JSON. Unsupported references, unavailable originals, redactions and unmapped sources are held. A saved file never triggers a generation job.

A saved JSON presentation can include [linked slide media](../ADR/162-studio-linked-presentations.md). The originating server resolves versioned slide images and narration in the owner’s output library and accepts inline slide images. It replaces private IDs with `sha256:<lowercase hex>` references. The top-level `assets` object maps each distinct reference to `mime` and `data_b64`. Omit it for a plain presentation.

Each slide can carry up to ten ordered `metadata.images` entries with `asset_ref`, optional `alt`, `width` and `height`, and a single `metadata.studio.audio` with `asset_ref` and optional `duration_ms`. The studio object can preserve `timing_mode`, `manual_duration_ms` and `transition`. PNG, JPEG, WebP and GIF images can use up to 5 MiB each. Narration accepts the audio overview formats up to 50 MiB. The [deck validator](../../tldw_Server_API/app/core/Sync_Contracts/research_studio_deck.py) checks all links and original bytes as one revision. Missing, mismatched or unused media fails validation. The Studio viewer verifies the saved file and media before preview. Replacing it updates the saved workspace artifact and leaves the source Slides project alone.

#### Editable workspace presentations

The [workspace project](../ADR/163-editable-studio-presentations.md) uses the same Studio file selection and JSON representation. In the web workspace use **Studio → Saved outputs → New presentation** or choose **Edit presentation** on a saved structured draft. Choose **Save presentation** after editing slides, notes, images or narration.

* To create, choose a fresh lowercase UUID v4 for the artifact. Send the complete JSON bytes as `application/octet-stream` to **PUT** `/api/v1/workspaces/{workspace_id}/artifacts/{artifact_id}/file?version=0&filename=Presentation.json`. The nonblank deck title (up to 1024 characters) becomes the initial card label. The owner commits the draft, manifest and bytes together at version 1. Version zero cannot replace an existing artifact.
* Open a current draft with **GET** on the file path with its positive workspace artifact version. A generated card yields its pinned structured Slides version. Save the edited deck with **PUT** using the same positive version and a JSON filename. The workspace retains its card identity, independent label and associated sources. The first edit detaches the card from the specialist export. Earlier verification results do not apply to new slide text.
* Check the returned workspace, artifact, version, length and digest before replacing the open copy. A stale write returns 409. If the reply was lost, check the current version and descriptor before retrying. Competing synced edits require a whole-project review. The separate Slides original, its versions and other cards remain unchanged.

#### Presentation history and restore

Open **Edit presentation → Version history** to preview a saved version. Choose **Restore version** to save it on the same workspace draft. This keeps the intervening versions. The project title, slides, notes, order, timing and media travel together. The card label, attached sources and independent Slides record keep their current values.

[ADR-164](../ADR/164-studio-presentation-history.md) extends the JSON file. The first available version is 1. `history.versions` contains prior title, optional description and theme, and slides in oldest-first order. The top-level deck is the current version. The current `assets` map contains only its referenced originals. Earlier slides resolve against both that map and `history.assets`, which holds only historical originals absent from the current map. No nested histories, missing media, duplicate digests across maps, unused originals or consecutive identical versions are allowed. Both maps are optional when empty.

* **GET** with the current **card** revision returns the full project. Each saved **deck** has its own position in the list. These numbers can differ after card metadata edits or sync.
* **PUT** an edited or restored deck using the opened card revision. Send the selected deck with only its current media and the owner adds history, or include the exact extended history for a byte-identical receipt. A changed deck appends the previous snapshot once. Replacing or forging earlier snapshots fails. After a plain save, fetch the returned revision for the complete bytes.
* Restore can recover versions saved between syncs. A stale request returns 409. A project exceeding 4 MiB of structure or 128 MiB total fails without trimming prior versions. Keep PDF and PPTX files on separate cards.
* Studio file sync exchanges the entire project including removed text and unlinked media. Conflict review selects a complete history. Ordinary web downloads include only current slides and their linked media.

[Decision](../ADR/161-research-studio-files.md) · [Supported formats and limits](../../tldw_Server_API/app/core/Sync_Contracts/research_studio_files.py) · [Native reads](../../tldw_Server_API/app/core/DB_Management/research_studio_native.py)

### Research workspace Quick Notes

The compatibility flag `research_workspace_quick_notes_v1` advertises the separately selected exchange at `/api/v1/sync/research-workspace-quick-notes`. Enable the personal database Notes and owned workspace selections first. The conditional workspace record carries canonical Notes identities, ordinary tags and admitted source and message references. Notes sync carries titles and bodies. Unresolved references hold the workspace list together.

Native PostgreSQL requires a product role that can verify the Notes purge dependency inventory. A role with an incomplete inventory reports this feature unavailable and cannot scan. The external ledger must also be available.

A canonical Notes save may append up to 20 distinct native message IDs in `research_workspace_message_ids`. The link response includes `message_ids` and the workspace search result exposes `workspace_message_ids`. The native workspace Notes API represents these IDs as URL-safe base64 `research-message-id:` keywords. They belong to the selected workspace link. During exchange, an unverified, deleted or foreign message holds the link set until resolved. Sync Research workspace Chat before Quick Notes.

The native Notes editor can send `research_workspace_id` and `research_workspace_tags` when saving a canonical Note. When updating an existing association, supply the observed `expected_workspace_link_version`. The workspace reader returns the original integer row ID, canonical Note ID and current version. Use `DELETE /api/v1/workspaces/{workspace_id}/notes/{note_id}/versions/{expected_version}` when the workspace capability `versioned_quick_note_unlink` is true. A changed version returns HTTP 409. Removing the link preserves the canonical Note and its other links. Confirmed Notes purge retires all projections and checks the external deletion ledger during recovery. [Ownership decision](../ADR/160-owned-workspace-sync.md)
