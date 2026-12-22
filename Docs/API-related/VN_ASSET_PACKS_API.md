# VN Asset Packs API

VN Asset Packs provide offline visual-novel asset planning, image generation, upload, review, and approved-only manifest export. V1 is a workbench for creating and reviewing assets; it does not include VN playback.

Canonical base path: `/api/v1/vn/vn-assets`

The previous top-level `/api/v1/vn-assets` path is not part of the VN platform API contract.

## Authentication And Ownership

All endpoints require the normal tldw_server API authentication:

- Single-user mode: `X-API-KEY: <key>`
- Multi-user mode: `Authorization: Bearer <jwt>`

Pack metadata is owned by the authenticated user and stored in that user's `ChaChaNotes.db`, beside character cards and world-book data. Image bytes are stored through AuthNZ generated-file storage with `source_feature=vn_assets`; API responses expose `generated_file_id` and VN item metadata, not raw storage paths.

Clients that captured an account for a request can send `X-TLDW-Expected-User-ID`. The server returns `412` if the current authenticated user differs from that ID.

## Limits

- A pack may contain up to 300 item records.
- A slot may request up to 6 variants. Each slot creation, variant edit or starter matrix must keep the pack within 300 planned outputs. Lazy slots with zero variants use no capacity. Concurrent edits compete for the remaining capacity. The server rejects an excess request with HTTP 400 and `vn_asset_pack_item_limit_exceeded` without applying any part of it.
- Pack lists and details report `planned_output_count` as the sum of visible slot variants. Staged import slots reserve capacity while remaining hidden until publication. Untrusted imports follow the same planning limit. If a job exceeds it, the import fails with `import_failed` and the message `vn_asset_pack_item_limit_exceeded`. A trusted restore can preserve a larger historical plan. The separate generation limit still applies.
- V1 supports one `primary_character_id` per pack.
- Generated variants start as `draft` and must be approved before they appear in the runtime manifest.

## Two-character scenes

Leave the guest field empty to keep the existing v1 pack and manifest. For two
actors, enter a second character ID in the workbench or send this pack creation
body with two different characters from the authenticated user's library.

```json
{
  "title": "Orbital library",
  "primary_character_id": 42,
  "cast": {"lead": 42, "guest": 73},
  "apply_starter_matrix": true
}
```

The lead stays on the left and the guest on the right. Membership is fixed at
creation. The starter matrix shares the backgrounds and opening CG. Each actor
gets a required standing neutral sprite and optional happy and concerned
expressions. For a custom pose, create a sprite slot with a unique key and
labels such as `{"member_key":"guest","emotion":"happy","pose":"wave"}`.
The prompt preview and accepted generation recipe use the guest's character
card. Subsequent edits to that card do not rewrite a queued prompt.

The approved `vn_asset_manifest.v2` adds `member_keys` and `missing_required`.
Check readiness before starting play. Missing entries identify the actor and
slot. Each sprite has a `member_key` and `stage_position`. A scripted
`show_sprite` can use the exact slot key `sprite.guest.happy`. Model turns can
send `{"asset_type":"sprite","member_key":"guest","labels":{"emotion":"happy","pose":"standing"}}`.
A request with neither member nor slot cannot select a cast sprite. An
unavailable expression leaves the last pose in place. Restoring a scene uses
the members recorded in the snapshot.

### Moving a cast to another installation

The export route selects `tldw.vnpack.v2` for two-character packs. Leave `include_character_payload` off. The archive records the lead and guest keys, their source IDs and the slots for each actor. Transfer or create the two character cards separately on the destination. Single-character backups continue to use v1.

In the workbench, preview the backup and enter the destination IDs for the lead and guest. The restore always creates a new pack. For the API, send a request like this to `POST /import/commit` after preview completes.

```json
{
  "preview_id": 27,
  "target_mode": "create_new",
  "trust_mode": "untrusted_import",
  "character_action": "link_existing_character",
  "target_character_id": 501,
  "target_guest_character_id": 502,
  "idempotency_key": "restore-pair-27"
}
```

The two local cards must exist and be distinct. The server never guesses matches from names or source IDs. Repeat an interrupted request with the same mapping and key. Imported bytes require review under untrusted import. A backup can contain incomplete coverage, so check readiness after restoring. Updating an existing cast pack is unsupported for both archive versions.

## Idempotency

Side-effecting VN asset commands that create work or delete/upload files support durable idempotency. A repeated request with the same key and same payload returns the original response. Reusing the same key with a different payload returns `409` with a stable VN error detail object whose `code` is `idempotency_key_conflict`.

Use these keys:

- JSON `idempotency_key`: `/packs/{pack_id}/generate`, `/packs/{pack_id}/slots/{slot_id}/retry`, `/packs/{pack_id}/items/{item_id}/regenerate`, `/packs/{pack_id}/cleanup` when `dry_run=false`.
- Multipart form `idempotency_key`: `/packs/{pack_id}/items/upload`.
- JSON `idempotency_key`: `/packs/{pack_id}/export` and `/import/commit`.
- Multipart form `idempotency_key`: `/import/previews`.

The older `request_id` field remains a compatibility alias for export/import portability requests, but new clients should send `idempotency_key`.

Dry-run cleanup requests are intentionally not persisted as idempotent mutations.

## Portability in the workbench

In **VN asset packs**, open **Portability** to export the selected pack, validate a `.tldw-vnpack` archive, or restore a validated preview. The panel shows the job's progress and enables **Download export** when the backup is ready. **Open imported pack** opens the restored pack once the import journal records completion.

Each browser tab saves the most recent portability requests for the verified server and account through reloads. If a start response is lost, recover the request to reuse its original idempotency key and options. For an unconfirmed upload, choose the same archive again.

If a new-pack import fails its storage quota check before any attempt starts writing data, free space or have an administrator raise the quota, then use **Retry import**. Retries from copies of the same failed job share an idempotency key. For other import failures, review the pack and job details before starting another restore.

Use **Remove staged archive** after validation or restore finishes to free the server's staging copy before uploading a replacement. The server blocks removal during an active restore and returns `vn_status: deleted` once the staged copy is removed.

## Interrupted imports

Redelivery of an interrupted import reuses its journal and staged pack and item IDs. The importer stages hidden items and records their IDs before registering images. It publishes their review state and completes the journal together after the images are attached. The Storage API protects staged files from deletion until publication or restore cleanup. An update keeps the target's existing assets and preferred variants.

The status API reports `import_interrupted` when a terminal job still has staged assets. Job redelivery can resume the restore. To abandon it, call `POST /portability/imports/{import_id}/cleanup` as the owner. Cleanup removes the journal's staged items, registrations and bytes and can resume after another interruption. Earlier imports with incomplete ownership records may require manual recovery.

Cleanup reports which staged items, slots and generated files it removed. If storage refuses a removal, cleanup stays in `discarding` so it can resume. A failed new pack import releases the name of its unused character for a retry and soft-deletes the card. Existing linked characters, edited cards and cards adopted by other records remain available.

The preview's `expires_at` timestamp is the deadline for starting a new restore. An already accepted restore can resume while its archive remains staged. Cleanup of the related interrupted restore and subsequent uploads for the same owner remove eligible expired archives. Replaying an accepted commit request returns its original receipt after preview expiry.

## Endpoint Summary

| Method | Path | Purpose |
| --- | --- | --- |
| `GET` | `/starter-matrices` | List built-in matrix templates. |
| `POST` | `/packs` | Create a pack. |
| `GET` | `/operations` | Inspect queue health, registered storage and cleanup receipts as an administrator. |
| `GET` | `/packs` | List the current user's packs. |
| `GET` | `/packs/{pack_id}` | Get one pack. |
| `PATCH` | `/packs/{pack_id}` | Update pack metadata. |
| `DELETE` | `/packs/{pack_id}` | Soft-delete pack metadata only. |
| `POST` | `/packs/{pack_id}/cleanup` | Preview or execute generated-file cleanup. |
| `GET` | `/packs/{pack_id}/cleanup/history` | Read confirmed cleanup attempts for an owned pack. |
| `GET` | `/storage/orphans` | Inspect the current owner's VN item, registration, or file storage for discrepancies. |
| `POST` | `/packs/{pack_id}/export` | Start a pack export job. |
| `GET` | `/portability/exports/{job_id}` | Read export status. |
| `GET` | `/portability/exports/{job_id}/download` | Download a completed export archive. |
| `POST` | `/portability/exports/{job_id}/cancel` | Cancel an export job. |
| `POST` | `/import/previews` | Upload an import archive and start preview validation. |
| `GET` | `/import/previews/{preview_id}` | Read import preview status and proposed plan. |
| `POST` | `/import/previews/{preview_id}/cancel` | Cancel import preview validation. |
| `DELETE` | `/import/previews/{preview_id}` | Remove the staged archive when validation and restore are inactive. |
| `POST` | `/import/commit` | Start an import commit job from a completed preview. |
| `GET` | `/portability/imports/{job_id}` | Read import commit status. |
| `POST` | `/portability/imports/{job_id}/cancel` | Cancel an import commit job. |
| `POST` | `/portability/imports/{import_id}/cleanup` | Discard staged assets from a failed, cancelled, or quarantined restore owned by the authenticated user. |
| `POST` | `/packs/{pack_id}/matrix/apply` | Expand a starter matrix into slots. |
| `GET` | `/packs/{pack_id}/slots` | List slots. |
| `POST` | `/packs/{pack_id}/slots` | Create a custom slot. |
| `PATCH` | `/packs/{pack_id}/slots/{slot_id}` | Update a slot. |
| `DELETE` | `/packs/{pack_id}/slots/{slot_id}` | Delete a slot, if it has no dependents. |
| `GET` | `/packs/{pack_id}/items` | List generated or uploaded item variants. |
| `PATCH` | `/packs/{pack_id}/items/{item_id}/review` | Set item review status and optional preferred flag. |
| `GET` | `/packs/{pack_id}/items/{item_id}/content` | Stream item image content. |
| `GET` | `/packs/{pack_id}/items/{item_id}/preview` | Stream item image preview content. |
| `POST` | `/packs/{pack_id}/items/bulk-review` | Apply one review status to many items. |
| `POST` | `/packs/{pack_id}/items/upload` | Upload an image for a slot. |
| `POST` | `/packs/{pack_id}/items/{item_id}/preferred` | Mark one item preferred for its slot. |
| `GET` | `/packs/{pack_id}/manifest` | Get the approved-only runtime manifest (v1 or v2). |
| `GET` | `/packs/{pack_id}/readiness` | Check runtime readiness. |
| `POST` | `/packs/{pack_id}/prompt-preview` | Preview assembled prompt text and truncation diagnostics. |
| `POST` | `/packs/{pack_id}/generate` | Enqueue a parent generation batch job. |
| `GET` | `/packs/{pack_id}/generation` | Read latest generation batch status. |
| `GET` | `/packs/{pack_id}/generation/preflight` | Inspect local generation configuration and advisory pack storage. |
| `POST` | `/packs/{pack_id}/generation/cancel` | Request cancellation for active generation. |
| `POST` | `/packs/{pack_id}/slots/{slot_id}/retry` | Retry generation for one slot. |
| `POST` | `/packs/{pack_id}/items/{item_id}/regenerate` | Regenerate one item variant. |

## Restoring Pack Relationships

Import preview checks slot dependencies and background-to-depth links before an import writes pack data. A v1 archive can list a dependent before its parent. Duplicate source IDs, missing references and circular slot dependencies prevent import.

A trusted restore translates each depth companion's parent to the destination background. When updating a pack, it can reconnect an already matched depth image whose parent is missing. A conflicting local parent blocks the update. Untrusted imports preserve the review state and links of matched assets and apply the usual review rules to new items.

## Pack Setup

Create a pack:

```bash
curl -X POST "http://127.0.0.1:8000/api/v1/vn/vn-assets/packs" \
  -H "X-API-KEY: $SINGLE_USER_API_KEY" \
  -H "Content-Type: application/json" \
  -d '{
    "title": "Orbital Library",
    "primary_character_id": 42,
    "content_rating": "general",
    "scenario_notes": "Quiet after-hours archive scene.",
    "style_prompt": "cinematic VN sprites, clean linework",
    "negative_prompt": "low quality, distorted hands",
    "default_backend": "stable_diffusion_cpp",
    "default_dimensions": { "width": 768, "height": 1024, "format": "png" },
    "apply_starter_matrix": false
  }'
```

Minimal response:

```json
{
  "id": 1,
  "owner_user_id": 1,
  "title": "Orbital Library",
  "primary_character_id": 42,
  "status": "draft",
  "content_rating": "general",
  "source_world_book_ids": [],
  "planned_output_count": 0,
  "version": 1,
  "deleted": false
}
```

Apply the built-in starter matrix:

```bash
curl -X POST "http://127.0.0.1:8000/api/v1/vn/vn-assets/packs/1/matrix/apply" \
  -H "X-API-KEY: $SINGLE_USER_API_KEY" \
  -H "Content-Type: application/json" \
  -d '{
    "matrix_key": "starter",
    "overrides": { "variant_count": 3 }
  }'
```

Each returned slot contains its `asset_type`, `slot_key`, labels, prompt templates, dimensions, backend/model overrides, review requirement, runtime requirement, and derived status.

## Prompt Preview

Use prompt preview before generation to inspect the assembled prompt without starting a job:

```bash
curl -X POST "http://127.0.0.1:8000/api/v1/vn/vn-assets/packs/1/prompt-preview" \
  -H "X-API-KEY: $SINGLE_USER_API_KEY" \
  -H "Content-Type: application/json" \
  -d '{
    "slot_id": 10,
    "variant_index": 0,
    "budgets": { "character": 1200, "world_book": 800 }
  }'
```

Response:

```json
{
  "prompt": "character and scene prompt text",
  "negative_prompt": "low quality",
  "omitted_source_counts": { "world_book": 2 },
  "token_estimates": { "total": 512 },
  "warnings": ["world_book_truncated"]
}
```

Do not log full prompt previews in production logs; world-book and scenario content may contain private user data.

## Generation Lifecycle

Before queuing work, `GET /packs/{pack_id}/generation/preflight` reports the
effective backend/model for each slot. Backend selection uses the slot override,
then pack default, then configured server backend. Model selection uses the slot
override, then pack default, then the adapter's environment/configured/built-in
default, using the same resolver as generation. Backends without a determinable
public model identifier return `null`; local model file paths are not exposed.
Each slot reports `configured`,
`missing_configuration`, `unavailable`, or `unknown`, with guidance when needed.
This read requires pack ownership and creates no jobs.
The workbench shows the response's `storage` fields beside the generation controls.
`registered_bytes` counts live generated-file registrations attributed to items in
the selected pack. `approved_bytes` is the subset referenced by an approved item.
Each registration counts once. The totals use registered file sizes and exclude
orphaned bytes and files owned outside this pack.

`estimated_output_bytes` uses four bytes per pixel and the configured variant
counts for an all-slot start. Slot dimensions take precedence over pack defaults.
`unknown_output_count` counts variants whose dimensions are absent or outside
the local image-generation limits. The byte estimate covers the known dimensions.
Provider output dimensions and image encoding can change the actual size.

The Storage quota service compares a complete, non-empty estimate with available
quota. The response returns `null` for `estimate_fits_quota` when the comparison is
unavailable. The generation worker enforces quota against actual output bytes.

The named `vn_assets.preflight` policy applies the standard per-user rate class
(120 requests/minute, burst 240 per API process); stricter user or role limits still apply.
Rate-limited responses use HTTP 429 with `Retry-After`.

The response has `scope: "api_process_configuration"` and
`worker_health: "unknown"`. `local_workers_enabled` only reports the two local
worker flags, not liveness. Separate workers may have different settings.
These checks neither contact a provider nor prove credentials, GPU availability
or worker health; they are advisory and do not block generation on another host.

### Generation requests and recovery

Before sending Start or a slot Retry, the WebUI saves the request target, body and
idempotency key in the tab's session storage, scoped to the verified server API
base and account. If the response is lost, reload in the same tab and select
**Recover pending request** after the WebUI verifies the account. The saved
command waits for this action. Recovery sends the original body and key, including
the original source batch for a slot Retry. Until the request is resolved, the
WebUI holds Start, Retry and Cancel for that pack.

Active generation progress refreshes automatically. Use **Refresh generation
status** to recheck status and preflight. Older key-only receipts can still
replay when pack details load or when you use Refresh. The explicit recovery
button applies to commands saved with their full request. The monitor displays
preflight warnings under **Generation configuration** and gives recovery
guidance beside each failed slot. If the browser session or its storage is
lost, check the pack's generation status before submitting a new request. See
the [pending command recovery design](https://github.com/rmusser01/tldw_server/blob/dev/Docs/Design/VN_PENDING_COMMAND_RECOVERY.md)
for storage errors and recovery details.

Supply `slot_ids` and `variant_count` at the top level of the Start request.
Either key inside `options` returns HTTP 422. Other options are accepted.

Start, Retry, and direct uploads share the pack item limit. Each accepted
variant occupies one place before its worker starts. A completed image keeps
one place. Cancellation and terminal failure release unused places. A request
that would exceed the limit returns HTTP 400. Replaying an accepted request
with its idempotency key reuses the existing reservation.

For historical batches that lack a saved recipe, the first safe fanout records
slot IDs and counts using the persisted controls, recorded totals, owned slots,
and any existing child jobs. It pins the queue for remaining children so
concurrent or restarted parents share Jobs idempotency. Existing children
remain on their original queues. Later fanout reuses those pairs. Conflicting
evidence stops dispatch. Edits made before this first recovery can be
indistinguishable when they preserve the recorded totals and no child job
identifies the original slot. After a partial enqueue, a recoverable legacy
batch retains places for dispatched work and reacquires the rest before replay.

Start generation:

```bash
curl -X POST "http://127.0.0.1:8000/api/v1/vn/vn-assets/packs/1/generate" \
  -H "X-API-KEY: $SINGLE_USER_API_KEY" \
  -H "Content-Type: application/json" \
  -d '{
    "slot_ids": [10, 11],
    "variant_count": 2,
    "idempotency_key": "generate-pack-1",
    "options": { "priority": "normal" }
  }'
```

Generation creates one parent fanout job (`vn_asset_enqueue_batch`) in the `vn_assets` domain. The parent job creates idempotent variant jobs (`vn_asset_generate_variant`) gradually, so API callers do not enqueue hundreds of child jobs directly.

For older batches with recipe version 0, redelivery of a completed variant returns
its original item and file IDs. Each batch, slot and variant index contributes at
most one terminal outcome. Cancellation prevents in-flight work from publishing.
For output published before these receipts existed, recovery requires one stored
item matching the batch, slot, variant and original job. Ambiguous matches fail
with `vn_asset_legacy_variant_ambiguous`. Historical aggregate counts are
preserved, and rise only when confirmed distinct successes exceed the stored total.
Pending V0 renders add an opaque `vn_render:` tag to their generated-file registration.
If workers overlap or restart, the stored tag identifies the prompt, model and
dimensions of the registered image. Recovery leaves those fields unknown when
a registration has no matching tag. The tag contains no Jobs lease credentials.

At acceptance, the per-user VN database freezes each selected slot's rendered
prompt (including character and enabled world-book context), negative prompt,
labels, dimensions, format, parameters, seeds, requested backend/model, and
variant count. If a configured world book cannot be read, acceptance fails; it
does not silently generate an incomplete prompt. The first worker to fan out a
batch stores the effective backend and public model selector once, before
creating child jobs. Later fanout attempts use the stored choice. A transient
fanout failure can replay the same batch and reuse deterministic child keys;
terminal variant-failed or completed batches are not reopened. Provider
credentials remain execution-time configuration and are not stored in the
recipe. For an implicit
local model, the execution record stores a configured-path digest and CLI mode,
not the path itself. A changed path or mode fails with
`vn_asset_local_model_changed`; restore the original configuration to Retry or
Start generation to use the new configuration. The referenced file's contents
are not copied or pinned.

If fanout confirms that every selected slot has zero variants, the accepted
batch completes without child jobs. Empty batches do not block later lazy-depth
generation, and replay does not reopen them.

For batches with a stored V1 recipe, the worker reuses a durable completed or
failed outcome when Jobs redelivers a variant, without counting it twice. A
valid deletion receipt preserves a deliberate removal. If the file was
registered before the interruption, the worker can attach it and finish without
calling the provider again. An interruption before any recoverable output was
recorded can require another provider call. This path uses the current job lease
and stored batch state to prevent late publication after cancellation. Historical
batches without a recipe lack the V1 outcome ledger and registered-file recovery.

Status response:

```json
{
  "batch_id": 7,
  "source_batch_id": null,
  "recipe_available": true,
  "selected_slot_ids": [10, 11],
  "failed_slot_batch_ids": {},
  "failed_slot_recipe_available": {},
  "job_batch_id": "vn_assets:user:1:pack:1:batch:7",
  "status": "queued",
  "total_slots": 2,
  "total_variants": 4,
  "planned_count": 4,
  "enqueued_count": 0,
  "completed_count": 0,
  "failed_count": 0,
  "cancelled_count": 0,
  "enqueue_error": null
}
```

Poll `GET /packs/{pack_id}/generation` for status. Use `POST /packs/{pack_id}/generation/cancel` to request cancellation.

For V1 batches, cancellation immediately prevents further variant publication. Jobs workers settle outstanding deliveries as cancelled after checking or reclaiming interrupted storage. Queued cancelled variants skip image generation. An in-flight provider call can return before Jobs records the cancellation.

`POST /packs/{pack_id}/slots/{slot_id}/retry` replays the selected failed
batch's accepted recipe for that slot. Send its `batch_id` as `source_batch_id`
along with a fresh idempotency key. If omitted, the server selects the newest
recorded failed batch for that slot for older clients. The returned status has
a new `batch_id` and the original `source_batch_id`. The WebUI uses
`failed_slot_batch_ids` and `failed_slot_recipe_available` from generation
status, so a later batch that merely selected the slot cannot replace its
failure source or hide an older source without a recipe. A different variant count, slot
selection, or recipe-affecting option is rejected. A failed batch
with resumable fanout work still queued or processing returns
`409 vn_asset_retry_source_active`; wait for the original jobs to finish and
refresh generation status before Retry. This preserves automatic recovery and
does not cancel sibling work. An old failed batch
without a recipe cannot be faithfully retried: the API returns
`409 vn_asset_recipe_unavailable`; Start generation uses current settings
instead. `POST /packs/{pack_id}/items/{item_id}/regenerate` also uses current
pack and slot settings. Neither action guarantees byte-identical output from a
nondeterministic provider or a mutable local model file.

## Review And Manifest

In the WebUI review board, open a variant's **Preview** to inspect its image. Use **Review status** to narrow the list, then select individual items or use **Select visible**. If a review request fails, the board shows the error beside the selected items so you can retry. Use the star on an approved item to make it the preferred variant for its slot.

Generated and uploaded items start as `draft`. Valid review statuses are `draft`, `approved`, `rejected`, and `hidden`.

Approve one item and make it preferred:

```bash
curl -X PATCH "http://127.0.0.1:8000/api/v1/vn/vn-assets/packs/1/items/101/review" \
  -H "X-API-KEY: $SINGLE_USER_API_KEY" \
  -H "Content-Type: application/json" \
  -d '{ "review_status": "approved", "preferred": true }'
```

Bulk review:

```bash
curl -X POST "http://127.0.0.1:8000/api/v1/vn/vn-assets/packs/1/items/bulk-review" \
  -H "X-API-KEY: $SINGLE_USER_API_KEY" \
  -H "Content-Type: application/json" \
  -d '{ "item_ids": [101, 102], "review_status": "approved" }'
```

Runtime readiness:

```json
{
  "ready": true,
  "status": "ready",
  "warnings": ["depth_unavailable"],
  "errors": []
}
```

Manifest export includes approved items only:

```json
{
  "schema_version": "vn_asset_manifest.v1",
  "pack_id": 1,
  "title": "Orbital Library",
  "primary_character_id": 42,
  "content_rating": "general",
  "assets": {
    "sprites": [
      {
        "slot_key": "sprite_neutral",
        "item_id": 101,
        "generated_file_id": 9001,
        "preferred": true
      }
    ]
  }
}
```

### Sprite cutouts and depth uploads

The review board offers **Create cutout** on sprite items. It saves a separate PNG draft for inspection. For an opaque sprite, use a flat background with matching corners. The processor removes only border-connected pixels within 24 levels of the top-left color in each RGB channel. A sprite with transparency keeps its existing alpha. The processor trims transparent margins, records the source rectangle in pixels as `crop_box` and sets `trim_status` to `processed`. Inspect fine details before approval. Complex backgrounds need an externally prepared transparent image.

On an approved background with a dependent depth slot, use **Upload depth** to attach a same-size map. White represents near objects and black represents distant ones. Review the map separately. If several maps are approved, mark the intended one preferred. Automatic depth generation pins the approved parent in the generation recipe. Explicit generation uses the sole approved background or a unique preferred one in the dependency slot. Without an unambiguous parent, generated drafts stay unattached and outside the runtime manifest. Prompted images remain experimental.

Both actions use multipart `POST /packs/{pack_id}/items/upload` with `slot_id`, `file`, `variant_index` and `idempotency_key`. Set `sprite_cutout=true` for a sprite or send `parent_item_id` for a depth slot. The parent must be an approved background from the same pack and match the slot dependency. Use a new key when changing either option. Processing accepts single-frame PNG, JPEG and WebP images up to 4,194,304 pixels for cutouts and 16,777,216 pixels for maps. The ordinary upload byte limit also applies.

Single and bulk approval validate each selected item's generated-file registration and check that its stored file is available. A bulk approval updates every selected item in one transaction. If a checked file reference changes before review is written, the API returns `409` with `vn_asset_approval_asset_changed` and the affected item ID. Refresh the item before retrying.

The manifest endpoint validates the approved assets it would return. Readiness checks the same file references and requires every required slot to have an asset in the manifest. A depth companion needs an approved background in the same pack. Any declared parent slot ID and key must match that background. Width and height must agree when both images record them. Older packs can still use an approved parent item link without slot dependencies or dimensions.

If a pair conflicts, the manifest keeps the background and omits the depth image and its link. A required depth slot without a usable companion blocks readiness. Optional depth can fall back to the flat background.

If a selected asset fails validation, approval and manifest requests return `409` with `vn_asset_runtime_integrity_failed`. Each entry in `detail.details.issues` includes an `item_id` and a code. Readiness reports the same codes as `code:item_id` in `errors`.

| Code | What to check |
| --- | --- |
| `vn_asset_registration_unavailable` | Restore or regenerate the item so it has a live generated-file registration for the same pack owner and item. |
| `vn_asset_content_not_found` | Restore the file under the owner's outputs directory or regenerate it. |
| `vn_asset_content_metadata_invalid` | Check the registered MIME type and image category. |
| `vn_asset_content_size_mismatch` | Restore the complete file or regenerate it. The file must be nonempty and match a positive registered size. |
| `policy_blocked` | Review the policy attached to the generated file. |

Runtime readiness is separate from portability backup. A backup can include an incomplete or draft pack. Use strict export when all archived files need to be present.

## Uploads And Content

Upload a manually prepared image into an existing slot:

```bash
curl -X POST "http://127.0.0.1:8000/api/v1/vn/vn-assets/packs/1/items/upload" \
  -H "X-API-KEY: $SINGLE_USER_API_KEY" \
  -F "slot_id=10" \
  -F "variant_index=0" \
  -F "idempotency_key=upload-slot-10-v0" \
  -F "file=@sprite_neutral.png;type=image/png"
```

The upload endpoint stores the bytes through generated-file storage and returns a draft item. Use `GET /packs/{pack_id}/items/{item_id}/content` or `GET /packs/{pack_id}/items/{item_id}/preview` to stream image bytes.

If you lose the upload response, retry with the same file, form fields and
idempotency key. An admitted upload can finish after the client disconnects.
The server returns the original draft on replay, or `409 idempotency_key_in_progress`
while the upload is still running.

Both streaming endpoints validate before serving bytes:

- the pack and item belong to the authenticated user;
- the generated-file row belongs to the same user;
- `source_feature` is `vn_assets`;
- `source_ref` is `vn_asset_item:{item_id}`;
- the generated file is not deleted;
- the stored media type is `image/png`, `image/jpeg`, or `image/webp`;
- optional `file_category`, when present, is `image`;
- policy metadata does not block the item.

Provenance, ownership, missing-file, path, and media-type failures return 404 to avoid leaking asset existence. Policy-blocked access returns 403 with stable VN error `code: "policy_blocked"`.

## Cleanup Safety

`DELETE /packs/{pack_id}` only soft-deletes metadata. It does not physically delete generated image files.

Use `POST /packs/{pack_id}/cleanup` for generated-file cleanup. The default request is a dry-run against rejected and hidden items:

```bash
curl -X POST "http://127.0.0.1:8000/api/v1/vn/vn-assets/packs/1/cleanup" \
  -H "X-API-KEY: $SINGLE_USER_API_KEY" \
  -H "Content-Type: application/json" \
  -d '{ "dry_run": true }'
```

Response:

```json
{
  "dry_run": true,
  "removed_item_ids": [],
  "removed_file_count": 0,
  "files_would_delete": 3,
  "files_deleted": 0,
  "skipped_file_ids": [],
  "blocked_count": 0,
  "cleanup_blocked": [],
  "reclaimed_bytes": 1536000,
  "candidate_item_ids": [12, 19, 24],
  "retention_deferred": false,
  "audit_id": null,
  "unregistered_file_ids": [],
  "unlinked_file_ids": [],
  "failed_step": null
}
```

To execute cleanup for rejected and hidden items:

```json
{
  "dry_run": false,
  "statuses": ["rejected", "hidden"],
  "idempotency_key": "cleanup-pack-1"
}
```

Approved-item cleanup requires both `include_approved: true` and explicit confirmation. The confirmation text/token is:

```text
DELETE APPROVED VN ASSETS
```

Example approved cleanup request:

```json
{
  "dry_run": false,
  "statuses": ["approved"],
  "include_approved": true,
  "confirmation_text": "DELETE APPROVED VN ASSETS",
  "idempotency_key": "cleanup-approved-pack-1"
}
```

Cleanup skips any generated file still referenced by another item. It also consults a pluggable cleanup blocker provider before deleting files; blocked files are added to `skipped_file_ids`, counted in `blocked_count`, and reported in `cleanup_blocked` with `item_id`, `file_id`, and blocker details.

### Cleanup results and history

A confirmed run returns an `audit_id`. `files_deleted` and `removed_file_count` count confirmed registration removals, and `unregistered_file_ids` lists those files. `reclaimed_bytes` adds the recorded sizes of the removed registrations. `unlinked_file_ids` lists files this run physically unlinked, and `removed_item_ids` lists pack items this run removed.

If a cleanup step fails, cleanup stops and returns HTTP `200` with the effects it confirmed and a `failed_step` containing `item_id`, `file_id`, and `stage`. The stage is `resolve_path`, `unregister`, `remove_item`, or `unlink`. Check `failed_step` before reporting that cleanup succeeded. The same request and key replay the recorded result without repeating any deletions.

Use `GET /packs/{pack_id}/cleanup/history` for the authenticated owner's history, including for soft-deleted packs. The response contains `entries` ordered newest first and a `next_before_id` cursor. Pass the cursor as `before_id` for the next page. `limit` defaults to 50 and accepts 1–100. Each entry includes the owner, pack, timestamps, effective filters, last recorded result, and status. The recorded selection keeps up to the first 300 item IDs. `item_ids_truncated` indicates omitted IDs.

- `completed` means the run reached its normal end, including any reported skips or blockers.
- `partial_failure` means the run stopped at the recorded `failed_step`.
- `in_progress` means the run may still be active or may have been interrupted. `selection` and `result` are null until the first checkpoint. If `active_file` is set, verify that file's final state before taking further action. Replaying the original key returns `409` with `idempotency_key_in_progress`.

Dry runs leave no history entry. Older completed receipts retain their recorded totals and may have no selection or per-file details. History omits confirmation strings, idempotency keys, storage paths, and internal errors.

### Retention preview

Send `{"retention_only": true}` to the same cleanup endpoint for an age-aware
dry run. After the last item update, rejected assets wait 30 days and hidden
assets wait 7 days. The creation time is used when the update time is absent.
Approved and draft assets, items with invalid dates, and existing references
remain protected. If generation, import, or export is active for the pack,
the response sets `retention_deferred`. Wait for the work to finish and retry.

The preview lists eligible `candidate_item_ids`. Existing manual cleanup
accepts explicit item IDs after review. A retention request with
`dry_run: false` returns `retention_preview_requires_dry_run`.

### Orphan detection

`GET /storage/orphans?source=registrations&limit=50` scans one page for the
authenticated owner. The source controls which discrepancy the report checks.

| Source | Findings |
| --- | --- |
| `items` | `missing_registration` flags a published item without a matching, owner-attributed VN registration. |
| `registrations` | `missing_bytes` flags a registration whose file is missing. `unreferenced_registration` flags a registration with bytes and no known VN item or runtime reference. |
| `files` | `unregistered_bytes` flags a managed VN image without an owned registration or VN item reference. |

The report uses a 24-hour settling period and defers while the owner has active
generation, import, or export work. The scan checks bound portability activity
against the owner's Jobs queue. Disk scans recognize the image writer's
filenames under the owner's VN outputs directory. Symbolic links, preview
archives, and unrecognized names are skipped. Owned registrations from any
feature, restorable trash, and retained pack references keep paths protected.

Continue with `offset=next_offset` until `next_offset` is `null`. A page with
zero findings can still have a next page. When `scan_deferred` is true, retry
the same page after active work settles. Findings describe storage at the time
of the scan. The report never removes files or metadata.

## Worker And Backend Configuration

The API runs file-backed SQLite pack reads and writes on worker threads.
Synchronous routes and the database phases of asynchronous routes share
the same worker limit. Each phase finishes its transactions and closes the
connection it opened before returning. Uploads and runtime checks still await generated-file
storage on the API event loop. When calling the repository directly, private
in-memory databases and active transactions stay on the caller's thread.

Enable workers with environment flags:

| Variable | Default | Purpose |
| --- | --- | --- |
| `VN_ASSET_JOBS_WORKER_ENABLED` | disabled | Starts the parent fanout worker. |
| `VN_ASSET_GENERATION_JOBS_WORKER_ENABLED` | disabled | Starts the variant generation worker. |
| `VN_ASSET_JOBS_QUEUE` | `default` | Queue for parent fanout jobs. |
| `VN_ASSET_GENERATION_JOBS_QUEUE` | `generation` | Queue for variant generation jobs. |
| `VN_ASSET_JOBS_WORKER_ID` | process-derived | Parent worker ID override. |
| `VN_ASSET_GENERATION_JOBS_WORKER_ID` | process-derived | Generation worker ID override. |
| `VN_ASSET_JOBS_LEASE_SECONDS` | `JOBS_LEASE_SECONDS` or `120` | Job lease duration. |
| `VN_ASSET_JOBS_RENEW_THRESHOLD_SECONDS` | `10` | Lease renewal threshold. |
| `VN_ASSET_JOBS_RENEW_JITTER_SECONDS` | `0` | Lease renewal jitter. |

Image generation uses the shared image-generation adapter registry. `default_backend` and `default_model` on the pack can be overridden per slot.

### Operator diagnostics

Open **Operations** in the VN asset workbench or call `GET /api/v1/vn/vn-assets/operations` as an administrator. Other users receive HTTP 403. Refresh to read the current snapshot.

- The local switch reflects both worker flags and route gates in the API process. Workers on another host must use the same Jobs database, domain and queue names. Workers record queue activity every 30 seconds, even while idle. With `JOBS_PG_SKIP_SCHEMA_INIT`, run the Jobs schema setup once after upgrading, or the panel cannot load and no activity is recorded. A queue is recent for 90 seconds, stale afterward and unknown before its first observation. Paused and draining controls take precedence. An observation cannot prove every replica or provider is healthy.
- Queued includes scheduled jobs. Active counts live, uncancelled processing leases. Failed includes quarantined jobs in the live Jobs table. For a growing queue, check pause and drain controls, worker observations and the latest failure hint before retrying. No raw provider errors or prompts are returned.
- Storage covers the signed-in administrator's own retained packs. File counts and bytes come from matching live registrations grouped by review state. They can differ from disk usage. The latest 20 cleanup receipts show blocked, deleted and reclaimed totals. Use the pack cleanup view to investigate partial failures.

### Worker concurrency

Backend concurrency is process-local and defaults to:

- Local/GPU image backends: `VN_ASSETS_LOCAL_BACKEND_CONCURRENCY=1`
- Remote image backends: `VN_ASSETS_REMOTE_BACKEND_CONCURRENCY=4`
- Per-backend override: `VN_ASSETS_BACKEND_CONCURRENCY_<BACKEND_NAME>`

With `VN_ASSETS_BACKEND_CONCURRENCY_STABLE_DIFFUSION_CPP=1`, models served by `stable_diffusion_cpp` and `stable-diffusion-cpp` share one permit inside a worker process. Two processes can still run two generations at once. Different backend names can also target the same GPU. Preflight reports the API process configuration once per local backend with planned output. Check the environment of separately deployed workers independently.

For a GPU that can run only one generation at a time, route all work for that device through one worker process and one backend with a limit of one, or enforce a shared device limit at the provider. A queue with multiple consumers alone does not serialize GPU access. For multiple GPUs, pin workers to separate devices. If generation reports `vn_asset_backend_busy`, check concurrent jobs for that backend before retrying.

### Deployment acceptance

The [generation jobs tests](https://github.com/rmusser01/tldw_server/blob/dev/tldw_Server_API/tests/VN_Assets/test_generation_jobs.py)
and [parent recovery tests](https://github.com/rmusser01/tldw_server/blob/dev/tldw_Server_API/tests/VN_Assets/test_parent_job_recovery.py)
exercise frozen recipes, duplicate delivery, partial fanout, cancellation and
interrupted output registration. The [Chromium recovery scenarios](https://github.com/rmusser01/tldw_server/blob/dev/apps/tldw-frontend/e2e/smoke/vn-assets.spec.ts)
exercise the workbench against mocked API responses. Run the following checks to
qualify a deployment with its real workers, databases and image provider.

1. Check preflight for an owned test pack with one slot. Confirm that the parent
   and variant workers consume their configured queues, share the intended Jobs
   database, and can read the owner's VN database and generated-file storage.
2. Start the small batch using the deployed provider and model. Confirm that one
   accepted batch reaches completion and its output can be opened. Exercise a
   lost acknowledgement in a test environment by dropping the response after
   the API has recorded the response. Reload the same tab, recover the saved
   request and check that the batch ID stays the same. For a failed slot with a
   stored recipe, confirm Retry returns a new batch with the expected source
   batch ID.
3. For a disposable V1 batch, interrupt the worker after the generated file is
   registered and before the variant is published. Let a replacement worker
   receive the job after lease expiry. Verify that it reuses the same file without
   another provider call, counts the variant once, and publishes one item. Check
   cancellation separately and verify that cancelled variants produce no late items.
4. For a GPU-backed model, run these checks on the worker host with the deployed
   GPU runtime and model, including the expected number of concurrent workers.
   Check Redis connectivity and service recovery where the deployment uses Redis.

## Known V1 Limitations

- Each pack has one primary character.
- Depth companions are experimental and not generated for every background by default.
- Sprite cutouts require a flat background or existing transparency.
- Realtime image generation is out of scope for V1; generation is Jobs-backed and offline-first.
