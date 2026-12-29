# VN_Assets

VN_Assets manages visual novel asset packs, asset-slot state, generated asset jobs, storage cleanup, prompt previews, manifests, and portability import/export. It is the core asset layer used by the VN APIs and by VN play/script setup flows that need ready character, background, and style assets.

## Start Here

- `service.py` is the primary asset-pack service.
- `models.py` defines asset-pack, slot, item, and readiness models.
- `jobs.py` and `worker.py` enqueue and process asset generation jobs.
- `storage.py` handles generated asset storage helpers.
- `portability/` contains export, import, preview, conflict, archive, and fingerprint helpers.
- Related API surface: `app/api/v1/endpoints/vn_assets.py`.
- Related tests: `tests/VN_Assets/`.

## Responsibilities

- Create, read, update, and delete visual novel asset packs and slots.
- Expand starter asset matrices and derive readiness/state for asset packs.
- Build generation prompt previews and enqueue idempotent asset generation jobs.
- Persist generated files safely and clean up blocked or unused generated assets.
- Build asset manifests for runtime consumers.
- Export, preview, and import portable asset-pack archives with conflict detection.
  Each preview shares one ordered list of visible pack IDs between conflict reporting
  and the update plan. Titles match after Unicode lowercasing and whitespace collapse.
  The import rechecks the selected target against current data before applying updates.
  Pack metadata requires SQLite ChaChaNotes even when AuthNZ runs on PostgreSQL.
- Coordinate concurrency controls for backend asset generation.

## Module Map

- `service.py` - asset-pack service layer.
- `models.py` - domain models for packs, slots, items, readiness, and generation state.
- `jobs.py` and `worker.py` - generation job payloads, enqueue logic, and worker execution.
- `storage.py` - generated-file storage and path helpers.
- `manifest.py` - runtime manifest builder.
- `matrix.py` - starter matrix expansion.
- `state.py` - readiness and slot-status derivation.
- `prompts.py` - prompt preview generation.
- `cleanup_blockers.py`, `concurrency.py`, and `constants.py` - cleanup, locking, and shared constants.
- `portability/` - portable archive export/import/preview implementation.

## How It Connects

- `app/api/v1/endpoints/vn_assets.py` exposes asset-pack, generation, manifest, and portability routes.
- `app/core/VN_Assets/vn_asset_schemas.py` defines the request and response models; `app/api/v1/schemas/vn_asset_schemas.py` re-exports them.
- `app/core/DB_Management/VNAssetPacks_DB.py` stores asset-pack state.
- `app/services/vn_asset_jobs_worker.py` runs queued asset generation work.
- `app/core/VN_Play/` and `app/core/VN_Scripts/` use VN asset readiness and manifests for runtime setup.
- `app/core/Image_Generation/` and generated-file storage helpers supply provider output and file persistence.

## Lazy depth generation

Approving a background schedules only visible depth slots that depend on its slot. An approved companion covers its own parent item. A queued, enqueued or processing batch covers the selected slots, or the full pack when the selection is absent or null. The repository checks these conditions together and returns candidate IDs in slot order. Implicit jobs use the same admission and queue paths as explicit generation without building a pack-wide status response.

## Interrupted storage operations

Retry an upload or confirmed cleanup with the same key, payload and owner. The receipt returns a retryable 409 during the two-minute lease, then allows one retry to take over. Each metadata checkpoint renews the lease. Completed requests replay the original response. Different payloads still conflict.

Uploads record their item ID in the transaction that reserves capacity. Reusing that item lets the storage service recover an existing registration by source reference. Attachment and the response commit together. An interruption during registration retains the reservation for a matching retry. Pre-upgrade pending uploads have no trusted item reference and cannot be taken over automatically.

For a sprite cutout, resend the original image with the same `sprite_cutout` flag. For a depth upload, resend the same `parent_item_id`. Both options are part of the request identity. A retry after registration reuses the reserved draft, including its crop and alpha metadata or its approved background link. The reviewer must still approve that draft.

Cleanup keeps its original selection and tracks confirmed effects separately from the public history. Check the returned failed step before scheduling any further work. An uncertain deletion is never retried automatically. Generation and portability keep their own receipt rules.

## Extension Points

- For a new asset slot or readiness rule, update `models.py`, `state.py`, `manifest.py`, schemas, and state-machine tests.
- For generation behavior, inspect `jobs.py`, `worker.py`, `prompts.py`, and generation-job tests.
- For storage cleanup changes, update `storage.py`, `cleanup_blockers.py`, and `tests/VN_Assets/test_storage_cleanup.py`.
- Preview and commit each verify the current archive independently. Within each pass,
  the checksum table and item records share digests keyed by canonical ZIP member name.
  Commit uses the validated metadata and reads the asset again only to supply storage.
  The upload digest belongs to multipart idempotency and cannot replace worker validation.
- For archive compatibility, update the relevant `portability/` helpers and portability tests together.

## Testing

- `tests/VN_Assets/test_vn_assets_api.py`
- `tests/VN_Assets/test_vn_asset_packs_db.py`
- `tests/VN_Assets/test_generation_jobs.py`
- `tests/VN_Assets/test_matrix_expansion.py`
- `tests/VN_Assets/test_state_machine.py`
- `tests/VN_Assets/test_manifest_builder.py`
- `tests/VN_Assets/test_prompt_preview.py`
- `tests/VN_Assets/test_storage_cleanup.py`
- `tests/VN_Assets/test_backend_concurrency.py`
- `tests/VN_Assets/test_portability_*.py`

## Generation and upload recovery

The Jobs worker waits asynchronously for local image backend capacity while checking
the batch and its lease. A busy backend consumes no failure or retry budget.
Direct variant callers can retry `vn_asset_backend_busy` after capacity returns.

An upload reserves a hidden item before registering its file. If storage succeeds
and attachment fails, repeat the same multipart request and idempotency key after
HTTP 503. The retry uses the same item and storage registration. A changed payload
with that key conflicts. Direct service retries without a key reuse only unfinished
uploads with matching pack, slot, variant, content and MIME type.

A generation retry recovers the registration from the reserved variant. Cancellation
or final failure releases the unpublished file and charge only after confirming its
owner, source and lack of other references.

## Gotchas

- Asset generation is asynchronous and idempotency-sensitive; keep job payload and idempotency key behavior stable.
- Generated asset files and database rows must stay in sync, especially during cleanup and portability import.
- Portability archives need validation and conflict handling before writing into a user's asset-pack database.
