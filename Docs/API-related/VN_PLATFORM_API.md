# VN Platform API

This document covers cross-cutting VN platform endpoints under `/api/v1/vn`.

## Capabilities

`GET /api/v1/vn/vn-capabilities` returns a route-aware discovery payload for custom frontends. Clients should use it before enabling optional VN modules instead of assuming every planned route is installed.

Important fields:

- `resources`: canonical VN namespace paths.
- `enabled_modules`: booleans derived from registered FastAPI routes.
- `features`: route-derived feature flags such as `asset_generation`, `scripted_story`, `story_start`, and `tts_jobs`.
- `limits`: pack, slot, choice, and runtime timeout bounds.
- `visible_policy_profiles` and `visible_generation_profiles` list all enabled global profiles, including the seeded defaults. Refresh discovery after an administrator adds, renames, or disables a profile. These public summaries expose only `id`, `name`, and `visible` (`true`).
- `route_migration`: the canonical `/api/v1/vn/vn-*` namespace and legacy paths it supersedes.

Example:

```json
{
  "schema_version": "vn_capabilities.v1",
  "base_path": "/api/v1/vn",
  "resources": {
    "assets": "/api/v1/vn/vn-assets",
    "scripts": "/api/v1/vn/vn-scripts",
    "play": "/api/v1/vn/vn-play",
    "policy": "/api/v1/vn/vn-policy",
    "audio": "/api/v1/vn/vn-audio"
  },
  "enabled_modules": {
    "assets": true,
    "scripts": true,
    "play": true,
    "policy": true,
    "audio": false
  },
  "features": {
    "asset_generation": true,
    "asset_portability": true,
    "scripted_story": true,
    "script_authoring_catalog": true,
    "story_start": true,
    "tts_jobs": false,
    "realtime_image_generation": false,
    "subscriptions": false
  }
}
```

`/api/v1/vn/vn-audio` is reserved for a future VN-scoped TTS module. Current clients must only call VN audio routes when both `enabled_modules.audio` and `features.tts_jobs` are `true`; otherwise use the existing `/api/v1/audio` APIs directly.

## VN Script Starter Templates

VN script starter templates are exposed under the existing scripts resource:

- `GET /api/v1/vn/vn-scripts/templates`
- `POST /api/v1/vn/vn-scripts/templates/{template_id}/scripts`

The catalog endpoint returns preview-safe metadata only. Each item includes a stable `id`, `label`, `description`, `category`, `recommended_content_rating`, `required_capabilities`, `preview`, `default_title`, and `default_description`. It intentionally omits full draft JSON, raw prompts, provider/model settings, and policy or generation profile overrides so custom frontends can display the catalog without becoming a second source of truth.

Built-in V1 template IDs are `linear_scene`, `authored_choices`, `generated_choice_set`, `scene_update`, and `confirm_gated_generation`.

Script creation, metadata patches, and template creation accept up to 16 named aliases in `generation_profiles`. Set the default with `generation_profile_id`. Script responses include it as the additional `default` entry. Supplying the reserved `default` key in a request is rejected even when its value matches `generation_profile_id`.

Create-from-template accepts the same script metadata as normal script creation, including `primary_asset_pack_id`, optional policy/generation profile IDs, generation profile maps, and content rating. The response contains:

```json
{
  "script": { "id": 12, "title": "Linear Scene", "status": "draft" },
  "draft": {
    "script_id": 12,
    "revision": 1,
    "draft": { "schema_version": "vn_script_program.v1" },
    "diagnostics": { "valid": true, "errors": [], "warnings": [] }
  }
}
```

After creation, the script is a normal authored script. Clients should use the standard draft, validation, diagnostics, and publish endpoints for further editing.

## VN Script Authoring Catalog

Custom frontends can build guided script editors from the backend-owned authoring catalog instead of hard-coding VN opcodes or generation policy details.

- `GET /api/v1/vn/vn-scripts/vn-authoring-catalog`
- `GET /api/v1/vn/vn-scripts/scripts/{script_id}/draft/graph`
- `POST /api/v1/vn/vn-scripts/scripts/{script_id}/draft/snippet-preview`
- `POST /api/v1/vn/vn-scripts/scripts/{script_id}/draft/snippet-apply`
- `POST /api/v1/vn/vn-scripts/scripts/{script_id}/draft/playtest`
- `POST /api/v1/vn/vn-scripts/scripts/{script_id}/versions/{version_id}/playtest`

The scripts list returns metadata. Fetch `GET /api/v1/vn/vn-scripts/scripts/{script_id}/draft` for the stored program, revision, and saved diagnostics. The stored graph uses the script and draft read at the start of the request. Its `base_revision`, content hash, outline, and audio diagnostics stay consistent if an edit is saved while the request resolves audio.

Graph label nodes and the outline report static reachability across the full script, even when output limits omit a label, operation, or edge. Edge counts describe the displayed graph.

Playtest `visited_labels` lists the distinct labels the interpreter entered across explored paths. A skipped jump, an unexplored choice, or a jump target still pending at the step limit does not count as a visit. Playtests stop at pending generation without calling a model.

`GET /vn-authoring-catalog` returns preview-safe metadata:

```json
{
  "schema_version": "vn_script_authoring_catalog.v1",
  "program_schema_version": "vn_script_program.v1",
  "capability_tokens": ["script_authoring_catalog", "scripted_generation"],
  "operations": [
    {
      "op": "narrate",
      "label": "Narrate",
      "category": "story",
      "capability_tokens": []
    }
  ],
  "snippets": [
    {
      "id": "narration",
      "schema_version": "vn_script_program.v1",
      "label": "Narration",
      "operation_sequence": ["narrate"],
      "parameters_schema": {
        "type": "object",
        "additionalProperties": false,
        "required": ["text"]
      },
      "default_parameters": {},
      "preview": [{ "op": "narrate", "text": "{text}" }]
    }
  ]
}
```

The catalog intentionally omits API keys, raw prompts, provider/model routing, and publish policy decisions. Frontends should first check `GET /api/v1/vn/vn-capabilities`; when `features.script_authoring_catalog` is `true`, they can list snippets, render controls from each snippet `parameters_schema`, and send snippet preview/apply requests to the backend.

Preview is non-mutating. It builds a patch against either the stored draft or a supplied draft, resolves validation resources for the patched draft, and returns the patched draft plus diagnostics without storing the draft or diagnostics.

Stored-draft preview:

```json
{
  "snippet_id": "narration",
  "anchor": { "label": "start", "op_index": 0, "mode": "after" },
  "parameters": { "text": "The archive door opens." }
}
```

Supplied-draft preview must include `draft_revision`, which must match the current stored draft revision:

```json
{
  "snippet_id": "narration",
  "anchor": { "label": "start", "mode": "append" },
  "parameters": { "text": "A new line from the editor buffer." },
  "draft_revision": 3,
  "draft": { "schema_version": "vn_script_program.v1", "labels": { "start": [] } }
}
```

Preview response:

```json
{
  "script_id": 12,
  "base_revision": 3,
  "snippet_id": "narration",
  "draft": { "schema_version": "vn_script_program.v1" },
  "diagnostics": { "valid": true, "errors": [], "warnings": [] },
  "patch_summary": {
    "inserted_ops": 1,
    "created_labels": [],
    "changed_paths": ["$.labels.start[1]"]
  },
  "warnings": []
}
```

Apply persists a patch and requires optimistic concurrency via `if_revision`:

```json
{
  "if_revision": 3,
  "snippet_id": "generated_choice_set",
  "anchor": { "label": "start", "mode": "append" },
  "parameters": {
    "handler_label": "generated_choice",
    "scope": "turn",
    "max_choices": 3
  }
}
```

Apply response:

```json
{
  "script_id": 12,
  "revision": 4,
  "snippet_id": "generated_choice_set",
  "draft": { "schema_version": "vn_script_program.v1" },
  "diagnostics": { "valid": true, "errors": [], "warnings": [] },
  "patch_summary": {
    "inserted_ops": 1,
    "created_labels": ["generated_choice"],
    "changed_paths": ["$.labels.start[2]", "$.labels.generated_choice"]
  }
}
```

Snippet endpoints delegate manifest, policy, generation-profile, and draft validation decisions to the script service. Endpoint code only authenticates the caller, deserializes request models, resolves validation resources such as accessible audio refs for the patched draft, and maps service/patcher errors into the VN error envelope.

### Authoring Error Responses

Posting an editor buffer in the `draft` field to `/api/v1/vn/vn-scripts/scripts/{script_id}/draft/validate` returns diagnostics for that buffer. Posting `{}` validates the saved draft and refreshes its stored diagnostics. If a save or a change to the script’s validation settings races that refresh, fetch the current script and validate again.

| HTTP | `detail.details.reason` | Meaning |
| --- | --- | --- |
| 400 | `snippet_parameter_invalid` | Snippet parameters are malformed, unsupported, too deep, too large, or contain raw generation routing keys. Includes `field_path`. |
| 400 | `snippet_anchor_invalid` | The supplied anchor shape or operation index is invalid. Includes `anchor`. |
| 400 | `snippet_anchor_not_found` | The target label or operation was not found. Includes `anchor`. |
| 400 | `draft_revision_required` | A supplied draft preview omitted `draft_revision`. |
| 404 | `snippet_not_found` | The snippet ID is not in the backend catalog. Includes `snippet_id`. |
| 409 | `draft_revision_conflict` | The supplied revision is stale, or a save advanced the draft during validation. Includes `current_revision` when the current draft is readable. |
| 409 | `draft_validation_context_changed` | The asset pack, policy, generation profile selections or content rating changed during saved validation. The draft revision can be the same. |

Custom frontend flow:

1. Call `GET /api/v1/vn/vn-capabilities` and enable guided authoring only when `features.script_authoring_catalog` is `true`.
2. Call `GET /api/v1/vn/vn-scripts/vn-authoring-catalog` and render snippet-specific controls from `parameters_schema`.
3. Use `snippet-preview` while the user is editing. For unsaved editor buffers, include both `draft` and `draft_revision`.
4. Use `snippet-apply` with `if_revision` to persist the patch. On `draft_revision_conflict`, refetch the draft and ask the user to reapply or merge their edit.
5. Use the existing draft validation, diagnostics, and publish endpoints for whole-draft workflows and publishing.

## Policy Profiles

VN policy definitions are global server configuration stored in the AuthNZ database. This lets admins create one profile that is visible to all API clients and custom frontends. Per-resource effective policy snapshots remain in the owning user's ChaChaNotes database so script/session/asset history preserves the exact settings used at creation time.

### Built-in Profiles

- `local_default`: local/self-hosted default. Missing or ambiguous character safety metadata warns for general/teen content and blocks mature content.
- `strict_hosted`: fail-closed hosted profile. Missing, ambiguous, conflicting, or imported-untrusted character safety metadata blocks.
- `story_default`: default generation profile for structured VN story turns.

### Endpoints

- `GET /api/v1/vn/vn-policy/profiles`
- `GET /api/v1/vn/vn-policy/profiles/{profile_id}`
- `POST /api/v1/vn/vn-policy/profiles` admin only
- `PATCH /api/v1/vn/vn-policy/profiles/{profile_id}` admin only
- `DELETE /api/v1/vn/vn-policy/profiles/{profile_id}` admin only; disables metadata only
- `GET /api/v1/vn/vn-policy/generation-profiles`
- `GET /api/v1/vn/vn-policy/generation-profiles/{profile_id}`
- `POST /api/v1/vn/vn-policy/generation-profiles` admin only
- `PATCH /api/v1/vn/vn-policy/generation-profiles/{profile_id}` admin only
- `DELETE /api/v1/vn/vn-policy/generation-profiles/{profile_id}` admin only; disables metadata only
- `POST /api/v1/vn/vn-policy/evaluate`

List endpoints use offset pagination with the standard `pagination` object plus legacy top-level `limit`, `offset`, `total`, `has_more`, and `next_offset` fields.

## Policy Evaluation

`POST /api/v1/vn/vn-policy/evaluate` performs a non-mutating policy preflight for session setup, script draft, runtime turn, or TTS requests.

Request shape:

```json
{
  "target_type": "session_setup",
  "target_id": null,
  "policy_profile_id": "local_default",
  "context": {
    "content_rating": "general",
    "character_safety": {
      "metadata_status": "missing"
    }
  }
}
```

The V1 evaluator accepts target-less preflight. Requests with `target_id` fail closed with `target_resolution_unavailable` until each target type has an authoritative server-side owner resolver.

Omitted `character_safety` is treated as `missing`, not adult/allowed. Known metadata statuses are `adult`, `minor`, `missing`, `unknown_or_ambiguous`, `conflicting`, and `imported_untrusted`. `minor` metadata is allowed for non-mature content ratings and blocks mature ratings.

Runtime gates resolve built-in policy profile IDs server-side. Custom policy profile IDs must be evaluated from a resolved policy definition or immutable snapshot supplied by the session setup path; a custom ID without a resolved definition fails closed with `policy_profile_unresolved`.

Response shape:

```json
{
  "decision": "warn",
  "profile_id": "local_default",
  "target_type": "session_setup",
  "target_id": null,
  "blocked": false,
  "requires_acknowledgement": true,
  "reasons": [
    {
      "code": "character_safety_missing",
      "severity": "warning",
      "message": "Character safety metadata is missing.",
      "requires_acknowledgement": true
    }
  ],
  "remediation": [
    "Add character safety metadata or acknowledge the warning for this request."
  ]
}
```

All policy endpoints return stable VN error envelopes using codes such as `invalid_request`, `permission_denied`, and `not_found`.
