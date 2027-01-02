# VN_Play

VN_Play implements visual novel runtime behavior: save slots, scripted and generated turns, scene state, branch navigation, gates, generated outputs, setup options, and asset resolution. It connects VN scripts, VN assets, VN policy, provider adapters, and `VNPlay_DB` persistence behind the `/vn/play` API.

## Start Here

- `service.py` is the main play runtime service.
- `script_runtime.py`, `parser.py`, and `state.py` handle scripted scene parsing and runtime state.
- `adapters.py` defines provider adapter boundaries for turn and script generation.
- `gates.py`, `branch_navigation.py`, and `generated_outputs.py` implement runtime controls around choices and generated content.
- Related API surface: `app/api/v1/endpoints/vn_play.py`.
- Related tests: `tests/VN_Play/`.

## Responsibilities

- Manage VN play sessions, save slots, turns, and action requests.
- Parse and run scripted VN scenes alongside generated turn flows.
- Resolve setup options, script snapshots, asset packs, and available runtime assets.
- Evaluate gates and branch navigation for choices and scene transitions.
- Persist generated outputs and runtime state to `VNPlay_DB`.
- Use policy and provider adapters for generated character/scene behavior.

## Scripted visual and audio cues

The script interpreter collects cues until a choice, generation boundary or end.
Events keep their script order. The zero-based `directive.dialogue_index` counts
the dialogue lines already emitted in that turn, including narrated lines. A cue
at index zero plays before the first line. Cues do not require an extra advance.

- `set_background` and `show_cg` replace the backdrop. A CG clears any previous
  depth companion. `show_sprite` replaces the sprite in the specified slot and
  preserves other slots. `hide_sprite` removes that slot, or all sprites when
  omitted. `clear_visuals` clears the backdrop, depth and sprites.
- `play_bgm` sets `current_scene.current_bgm` to the media reference and generated
  file ID. `stop_bgm` clears it. `play_sfx` and `voice_cue` are one-shot events.
  Clients can deduplicate by event ID. On restore, use the saved background
  music state without replaying historical sound effects or voice cues.
- Visual selections use the published manifest and require current approval of
  the pinned item. Audio uses the same owner, deletion and MIME checks as
  publication. Missing or denied assets leave the previous state intact.
  Inspect `visual_directive_applied`, `audio_directive_applied` and the matching
  `*_directive_rejected` events for results. Rejections also appear in warnings.

## Module Map

- `service.py` - primary runtime orchestration service.
- `models.py` - runtime domain models.
- `adapters.py` - provider adapter protocols and implementations.
- `parser.py` - VN script parsing helpers.
- `script_runtime.py` - scripted scene runtime helpers.
- `script_cues.py` - asset resolution for scripted cue events.
- `state.py` - state derivation and persistence helpers.
- `gates.py` - runtime gate evaluation.
- `branch_navigation.py` - choice and branch navigation helpers.
- `generated_outputs.py` - generated-output persistence helpers.
- `setup_options.py` - setup option resolution. Each response computes readiness once per distinct pack, including off-page script references, and loads each pinned profile snapshot once. Import provenance stays on the visible pack selector. Policy and output-schema warnings remain specific to each script version.
- `assets.py` - runtime asset resolution.
- `constants.py` and `errors.py` - shared constants and error types.

## How It Connects

- `app/api/v1/endpoints/vn_play.py` exposes play, save-slot, turn, action, and setup routes.
- `app/core/VN_Play/vn_play_schemas.py` defines the play setup models; `app/api/v1/schemas/vn_play_schemas.py` defines the rest of the play API contracts and re-exports them.
- `app/core/DB_Management/VNPlay_DB.py` stores runtime state.
- `app/core/VN_Scripts/` supplies published script snapshots and validation context.
- `app/core/VN_Assets/` supplies asset packs and manifests.
- `app/core/VN_Policy/` supplies policy profiles and safety definitions.
- LLM provider adapters are used for generated turns and generated script output.

## Model deadline

`GET /api/v1/vn/vn-capabilities` reports the effective per-attempt budget in
`limits.runtime_model_timeout_seconds`. Set `VN_RUNTIME_MODEL_TIMEOUT_SECONDS`
to a whole number from 1 through 299, below the 300-second lease. The default
is 120 seconds, including when the value is invalid or outside that range.

Each model turn, retry and scripted generation gets a fresh budget. The runtime
cancels the pending adapter call on expiry and passes the same timeout to the
chat provider. It discards results returned after expiry, even if an adapter
suppresses cancellation. A remote provider may continue working after local cancellation.

- A timed-out turn releases the session lock and returns retryable HTTP 502
  with `model_failed`. Use `retry-last-turn` with a new idempotency key.
- Scripted generation records a failed request, action and revision with
  `model_timeout` and returns HTTP 400. The scene stays at its previous version.

## Extension Points

- For a new runtime action, update `models.py`, `service.py`, schemas, and action-request tests.
- For script syntax or parsing changes, update `parser.py`, `script_runtime.py`, and VN script/play tests.
- For branching or gate behavior, start in `branch_navigation.py` and `gates.py`.
- For provider changes, update `adapters.py` and keep tests isolated from external providers.

## Testing

- `tests/VN_Play/test_vn_play_api.py`
- `tests/VN_Play/test_vn_play_turns.py`
- `tests/VN_Play/test_vn_play_action_requests.py`
- `tests/VN_Play/test_vn_play_save_slots.py`
- `tests/VN_Play/test_vn_play_state.py`
- `tests/VN_Play/test_vn_play_gates.py`
- `tests/VN_Play/test_vn_play_branch_navigation.py`
- `tests/VN_Play/test_vn_play_scripted_generation_runtime.py`
- `tests/VN_Play/test_vn_play_generated_outputs.py`
- `tests/VN_Play/test_vn_play_assets.py`
- `tests/VN_Play/test_vn_play_db.py`

## Gotchas

- Runtime behavior spans DB state, script snapshots, asset readiness, and policy profiles; tests should set up all required adjacent state explicitly.
- Scripted and generated flows share service boundaries but have different invariants around parser output and provider output.
- Branch and gate changes can alter save-slot replay behavior.
