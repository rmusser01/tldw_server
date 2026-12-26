# Personalization

Personalization provides opt-in user memory and companion-context helpers for profiles, semantic memories, explicit activity capture, knowledge-card derivation, companion goals, reflections, and follow-up prompts. The core package works with `PersonalizationDB`, Collections DB, Jobs, and adjacent Notes, Reading, Watchlists, Reminders, and Persona flows that record or consume companion context.

## Start Here

- `companion_activity.py` records explicit companion activity events from reading, notes, reminders, persona, watchlists, and manual check-ins.
- `companion_context.py` loads bounded companion context for chat or persona use.
- `companion_derivations.py` derives knowledge cards from explicit activity and active goals.
- `companion_relevance.py` ranks cards, goals, and activity rows against a live query.
- `companion_reflection_jobs.py` generates daily or weekly companion reflections through Jobs.
- `companion_lifecycle.py` purges or rebuilds scoped companion-derived state.
- Related API surface: `tldw_Server_API/app/api/v1/endpoints/personalization.py`, `tldw_Server_API/app/api/v1/endpoints/companion.py`, and `tldw_Server_API/app/api/v1/endpoints/admin/admin_personalization.py`.
- Related schemas: `tldw_Server_API/app/api/v1/schemas/personalization.py`.
- Related tests: `tldw_Server_API/tests/Personalization/`.

## Responsibilities

- Respect the global personalization feature flag and per-user opt-in state before recording companion activity.
- Store semantic memories and profile preferences through `PersonalizationDB`.
- `POST /api/v1/personalization/memories` accepts `semantic` by default. Any other type, including `episodic`, returns HTTP 422 before storing a memory.
- Profile, preferences and opt-in responses include `proactive_types` and `quiet_hours`. Unset values are `null`. A saved empty list stays `[]`. Quiet hours include only saved `start` and `end` values, and updating one leaves the other unchanged.
- Profile counters share one SQLite snapshot per user. They count topics, semantic memories (including hidden ones) and distinct non-null usage event resource IDs.
- `GET /api/v1/personalization/memories/export` returns one snapshot of the authenticated user's visible and hidden semantic memories, newest first, with ascending memory IDs breaking timestamp ties.
- Memory imports and companion activity batches commit together per request. Companion activity keys deduplicate within each user. A personalization purge deletes that user's legacy personalization data and disables their profile in one transaction. Canonical Personal Context has its own purge operation.
- Normalize explicit activity payloads and dedupe repeated captures.
- Use only events whose provenance records an explicit capture for activity-based knowledge cards and conversation context. Generated reflections are excluded even when they carry explicit provenance. Older events without a capture mode remain available in activity history and linked evidence.
- Derive knowledge cards such as current focus, emerging topic, stale follow-up, source focus, and active goal signals.
- Scheduled consolidation and explicit knowledge rebuilds publish one complete snapshot per owner. Matching card types and titles retain their IDs, so past reflections can resolve their references. Rebuild deletion counts report obsolete cards.
- With `PERSONALIZATION_ENABLED` on, the application starts one periodic consolidation service per lifespan. Set `DISABLE_PERSONALIZATION_CONSOLIDATION=1` to turn off scheduled passes. The service refreshes opted-in profiles every 30 minutes and records the last successful commit for each owner. The admin trigger remains available independently of the periodic service.
- Load compact companion context with bounded character and item limits.
- Rank up to 12 active cards, 12 active or paused goals and 18 explicit activities for query-aware conversations. Conversation prompts consider the 50 latest reflections separately, so ordinary activity cannot displace them.
- Build follow-up prompts from reflections, goals, knowledge cards, or recent activity.
- Enqueue and handle companion reflection and rebuild jobs.

## Module Map

- `companion_activity.py`: activity builders and recorders for adjacent feature flows.
- `companion_context.py`: compact context loading and formatting.
- `companion_derivations.py`: deterministic knowledge-card derivation.
- `companion_relevance.py`: lexical relevance ranking.
- `companion_followups.py`: follow-up prompt selection for companion conversations.
- `companion_proactive.py`: proactive reflection delivery policy.
- `companion_lifecycle.py`: scoped purge and rebuild helpers.
- `companion_reflection_jobs.py`: Jobs-backed reflection generation.
- `companion_reflection_jobs_worker.py`: WorkerSDK loop for companion jobs.
- `companion_user_ids.py`: stable companion storage user-id mapping.

## How It Connects

- `personalization.py` exposes opt-in, profile, preferences, memory CRUD/import/export/validate, purge, and explanation routes.
- `companion.py` exposes companion activity, check-ins, knowledge, reflections, conversation prompts, goals, purge, and rebuild routes.
- `admin/admin_personalization.py` exposes admin personalization consolidation controls.
- `app/services/companion_reflection_scheduler.py` uses APScheduler to enqueue daily and weekly companion reflection jobs.
- Notes, Reading, Watchlists, Reminders, Persona sessions, and Collections feeds call `companion_activity.py` helpers to record explicit user activity.
- Persona chat can call `load_companion_context()` to include bounded companion context in prompts.
- Companion reflection notifications are written through Collections DB.

## Architecture Notes

### Core Flow

- API dependencies and route helpers check the global feature flag and the user's opt-in/profile state before recording activity or returning companion context.
- Adjacent features record explicit activity through `companion_activity.py`; derivation helpers turn that activity into bounded knowledge cards, goals, reflections, and follow-up prompts.
- `companion_context.py` ranks and formats a compact context bundle for chat/persona callers without exposing the entire activity log.
- The reflection scheduler enqueues daily and weekly Jobs with deterministic idempotency keys; worker code generates reflections and optional notification items.
- Once a slot commits, retries honor its stored title, summary and delivery decision even if activity changes. Legacy slots without a decision default to delivered. The notification key is stable per owner, cadence and slot.
- Reflection cleanup captures one owner's IDs, removes linked notifications first, then deletes only those reflections in bounded batches. Delivery and cleanup both reserve the Personalization write transaction before writing Collections. If either step fails, the unfinished batch retains its reflection IDs for retry. Counts include only rows deleted by the current call.
- Lifecycle helpers purge or rebuild derived scopes while keeping raw activity unless a full purge path is requested.

### State And Data

- `PersonalizationDB` owns profiles, opt-in state, semantic memories, explicit activity, derived cards, goals, and reflections.
- Collections DB stores companion reflection notifications and related delivery artifacts.
- Use `companion_user_ids.open_companion_database(user_id)` for personalization reads and writes. Pass the logical user ID to row operations. Numeric IDs retain their directories. Text IDs use the existing preferred HMAC directory, then an owner-matched legacy HMAC or SHA-1 directory, falling back to the preferred directory for new accounts.
- When historical files overlap, opening the store copies only the matching owner's profile, memories, events, topics, cards and goals. Current preferences, prior purges and existing rows win conflicts. An import receipt commits with the rows and survives deletion, purge and later migration. A purge also blocks future imports for that owner from legacy stores that were offline during the purge, even after a new opt-in. This also applies when the selected profile comes from a legacy file that recorded the purge before import receipts existed. Historical source files remain read-only and may still contain old data. Retire older writers before upgrading. Encrypted Personal Context records have a separate lifecycle and are excluded.
- Raw activity and derived cards are separate data classes; preserve that distinction when adding new companion features.

### Security And Operations

- Disabled or non-opted-in users should receive empty context and skipped captures, not partial data.
- Logs use redacted user identifiers in companion context paths.
- Context limits are a privacy and prompt-size control; do not widen them without updating tests and caller expectations.
- Scheduler idempotency keys prevent duplicate reflection jobs across daily and weekly slots.

### Extension Checklist

- New activity source: add a builder/recorder, wire the owning endpoint, and add bridge tests.
- New derived card or reflection type: update derivation, lifecycle rebuild/purge behavior, and Personalization tests.
- New context consumer: use `load_companion_context()` and keep opt-in handling in the dependency or service boundary.

## Extension Points

- When changing the shared `Personalization.db` schema, include the upgrade for existing files and advance `_SCHEMA_REVISION` in `Personalization_DB.py`. Each file records successful revisions in `personalization_schema_migrations`.
- Add a new explicit activity source by adding a builder or recorder in `companion_activity.py` and wiring it from the endpoint that owns the user action.
- Change companion context limits or formatting in `companion_context.py`.
- Add derived card types in `companion_derivations.py` and update lifecycle rebuild tests.
- Adjust reflection delivery policy in `companion_proactive.py`.
- Extend reflection payloads or notification behavior in `companion_reflection_jobs.py`.
- Add companion API fields in `companion.py` and `personalization.py` schemas together.

## Testing

- Direct personalization and companion coverage lives under `tldw_Server_API/tests/Personalization/`.
- Related bridge tests include `tldw_Server_API/tests/Notifications/test_companion_reminders_activity_bridge.py` and endpoint tests that record companion activity from adjacent features.
- Dependency sanitization coverage lives in `tldw_Server_API/tests/API_Deps/test_personalization_deps_sanitization.py`.

## Gotchas

- Activity capture is skipped when personalization is disabled or the profile is not opted in.
- `companion_lifecycle.py` preserves raw activity by default while purging derived scopes.
- Derived goal and computed progress regeneration currently return zero rebuilt rows rather than recreating those states.
- `list_explanations` currently returns an empty response scaffold.
