# TTS gateway voice discovery, pricing, preferences, and certification

- Original draft dated 2026-09-10
- Recovered and checked against dev on 2026-12-04
- Backlog task TASK-13140.1
- Prior design TASK-13140 (formerly TASK-12116)
- Prior implementation TASK-12116.1 / PR #2751

## Approved scope and proposed defaults

The requester selected OpenRouter live metadata with administrator-configured
voice and pricing overlays for generic gateways. Extend the existing gateway
catalog and WebUI controls, preserving config-first authority and credential
isolation.

Deliver four independently verifiable slices:

1. Model-specific OpenRouter voice discovery and authoritative overlays.
2. Speech pricing comparison with explicit units and uncertainty.
3. Local per-backend selection memory in Settings and Speech Playground.
4. One bounded live discovery and synthesis certification through tldw.

Generic gateways retain their existing model-ID discovery. Their new voice and
price metadata comes exclusively from admin configuration. Gateway hot reload,
configurable parsers, voice scraping, voice cloning, automatic cost routing,
streaming conversion, and cross-device preference synchronization are outside
this increment.

## Evidence and existing integration points

On 2026-09-10, the public speech catalog returned 18 models. The
`supported_voices` field was either an array of strings or null. Some pricing
records had nonzero completion charges.

On 2026-12-04, the [OpenRouter TTS guide](https://openrouter.ai/docs/guides/overview/multimodal/tts#pricing)
documents input character billing for most TTS models and generated audio second
billing for some models, with the latter reported under `pricing.completion`.
The [public speech catalog](https://openrouter.ai/api/v1/models?output_modalities=speech)
still exposes model-specific voice lists. Use the speech discovery context and
the documented units together when interpreting rates.

These observations are evidence for fixtures. Catalog contents and published
rates can change. Live synthesis certification is pending.

Relevant current code:

- `tldw_Server_API/app/core/TTS/gateway_catalog.py` owns bounded discovery,
  freshness, stale fallback, credential/config cache keys, and model authorization.
- `tldw_Server_API/app/core/TTS/gateway_config.py` owns immutable configuration
  and per-model overlays.
- `tldw_Server_API/app/core/TTS/tts_service_v2.py` serializes gateway model
  capabilities for `tldw_Server_API/app/api/v1/endpoints/audio/audio_tts.py`.
- `apps/packages/ui/src/services/tldw/audio-providers.ts`, `audio-models.ts`, and
  `audio-voices.ts` load and normalize the existing catalog.
- `TTSModeSettings.tsx` currently resets model and voice on backend changes.
  `SpeechPlaygroundPage.tsx` has local render controls and several settings
  write paths. Review those paths when separating Playground choices from
  saved Settings defaults.

## Catalog and voice behavior

Retain normalized metadata alongside model IDs in the existing gateway cache.
Read OpenRouter voice and pricing metadata only for the built-in backend's
official speech model list. Generic gateways and overridden OpenRouter discovery
destinations keep config-only voice and price metadata.

Metadata follows the same backend, effective credential, config generation,
refresh coalescing, expiry, and model allowlist as model discovery. Publish metadata
only for authorized models. Keep the existing bounded response size, request
timeout, redirect policy, and egress checks. Startup still performs no discovery.

Voice precedence, applied independently for each model:

1. An explicitly configured `voices` list replaces the discovered list. An
   explicit empty list suppresses discovered choices and allows manual entry.
2. Otherwise use a valid discovered list for OpenRouter.
3. Otherwise expose the existing configured default/manual-entry behavior.

Distinguish omitted `voices` from explicit `voices: []` during normalization and
include that distinction in config generation. Preserve exact, case-sensitive IDs
and deduplicate in source order. Bound a voice list to 1,000 entries and each ID to
512 characters. Invalid or oversized optional voice metadata becomes unavailable
for that model without discarding valid model IDs or valid pricing metadata.

Discovered voice lists help users select a voice and may be incomplete across
routed providers. Preserve the existing authorization rule for nonempty admin
voice lists. Offer accessible manual entry when there is no such list. Admin
defaults keep precedence and remain selectable when valid under the existing
configuration rules. Discovery provides choices without selecting a default.

Keep existing `models`, `voices`, and `model_capabilities` shapes compatible.
Add optional source and freshness information under model capabilities and map
effective voices into the existing model-filtered voice catalog. Empty or missing
metadata must not hide an otherwise usable configured model. A failed refresh
uses the existing bounded stale cache. At expiry, serve configuration or unknown.
Credential scopes each retain their own entries.

## Pricing comparison

Add a typed, optional per-model price record with currency, billing basis, decimal
rate, rate denominator, source, fetched or configured timestamp when known,
freshness, and a comparison status (`comparable`, `incomparable`, or `unknown`).
These fields describe published estimates. Presentation and sorting have no
authority over actual billing or request routing.

Use decimal arithmetic on the server and serialized decimal strings. Reject
negative, non-finite, malformed, excessively long, or out-of-range values. Missing
prices mean unknown. A validated zero rate is distinct from missing data.

For OpenRouter, interpret input pricing as USD per character only for speech
records consistent with the documented simple character tariff: valid prompt rate,
explicit zero completion rate, and no additional or conditional charge component.
Keep nonzero completion, conditional pricing, and ambiguous units outside the
character comparison. An admin can supply an explicit complete tariff. Preserve a
sanitized explanation where comparability is unknown or unavailable.

Admin overlays replace the whole effective tariff. An omitted price inherits
discovery for OpenRouter. An explicit null suppresses it. Generic overlays may
declare USD per character, input token, or audio second. Only complete
character-based tariffs participate in the first common comparison. Other explicit
bases can be displayed with their units and have no cross-unit ranking.

In the existing Speech Playground comparison surface, show backend/model, rate
per 1,000 characters when comparable, source, and freshness. Allow price sorting
for fresh comparable rows and label stale, unknown, and incompatible rows.
Selection and fallback remain explicit user and administrator decisions.

For text already present in the editor, an optional estimate uses Unicode code
point count (including whitespace) multiplied by the character rate. Label it a
single-attempt estimate. Normalization, splitting, routed provider pricing, fallback
attempts, and billing conventions may change actual cost. Stale data may show its
last known rate with its age. Keep explicit zero tariffs numeric and describe them
as published zero rates.

Settings shows the selected model's rate and source beside the existing selection.
Speech Playground owns the fuller comparison. Refresh uses the existing catalog TTL.

## Per-backend preference history

Remember the last selected model, voice, response format, and allow-fallback flag
per canonical backend. Store one selection per backend, including a distinct
legacy key so returning to legacy inference restores its prior valid settings.

Store a versioned bounded map through the existing local storage abstraction.
Partition by server connection and authenticated account identity. Store only
selection values and a credential-free scope locator. If stable identity is
unavailable, use session-only memory. Limit each scope to 64 backend entries with
oldest-use eviction, and clear its persisted entries on explicit account removal.

Settings owns saved defaults. Backend switching saves outgoing values into its
in-memory form draft and restores incoming values atomically. The existing Save
action persists both current defaults and that draft map. Cancelling or discarding
settings drops the draft. Speech Playground remembers its own locally committed
selections under a separate surface key, seeded from saved defaults on first use
for a known scope. Playground experimentation stays within that surface.

On restoration, validate against the current authorized catalog and capabilities:

- Valid remembered selections win over backend defaults.
- Removed models fall back to the configured default or first allowed model.
  Removed listed voices fall back to the configured default or manual input.
- Manual voices remain exact strings when the model accepts manual entry.
- Unsupported formats resolve through the existing format selector.
- Stored fallback permission can narrow the server policy.
- Temporarily unavailable catalogs preserve stored selections. Defer validation
  until catalog resolution and retain existing request-time validation.

Guard async restoration by server/account/backend generation so a late response
cannot overwrite a newer selection. Validate stored shape and version and discard
only an invalid entry where possible. Seed migration only for the active backend
and a known scope. Bound serialized storage and handle quota errors without
breaking selection or audio generation.

Existing presets, audiobook projects, jobs, and persisted artifacts retain explicit
settings. Preference memory supplies interactive defaults. Other consumers
continue using saved global defaults when they have no explicit override.

## Live certification

Prepare an opt-in external test through tldw's gateway route that performs one
discovery refresh followed by one short buffered synthesis (at most 100 input
characters), with fallback disabled and one synthesis attempt. Select an explicitly
configured, allowed model, voice, and native format. Verify audio signature and
decodability, plus requested and actual backend provenance. Record sanitized
model, voice, format, byte count, test time, and result.

Use an explicitly designated test credential configured on the isolated tldw server.
Confirm the intended model and spend bound with the requester before a paid call.
The public metadata GET has already been used for design verification. A credential
or approval dependency can remain open while the deterministic work proceeds.

## Verification and delivery

1. Voice slice. Normalize catalog voices and overlay precedence, expose them via
   existing model capabilities, and offer catalog and manual choices.
2. Pricing slice. Publish conservative rate metadata and present it in existing
   Settings and Speech Playground controls.
3. Preference slice. Cover restoration, Save boundaries, scope isolation, and
   invalidation, retaining explicit saved request settings.
4. Certification slice. Add the opt-in harness, run a controlled live check when
   authorized, and record the evidence.

Use focused regression tests for malformed optional fields, price decimal and unit
handling, stale/expired and cross-credential cache behavior, allowed-model filtering,
empty overlays, invalid saved choices, settings cancellation, and async backend
switches. Exercise Unicode text counting and unknown-price rendering. Add a browser
flow for switching A to B to A and reloading in one account, then changing the
account or server. Standard CI uses mocked provider responses.

Run repository lint, relevant backend/frontend tests, and scoped Bandit for changed
production Python. Check compatibility with older servers that omit the new fields.
The live test stays opt-in and outside required CI. Track each implementation stage
before its first code edit.

## ADR check

ADR required: no new ADR. [ADR-011](../../ADR/011-audio-api-semantics.md),
[ADR-026](../../ADR/026-security-outbound-egress-and-ssrf-policy.md), and
[ADR-047](../../ADR/047-per-user-audio-preset-ownership.md) govern the existing
audio, egress, and preset boundaries. This work adds optional catalog fields and
uses existing local settings storage for interactive selection. The Audio API,
gateway credential ownership, and user-owned preset storage continue to serve
their existing roles.
