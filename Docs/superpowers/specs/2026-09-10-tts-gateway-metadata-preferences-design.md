# TTS gateway voice discovery, pricing, preferences, and certification

- Original draft dated 2026-09-10
- Recovered and revised after design review on 2026-12-04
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
3. Account-and-server-owned active defaults and per-backend selection memory in
   Settings and Speech Playground.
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
documents multiple billing bases. The [speech-filtered general catalog](https://openrouter.ai/api/v1/models?output_modalities=speech)
exposes `supported_voices` and prices without explicit units. The [dedicated
speech catalog](https://openrouter.ai/docs/guides/overview/multimodal/tts#model-discovery)
advertises voices and native formats, lacks price rows in the checked response,
and excludes private and BYOK-only routes. Its merged model capabilities can be
broader than any single routed provider's capabilities.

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

Keep the existing credential-scoped general catalog as the discovery input to
model admission. Retain normalized voice and price metadata from the same bounded
response only for the built-in OpenRouter backend's official speech-filtered
list. Generic gateways and overridden destinations keep config-only metadata.
Do not replace that inventory with the dedicated public speech catalog or add
another request to the runtime refresh path. Use the dedicated catalog as
advisory evidence for native format configuration and the live smoke test;
administrator-configured formats remain the synthesis authority. In particular,
configure PCM or WAV for a model that does not natively return MP3.

Metadata follows the same backend, effective credential, config generation,
refresh coalescing, expiry, and model allowlist as model discovery. Publish metadata
only for authorized models. Keep the existing bounded response size, request
timeout, redirect policy, and egress checks. Startup still performs no discovery.

Voice precedence, applied independently for each model:

1. An explicitly configured `voices` list replaces the discovered list. An
   explicit empty list suppresses discovered choices and allows manual entry.
2. Otherwise use a valid discovered list for OpenRouter.
3. Otherwise keep the existing configured default/manual-entry behavior.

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

Keep `models`, configured `voices`, `default_voice`, `requires_freeform_voice`,
`voice_catalog_available`, and the existing voice-list endpoints compatible for
older clients. Expose new `suggested_voices`, `voice_catalog` provenance and
freshness, and `allows_manual_voice` under `model_capabilities`. Suggestions are
the upstream list only, with no injected configured default; hide them when an
overlay specifies `voices`, including an empty list. New clients offer suggestions
and manual input where allowed without resetting an exact manual choice.

Empty or missing metadata does not hide a configured model. A failed refresh uses
the existing bounded stale cache, then serves static entries with discovery marked
`unavailable`. Preserve this status through client normalization; an HTTP 200 with
stale or static-only results is not proof a model was removed. Scope Settings,
Playground, picker, filtered voice/model requests, and workflow option caches to
the same server/account credential generation. Retire pending results on a scope
change; do not display a previous scope's data during loading.

## Pricing comparison

Add a typed, optional per-model price record with currency, billing basis, decimal
rate, rate denominator, source, fetched or configured timestamp when known,
freshness, and a comparison status (`comparable`, `incomparable`, or `unknown`).
These fields describe published estimates. Presentation and sorting have no
authority over actual billing or request routing.

Use decimal arithmetic on the server and serialized decimal strings. Reject
negative, non-finite, malformed, excessively long, or out-of-range values. Missing
prices mean unknown. A validated zero rate is distinct from missing data.

For OpenRouter, require an explicit billing unit from authoritative metadata or
documentation for the exact model ID. The published [Voxtral Mini TTS rate](https://openrouter.ai/mistralai/voxtral-mini-tts-2603)
confirms a character basis for `mistralai/voxtral-mini-tts-2603`; use the catalog
for the current number, not a hard-coded price or a family-name heuristic. A valid
prompt rate, explicit zero completion, and no additional or conditional charges
are necessary for simple character comparison, but zero completion does not
establish the unit. Unknown units and mixed or conditional charges are unranked.
Label discovery quotes as published top-provider estimates, not actual billing or
a guarantee for every routed provider.

Use a separate gateway-level `model_prices` map keyed by exact model ID. Apply it
only to models already admitted by the existing config and discovery rules. A
missing entry inherits discovery for OpenRouter, null suppresses it, and an object
replaces the complete tariff. A price entry alone cannot authorize a model or add
it to a catalog. Admin tariffs can declare USD per character, input token, or audio
second. The first comparison ranks complete character tariffs only; show other
explicit units without cross-unit ranking.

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

Store a versioned bounded record through the existing local storage abstraction.
Partition by server connection and authenticated account identity. Settings' active
selection and its history are one atomic record; Playground has a separate record.
Store only selection values and a credential-free scope locator. If stable identity
is unavailable, use session-only memory cleared on authority change. Limit each
scope and surface to 64 backend entries with oldest-use eviction, and clear both
records on explicit account removal.

Settings owns saved defaults. Backend switching saves outgoing values into its
in-memory form draft and restores incoming values atomically. Save publishes the
active selection and draft map together; on a failed or conflicting write, keep
the draft and report the failure. Use a conditional write against the captured
record revision so a stale tab cannot overwrite another tab's save. Cancelling or
discarding drops the draft. Speech Playground only seeds from the same owner's
saved defaults and remembers its own committed choices. Gateway recents must use
the same ownership or be derived from that surface's record; stop reading or writing
them in the existing shared recents list.

On restoration, validate against the current authorized catalog and capabilities:

- Valid remembered selections win over backend defaults.
- Removed models fall back to the configured default or first allowed model.
  Removed listed voices fall back to the configured default or manual input.
- Manual voices remain exact strings when the model accepts manual entry.
- Unsupported formats resolve through the existing format selector.
- Stored fallback permission can narrow the server policy.
- Loading, stale, and unavailable catalogs preserve stored selections. Reconcile
  removal only on a fresh same-scope catalog or a definitive server configuration
  change. Keep request-time validation regardless of what the draft remembers.

Guard async restoration and saves by server/account/backend generation so late
responses cannot overwrite a newer selection. Validate storage shape and version,
discard only invalid entries where possible, and handle quota errors without
breaking the form. Existing unowned model, voice, backend, format, and fallback
values are not proof of any account's selection and are never imported or used as
an authenticated default. Stop writing V2 selection fields to unscoped keys.

Existing presets, audiobook projects, jobs, and persisted artifacts retain explicit
settings. Runtime consumers without explicit overrides read the current owner's
active selection or safe built-in defaults (legacy inference without a remembered
gateway). Unrelated browser-global settings keep their current storage behavior.

## Live certification

Prepare an opt-in external test through tldw's gateway route that performs one
discovery refresh followed by one short buffered synthesis (at most 100 input
characters), with fallback and conversion disabled and one synthesis attempt.
Before the run, use the official dedicated speech catalog to qualify a model/voice
pair that advertises native MP3. On the isolated tldw server, require discovery's
`fetched_at` to fall within the run and the exact voice to appear in
`suggested_voices` from OpenRouter, independently of the configured default. An
older warm-cache result, an injected default, or MP3 available only by conversion
fails before any POST. Verify MP3 signature and decodability, OpenRouter as the
observed tldw gateway, and no tldw fallback. Record sanitized **requested** model
and voice, observed gateway, format, byte count, test time, and result; the receipt
does not attest OpenRouter's internal route or the acoustically produced voice.

Use an explicitly designated test credential configured on the isolated tldw server.
Confirm the intended model and spend bound with the requester before a paid call.
The public metadata GET has already been used for design verification. A credential
or approval dependency can remain open while the deterministic work proceeds.

## Verification and delivery

1. Voice slice. Expose discovery suggestions alongside legacy catalog fields, offer
   catalog and manual choices, and preserve authority and owner scope in all readers.
2. Pricing slice. Publish conservative rate metadata and present it in existing
   Settings and Speech Playground controls.
3. Preference slice. Cover restoration, Save boundaries, scope isolation, and
   invalidation, retaining explicit saved request settings.
4. Certification slice. Add the opt-in harness, run a controlled live check when
   authorized, and record the evidence.

Use focused regression tests for malformed optional fields, price decimal and unit
handling, stale/expired and cross-credential cache behavior, allowed-model filtering,
empty overlays, invalid saved choices, settings cancellation, and async backend
switches. Test same-scope static-only outages and recovery, switching accounts with
identical allowed models, stale concurrent saves, and warm-cache/config-default
smoke precondition failures with zero POSTs. Exercise Unicode text counting and
unknown-price rendering. Standard CI uses mocked provider responses.

Run repository lint, relevant backend/frontend tests, and scoped Bandit for changed
production Python. Check both old-client/new-server voice behavior and newer
clients against servers that omit the new fields.
The live test stays opt-in and outside required CI. Track each implementation stage
before its first code edit.

## ADR check

ADR required: yes. [ADR-152](../../ADR/152-browser-tts-selection-ownership.md)
records the durable ownership and atomic save rule for active browser TTS defaults
and history. [ADR-011](../../ADR/011-audio-api-semantics.md),
[ADR-026](../../ADR/026-security-outbound-egress-and-ssrf-policy.md), and
[ADR-047](../../ADR/047-per-user-audio-preset-ownership.md) govern the existing
audio, egress, and preset boundaries without supersession. Voice suggestions and
price quotes are additive advisory catalog fields; they do not change admission,
routing, credential ownership, or server-owned presets.
