# TTS Gateway V2 Implementation Plan

> **For agentic workers:** Required sub-skill: use superpowers:executing-plans for inline work or
> superpowers:subagent-driven-development when the requester chooses delegation.
> Use TDD and keep the checkboxes current as each stage lands.

**Goal** Add model-specific OpenRouter voice discovery, readable speech price
comparisons, remembered backend selections, and one end-to-end live certification.

**Architecture** Extend the existing gateway discovery snapshot and model capability
response. The Settings and Speech Playground surfaces consume that response and use
the existing local storage and account ownership mechanisms. A separately gated
smoke test drives the normal tldw API on an isolated server.

**Tech stack** Python 3.12+, Pydantic v2, pytest, FastAPI, TypeScript, React Query,
Vitest, Playwright, and the existing FFmpeg tools.

**Spec** [Recovered V2 design](../specs/2026-09-10-tts-gateway-metadata-preferences-design.md).

**Tracking** TASK-13140.1 covers the design and plan. Before code edits, use
`backlog-py` to create or reuse one implementation task for each stage and link
this plan and the spec. Stage 2 consumes Stage 1's catalog projection. Stage 3
consumes the voice and format capabilities from Stage 1. Stage 4 can certify the
gateway after Stage 1, once the designated test configuration is available.

**Base** Isolated V2 worktree from `f0dee67293` on dev, including PR #2751.
The gateway catalog, config, and API baseline passed 174 tests on Python 3.12.13.

## Global constraints

- Maintain explicit backend identity, exact model and voice IDs, and config-first
  model and voice authorization. Metadata is read within the existing credential
  and config-scoped catalog. HTTP egress, BYOK, streaming fallback, and buffered
  conversion use the existing contracts.
- Discovery reuses one bounded general catalog response per refresh. Parse
  OpenRouter metadata only from the official built-in speech-filtered list.
  The dedicated public speech catalog is advisory format evidence for operators
  and certification; it cannot change model admission or configured formats.
  Named gateways keep model-ID discovery and accept admin metadata only.
- Voice metadata limits are 1,000 entries and 512 characters per ID. Keep the
  existing 1 MiB catalog and 1,000-model bounds.
- Active selections and history are local and versioned, with 64 backend entries
  per account/server and surface. Do not adopt unowned legacy selections.
- Metadata is advisory. Prices never authorize models; discovered suggestions
  never restrict voices or change legacy response fields.
- Standard tests use mocks. Live certification sends at most 100 characters
  through one buffered POST with fallback disabled and no synthesis retry.
- Read `apps/tldw-frontend/AGENTS.md` before changing browser fixtures. Use the
  shared UI package for both WebUI and extension behavior. Run Python via the
  project virtual environment and UI tests with the Bun workspace and Node 20.

**ADR check** ADR required: yes. [ADR-309](../../ADR/309-browser-tts-selection-ownership.md)
records the durable account/server ownership and atomic save boundary. [ADR-011](../../ADR/011-audio-api-semantics.md) governs
Audio API auth and routing, [ADR-026](../../ADR/026-security-outbound-egress-and-ssrf-policy.md)
governs provider egress, and [ADR-047](../../ADR/047-per-user-audio-preset-ownership.md)
governs server-owned presets. No existing ADR is superseded.

## Review focus

- Old clients retain configured voices and freeform behavior when the server adds
  discovered suggestions (Task 1 API regression).
- A static-only outage is not a removal; old-account in-flight catalog data cannot
  populate a picker or workflow after an account/server switch (Tasks 1 and 3).
- A tariff or suppression for an unadmitted model never enables synthesis, and an
  undocumented unit never ranks as a character quote (Task 2).
- A fresh account with the same allowed models does not adopt another account's
  preferences, recents, or unowned legacy settings; stale saves do not split or
  overwrite defaults and history (Task 3).
- A warm cache or config-injected default cannot qualify a paid POST (Task 4).

## Task 1: Stage 1 — Discover OpenRouter voices and preserve admin overlays

**Status** Complete (TASK-13140.2). Backend and shared UI changes verified with
276 gateway tests and 211 targeted UI tests. Independent review findings were
addressed. Full UI typecheck introduced no diagnostics over the pre-change
baseline; 12 existing unrelated test-fixture diagnostics remain.

**Goal and success criteria** One official OpenRouter model refresh exposes
advisory voice choices for authorized models without changing existing voice
fields. Configured lists override discovery, including explicit empty lists.
Settings and Speech Playground support listed and manual entry as appropriate.
Every catalog consumer preserves the active credential scope and discovery status.

**Files**

- Backend: `tldw_Server_API/app/core/TTS/gateway_catalog.py`, `gateway_config.py`,
  and `tts_service_v2.py` in the same directory. Use the existing
  `tldw_Server_API/app/api/v1/endpoints/audio/audio_tts.py` projection.
- UI: `apps/packages/ui/src/services/tldw/audio-providers.ts` and the
  `components/Option/Settings/TTSModeSettings.tsx`,
  `components/Option/Speech/TtsVoiceTab.tsx`, and
  `components/Option/Speech/VoicePickerModal.tsx` surfaces under
  `apps/packages/ui/src/`. Pass the selected model's metadata from
  `SpeechPlaygroundPage.tsx`. Scope requests in `hooks/useTtsProviderData.ts`,
  Settings, picker/model/voice queries, and `components/WorkflowEditor/dynamic-options.ts`.
- Tests: `test_tts_gateway_catalog.py`, `test_tts_gateway_config.py`,
  `test_tts_gateway_properties.py` under `tldw_Server_API/tests/TTS_NEW/unit/`,
  `tldw_Server_API/tests/TTS_NEW/integration/test_tts_gateway_endpoints.py`,
  and adjacent UI tests for provider normalization, Settings, and voice controls.

**Interfaces** `GatewayCatalogResult.models` stays a tuple of exact IDs.
`GatewayCatalogResult.model_metadata` adds a read-only
`Mapping[str, GatewayModelMetadata]`, with `voices: tuple[str, ...] | None`.
Only an admitted model can have metadata. An optional `suggested_voices: string[]`
under `model_capabilities[model]` carries upstream IDs independently of legacy
`voices`. It is empty/absent when discovery is unusable or an overlay supplies voices.
An optional `model_capabilities[model].voice_catalog` carries
`source: configuration | openrouter | unavailable`,
`freshness: configured | fresh | stale | unavailable`, and
`fetched_at: number | null` in Unix seconds. Add
`allows_manual_voice: boolean` next to the existing `requires_freeform_voice`.
Preserve the gateway `discovery` object (status plus cache timestamps) in normalized
UI data. Task 3 uses it to decide whether a missing model can be reconciled.

- [x] **Add failing backend tests.** Extend the existing `FakeClock` and
  `afetch_json` fixture with an official OpenRouter spec. For the primary case,
  use `{"data": [{"id": "vendor/tts", "supported_voices": ["Guide", "guide", "Guide"]}]}`.
  Assert `result.model_metadata["vendor/tts"].voices == ("Guide", "guide")`.
  Add cases for null and malformed lists, overflow, stale expiry, credential
  rotation, config generation, and an unauthorized model. Use identical upstream
  data for a named gateway and an OpenRouter base URL override and expect model
  IDs only. Cover omitted versus empty overlays through YAML and typed config,
  and verify both existing voice catalog response formats on the API. For a model
  with neither a configured list nor a default, assert `voices == []`,
  `requires_freeform_voice is True`, and `suggested_voices == ["Guide", "guide"]`.
  For a configured default, assert legacy `voices` still contains it while
  suggestions never gain the default. Assert an explicitly empty overlay hides
  suggestions without disabling manual voice entry.
- [x] **Verify RED.** The new tests failed on the missing metadata and
  manual-voice flag, and on the lack of distinction between omitted and empty lists.

  ```bash
  source .venv/bin/activate
  python -m pytest -q tldw_Server_API/tests/TTS_NEW/unit/test_tts_gateway_catalog.py \
    tldw_Server_API/tests/TTS_NEW/unit/test_tts_gateway_config.py \
    tldw_Server_API/tests/TTS_NEW/integration/test_tts_gateway_endpoints.py
  ```

- [x] **Extend the snapshot and config projection.** Parse one immutable
  discovered model record per accepted ID and retain the first exact duplicate.
  Reuse the current LRU entry and authorization filter to expose only allowed
  records. Gate metadata on `spec.backend_id == "openrouter"`, the
  `build_gateway_url` result being `https://openrouter.ai/api/v1/models`, and
  `dict(spec.discovery_query) == {"output_modalities": "speech"}`. Give
  `ModelOverlay.voices` a default of `None` to distinguish it from `()`.
  Preserve these values in `model_dump`, config generation, and fallback tests.
  Reject blank/control-character/oversized voice IDs without normalizing valid case.
  Parse optional metadata separately from the model envelope.

  ```python
  configured = overlay.voices if overlay is not None else None
  discovered = metadata.voices if metadata is not None else None
  suggestions = (discovered or ()) if configured is None else ()
  allows_manual_voice = not bool(configured)
  ```

  Keep the existing configured default projection in `voices` and keep
  `requires_freeform_voice`, `voice_catalog_available`, and both voice endpoint
  formats unchanged. `voice_catalog` reports OpenRouter freshness only when
  `suggested_voices` came from the official response; never inject the default there.
  Keep nonempty configured voice lists enforced by `gateway_preflight.py`
  and `gateway_execution.py`. Discovery supplies suggestions only.
- [x] **Wire and verify the UI.** Extend `normalizeModelCapabilities` for the
  additive fields, preserve per-backend discovery status and timestamps, and
  accept existing responses without them. In tests,
  render a discovered catalog with manual entry enabled, type a mixed-case ID,
  and assert preview receives that exact ID. Render a configured list with
  manual entry disabled and assert the input is absent. Let the user switch
  between a labeled catalog select and a labeled manual input where supported.
  Preserve manual input and model selection during a stale or unavailable refresh.
  Use an opaque scope from
  `resolveRecipePersistenceOwnerView()` and a local connection generation in
  the catalog query keys and verify that generation when a request completes.
  Retire it on existing config and principal-change events, including without a
  stable owner. Do not reuse previous-data placeholders across scopes. Route the
  picker fallback through the scoped loader, and add gateway TTS model/voice
  options to the existing per-credential cache policy in `dynamic-options.ts`.
  Test a pending A result after switching to B in the provider hook, picker and
  workflow choices; test HTTP 200 static-only response then fresh recovery without
  resetting the draft on the static response. Check a freeform-only model can play,
  a configured-only model requires a listed voice, and Browser TTS ignores a saved
  gateway. Verify a preview uses a playable advertised format and sends only supported
  optional fields. A retired account or failed explicit-backend negotiation must
  produce no preview POST. Re-run the
  RED command, the properties and gateway preflight suites, and these UI tests.

  ```bash
  python -m pytest -q tldw_Server_API/tests/TTS_NEW/unit/test_tts_gateway_properties.py \
    tldw_Server_API/tests/TTS_NEW/unit/service/test_tts_gateway_request_contract.py \
    tldw_Server_API/tests/TTS_NEW/unit/service/test_tts_gateway_execution.py
  (cd apps/packages/ui && bun run test src/services/tldw/__tests__/audio-providers.test.ts \
    src/components/Option/Settings/__tests__/TTSModeSettings.test.tsx \
    src/components/Option/Speech/__tests__/VoicePickerModal.test.tsx \
    src/components/Option/Speech/__tests__/TtsInspectorTabs.test.tsx \
    src/hooks/__tests__/useTtsProviderData.test.tsx)
  ```

- [x] **Document and commit.** Update
  `Docs/STT-TTS/TTS-SETUP-GUIDE.md` and `Docs/API-related/TTS_API.md` with
  list precedence and manual-entry behavior. Run Bandit on the touched Python
  modules, review the diff, and commit `feat(tts): discover OpenRouter voices`.
  The backend catalog/API projection may land as a verified commit before UI wiring.

## Task 2: Stage 2 — Compare published speech rates

**Status** Complete (TASK-13140.3). Verified with 321 backend and 260 UI
tests, scoped Ruff, ESLint, and Bandit. The package typecheck reports the same
12 unrelated test diagnostics as the Stage 1 baseline.

**Success criteria** The comparison ranks fresh USD character rates on a
common basis. It shows unit, source, and freshness. Zero, missing, mixed, and
stale prices remain distinguishable at both the API and UI.

**ADR assessment** No new ADR. [ADR-011](../../ADR/011-audio-api-semantics.md)
and [ADR-026](../../ADR/026-security-outbound-egress-and-ssrf-policy.md) govern
the existing Audio API and discovery egress. Pricing is advisory metadata on
the same catalog; it creates no routing, credential, or persistence decision.

**Files**

- Extend `gateway_config.py`, `gateway_catalog.py`, and `tts_service_v2.py`
  from Stage 1. Check `tts_config.py` serialization when persisting overlays
  and update `tldw_Server_API/Config_Files/tts_providers_config.yaml`.
- Extend `apps/packages/ui/src/services/tldw/audio-providers.ts`. Add
  `apps/packages/ui/src/components/Option/Speech/TtsPriceComparison.tsx`
  with a paired test. Display it from `SpeechPlaygroundPage.tsx`. Reuse its
  rate formatting in `TTSModeSettings.tsx` through one helper in
  `apps/packages/ui/src/utils/tts-pricing.ts`.
- Extend the Stage 1 catalog, config, property, API, and client normalization
  tests. Add `apps/packages/ui/src/utils/__tests__/tts-pricing.test.ts`.

**Interfaces** `GatewaySpec.model_prices` maps exact model IDs to a tariff or
null, separately from `model_overrides`. A tariff has shape
`{currency: "USD", basis: "input_character" | "input_token" | "audio_second",
rate: string, per: 1 | 1000 | 1000000}`. A missing key inherits discovery; null
suppresses it. A price key never participates in model admission.
`model_capabilities[model].pricing` adds the tariff fields and
`status: comparable | incomparable | unknown`,
`source: openrouter | configuration | unavailable`,
`freshness: fresh | stale | configured | unavailable`,
`fetched_at`, `fresh_until`, and `stale_until` in Unix seconds or null, and an
optional fixed reason code.
No tariff fields are required for unavailable pricing. TypeScript's normalizer
validates the same enum and numeric bounds before forwarding a quote.

- [x] **Add failing tests.** Use these inputs with a speech row
  (`architecture.output_modalities: ["speech"]`) and a documented unit for the
  exact ID `mistralai/voxtral-mini-tts-2603`:

  ```python
  # Catalog fixture cases and exact expected public status.
  rates = [
      ({"prompt": "0.000016", "completion": "0"}, "comparable"),
      ({"prompt": "0", "completion": "0"}, "comparable"),
      ({"prompt": "0.000001", "completion": "0.00002"}, "incomparable"),
      ({"prompt": "0.000015", "completion": "0", "request": "0.01"}, "incomparable"),
      ({"prompt": "NaN", "completion": "0"}, "unknown"),
      ({"prompt": "0.000015"}, "unknown"),
  ]
  ```

  Assert the first result is USD per input character and the zero rate stays
  `"0"`. Apply the same first payload to an undocumented exact model ID and
  expect `unknown`, not a character rate. Test exponent and oversized prices,
  negative and conditional charges, future charge keys, non-speech rows, null and
  omitted tariffs, and stale cache projection. Test config with an explicit
  allowlist and without one: a price-only or null entry for `Vendor/Denied`
  leaves discovery, gateway admission, and preflight unchanged. For the UI,
  assert USD 0.016 per 1,000 characters and that unknown rates never render as
  free. If shown, the estimate for `"A😀"` counts two code points.
- [x] **Verify RED.** Run the Stage 1 backend and UI checks with the new cases.
  They fail before pricing appears in the model capabilities and UI.
- [x] **Implement conservative pricing.** Use bounded fixed-point rate strings
  validated before constructing `Decimal`: at most 32 characters, no sign or
  exponent, and at most 12 fractional digits after dividing by `per`. Cap the
  normalized per-unit amount at USD 1,000. Reject booleans and raw floating-point
  inputs. Serialize with fixed decimal notation. Keep the admin object atomic
  and keep it in `model_prices`. Never add price-map keys to discovery candidates,
  `model_overrides`, preflight or request routing. Explicit null map values must
  survive versioned configuration serialization and config generation. Add a
  regression for `to_dict()` and the `GatewayConfig` normalization path.

  ```python
  # This loop already received an admitted model.
  if model_id in spec.model_prices:
      effective_price = admin_quote(spec.model_prices[model_id])
  else:
      effective_price = metadata.pricing if metadata is not None else None
  ```

  Store the sanitized pricing record with the same authorized model metadata.
  Map official OpenRouter simple speech tariffs to character rates only with
  confirmed exact-model units, valid prompt and explicit zero completion, and
  no additional or conditional charge. Start with the exact ID whose basis is
  cited in the spec; never use a generic or family-level heuristic. Source the
  amount from the current API response, not the documentation page price. Treat
  nonzero completion, conditional tariffs, and unknown charge fields as unranked.
  Use fixed reason codes such as `additional_charge` and `ambiguous_unit`, never
  raw vendor objects or text. Label live quotes as published top-provider rates.
  Config-only per-token and per-second tariffs may show their stated units.
  Use the discovery cache deadlines for live pricing, with
  `configured` and null discovery timestamps for admin rates.
- [x] **Render and verify.** Reuse the Speech Playground comparison region
  and the selected model row in Settings, with localized labels and accessible
  headers. Build rows from the authorized backend/model pairs already returned
  by the catalog. Sort only comparable fresh/configured rows by
  `Number(rate) / per` with deterministic backend/model tie-breaking. Use
  `Array.from(text).length` and the same normalized rate for a labeled estimate
  when fresh. Show precision for tiny positive rates, source and age for stale
  rows, and a textual state for missing or incompatible rates. Exclude stale
  quotes from numeric ranking. Use the cache deadlines to age a quote while
  the UI is open, and refresh via the existing query lifecycle. Once a quote
  is past its stale deadline, display the unknown state until the query returns
  a current quote. Store no audio, charges, or pricing in selection history.
  Re-run the Stage 1 tests plus `bun run test` from
  `apps/packages/ui` for `src/utils/__tests__/tts-pricing.test.ts` and
  `src/components/Option/Speech/__tests__/TtsPriceComparison.test.tsx`.
- [x] **Document and commit.** Document the rate schema and quotes in
  `Docs/API-related/TTS_API.md` and a quoted YAML config example in
  `Docs/STT-TTS/TTS-SETUP-GUIDE.md`. Run scoped Bandit, UI typecheck, and
  lint. Commit `feat(tts): compare published gateway speech rates`.

## Task 3: Stage 3 — Remember selections per backend and owner

**Status** Complete (TASK-13140.4). Verified by 441 UI tests and a Chromium
test using two backends, two accounts, two servers, and competing tabs.
Scoped ESLint passed. The full UI typecheck reports exactly the 12 pre-existing
diagnostics from the Stage 2 baseline. No Python files changed (Bandit not applicable).

**Success criteria** Switching A → B → A restores a valid backend selection
including fallback choice. Settings Save commits defaults and history together.
Playground recalls its own choices after reload. Account B sees no values saved
by A even when both can use the same models.

**Files**

- Add `apps/packages/ui/src/services/settings/tts-backend-preferences.ts` and
  `apps/packages/ui/src/services/settings/__tests__/tts-backend-preferences.test.ts`.
  Use `local-bucket.ts` for bounded local persistence.
- Wire `TTSModeSettings.tsx`, `SpeechPlaygroundPage.tsx`,
  `TtsAdvancedTab.tsx`, `VoicePickerModal.tsx`, `apps/packages/ui/src/hooks/useTtsProviderData.ts`,
  and explicit account clearing in
  `apps/packages/ui/src/services/tldw/TldwAuth.ts` and
  `apps/packages/ui/src/store/connection.tsx`. Extend their existing tests.
  Audit `apps/packages/ui/src/services/tts.ts`, `tts-provider.ts`, and runtime
  consumers for unscoped selection reads/writes; keep unrelated settings and
  explicit overrides compatible.
- Add a deterministic flow to
  `apps/tldw-frontend/e2e/workflows/tier-2-features/speech-playground.spec.ts`.
  Seed existing auth fixtures and use route mocks for the two backend catalogs.

**Interfaces** `TtsBackendSelection` holds `backend` (canonical ID or internal
`legacy` key), `model`, `voice`, `voiceMode: catalog | manual`, `format`,
and `allowFallback`. `restoreTtsBackendSelection(saved, defaults, capability)`
is pure and returns a single reconciled selection only when the caller has
authoritative Task 1 catalog data. The local adapter uses the
existing `resolveRecipePersistenceOwnerView()` opaque account/server locator
and authorization revision. Use distinct keys for `settings` and `playground`.
The auth/config revision guards an operation. The stable owner locator keys
`{version: 1, active: TtsBackendSelection, entries: TtsBackendSelection[]}`
records across reloads. Settings' active selection and history are indivisible.

- [x] **Add failing tests.** Test a saved selection such as
  `{backend:"openrouter", model:"Vendor/Exact", voice:"Guide", voiceMode:"catalog",
  format:"mp3", allowFallback:false}`. Assert a matching selection restores
  exactly, an unauthorized model resets model-dependent values, and a manual
  case-sensitive voice persists only where manual entry is allowed. Test old
  versions, one malformed row, oversized input, 65 records, quota rejection,
  legacy round-trips, late catalog resolution, and logout/server switching
  during a pending read and write. In Settings test switch-without-save and then
  Save, including an interrupted or conflicting two-tab save. Seed unscoped
  settings and recent voices, test A → B → A with identical allowed models,
  and assert B uses safe defaults and has no A history. Simulate a static-only
  outage and later fresh absence for the same scope. In Playground test reload,
  an explicit preset render, and that a local switch leaves Settings unchanged.
- [x] **Verify RED.** From `apps/packages/ui` run:

  ```bash
  bun run test src/services/settings/__tests__/tts-backend-preferences.test.ts \
    src/components/Option/Settings/__tests__/TTSModeSettings.test.tsx \
    src/components/Option/Speech/__tests__/SpeechPlaygroundPage.render.test.tsx \
    src/hooks/__tests__/useTtsProviderData.test.tsx
  ```

- [x] **Implement the local store and selection rules.** Use the existing
  storage bucket and owner resolution used by local prompt ownership. Persist
  `{version:1, active, entries:[...]}` as one bounded keyed record per owner and surface.
  Cap the encoded record at 256 KiB and individual model/voice IDs at 512
  characters. Keep latest-use order and evict the oldest entries first. Validate
  shape before use. Use the bucket's conditional `set` with the expected record
  and captured owner lease. The bucket already takes a Web Lock; do not nest it
  under the same lock. Report a conflict and keep the draft, without publishing
  half a selection. For an unavailable
  owner, keep session memory only and clear it on the next authority change.
  On a user-driven account removal or onboarding reset, capture the outgoing
  owner before clearing credentials, retire pending selections, and remove
  only that owner's two selection records. Leave empty revision markers under
  the same lock so a first save in an old tab cannot recreate a removed record.
  Ordinary session refresh and account switching do not purge durable history.

  ```typescript
  const owner = await resolveRecipePersistenceOwnerView()
  if (!isCurrent(generation)) return
  const scopedKey = owner ? JSON.stringify([owner.ownerId, surface]) : null
  ```

  Keep authorization revisions in memory, with no tokens in stored records.
  Reuse the catalog scope from Stage 1 for async read and commit guards.
  Defer removal when loading, `stale` or `unavailable`, including HTTP 200 with
  static-only data. Reconcile after a fresh current-scope result or definitive
  configuration change. It must not overwrite a newer draft or delete stored
  selections after a failed request. Retain exact valid model and voice
  IDs, restore defaults when the model disappears, and use the existing
  response-format resolver and server fallback availability.
- [x] **Connect Settings and Playground.** Replace the unconditional defaults
  write in `handleTldwBackendChange` with capture-and-restore in one form update.
  Persist active selection and history together in the current owner's record on
  Save. `setTTSSettings` may continue to write unrelated settings; do not send
  V2 backend/model/voice/format/fallback to unscoped keys or read those keys as
  active selection. Keep drafts on save failure and show the existing feedback.
  Pass scoped fallback to the preview and TTS runtime unless explicitly overridden.
  Seed Playground from the same owner's saved defaults once per scope. When absent,
  use built-in defaults and legacy inference without a remembered gateway. Do not
  migrate unowned values. Remove gateway entries from the unscoped recents path
  and derive gateway recents from the scoped record. Keep the explicit backend
  selection in Playground state. Immediately remember only intentional
  controls in its own bucket. Apply an explicit clip, render strip, or project
  preset to that render without updating the default history record. Audit the
  existing calls to `setTTSSettings` in Playground preset and current-selection
  handlers so model, voice, backend, format, and fallback changes use the
  Playground store. Send the same explicit synthesis overrides as before. Job
  submission, progress, and artifact requests share one captured authority.
  Legacy-only callers use the same owner's legacy record even when an explicit
  gateway is active; a stored explicit chapter or strip still renders as saved.
- [x] **Verify and commit.** Re-run the RED suite and relevant TTS provider and
  render strip tests. Use the two-backend browser fixture to exercise switching,
  reload, discard/Save, account/server changes, and competing Saves. Run the browser case with
  `bunx playwright test e2e/workflows/tier-2-features/speech-playground.spec.ts
  --grep "remembers gateway selections"` from `apps/tldw-frontend`.
  Check that an older server
  omitting explicit backend support preserves legacy operation. Run UI
  typecheck and lint. Commit `feat(tts): remember backend selections per account`.

## Task 4: Stage 4 — Certify the normal OpenRouter TTS route

**Status** Complete (TASK-13140.5). On 2026-12-10, the isolated server at the
fixed commit 99fe90f760 passed fresh discovery and one live speech request.
The response was 19,550 bytes of native MP3, decoded successfully, and used no
fallback. The sanitized receipt and verified spend bound are in TASK-13140.5.

**ADR check** No new ADR. The probe exercises the existing Audio API and gateway
egress contracts in [ADR-011](../../ADR/011-audio-api-semantics.md) and
[ADR-026](../../ADR/026-security-outbound-egress-and-ssrf-policy.md).

**Success criteria** Opt-in execution performs one model discovery operation
and one short buffered synthesis through tldw. It records the exact submitted
model and voice, observed gateway, no tldw fallback, and decodable native MP3.

**Files**

- Add `tldw_Server_API/tests/TTS_NEW/integration/test_openrouter_tts_live.py`
  with a transport-injected helper, mocked contract cases, and one opt-in
  `external_api` test.
- Extend `Docs/STT-TTS/TTS-SETUP-GUIDE.md` with the operator command and the
  explicit development server configuration. Record the result in the Stage 4
  Backlog task.

**Interfaces** `async certify_openrouter_tts(client: httpx.AsyncClient, *, model: str,
voice: str) -> CertificationReceipt` uses a loopback tldw URL and an overall
deadline per request. It consumes Task 1's `suggested_voices`, `voice_catalog`,
`discovery.fetched_at`, and configured `native_formats`. The receipt includes
timestamp, requested backend, observed tldw gateway, `requested_model`,
`requested_voice`, native format, bytes, and pass/failure category. It does not
attest which internal OpenRouter endpoint generated the audio.

- [x] **Add failing mocked tests.** Use HTTPX MockTransport with the existing
  testing policy. Record requests and verify fresh OpenRouter discovery
  precedes synthesis and that any failed discovery precondition produces zero
  POSTs. Include a reported fresh warm-cache result fetched before test start,
  a configured default missing from `suggested_voices`, and MP3 that is only
  available by conversion. Include stale/config-only catalog, unexpected backend
  or fallback headers, invalid content type, invalid/truncated audio, and an
  upstream error.
  Prove network and decoder failures yield only status/category in the record.
- [x] **Verify RED.** Run `python -m pytest -q -m "not external_api"
  tldw_Server_API/tests/TTS_NEW/integration/test_openrouter_tts_live.py`.
- [x] **Build the harness.** Require `TLDW_OPENROUTER_TTS_SMOKE=1`,
  `TLDW_OPENROUTER_TTS_SMOKE_PORT`, `TLDW_OPENROUTER_TTS_SMOKE_SERVER_KEY`,
  `TLDW_OPENROUTER_TTS_SMOKE_MODEL`, `TLDW_OPENROUTER_TTS_SMOKE_VOICE`, and FFmpeg.
  Test the configured OpenRouter backend on a fresh isolated tldw server with a
  single allowed model, discovery enabled, and its test provider credential
  supplied via existing config or secret mechanisms, with conversion disabled.
  In preflight, use the [official speech models catalog](https://openrouter.ai/api/v1/audio/speech/models)
  to verify native MP3 for the selected model and voice. OpenRouter documents
  `mistralai/voxtral-mini-tts-2603` and `en_paul_neutral` as an MP3 example; verify
  current capability and requester approval before use. Do not warm the tldw
  catalog. Use a loopback client with environment proxy settings disabled.
  The client sends one
  `GET /api/v1/audio/tts/providers/openrouter/model-info`. Read the selected
  model under `capabilities.model_capabilities`. Check that discovery
  reports `fresh` and a finite `fetched_at` between GET start and response time
  (loopback, same host), the model is allowed, the OpenRouter `voice_catalog`
  is fresh, the exact requested voice is in its `suggested_voices`, and `mp3`
  is in `native_formats`. A configured default alone is not voice evidence.
  Omit the `voices` overlay so suggestions are visible. Only then send one
  `POST /api/v1/audio/speech`:

  ```python
  body = {
      "backend": "openrouter", "model": model, "voice": voice,
      "input": "This is a tldw speech check.",
      "response_format": "mp3", "stream": False, "allow_fallback": False,
  }
  ```

  Use one bounded HTTP request per step with an overall deadline, redirects
  disabled, and a 2 MiB response cap. The server uses its established bounded discovery policy and
  single-attempt speech transport. Check HTTP 200, `audio/mpeg`, MP3 signature,
  `X-TLDW-TTS-Backend: openrouter`, and `X-TLDW-TTS-Fallback-Used: false`.
  Verify complete MP3 frame boundaries (FFmpeg alone can accept a partial final
  frame), then decode using fixed FFmpeg argv, a timeout, and
  `-v error -xerror -f mp3 -i pipe:0 -f null -`. Discard audio after decoding. Record only the
  receipt fields, without HTTP bodies, header dumps, credentials, or retry.
  Omit operator-supplied IDs from failures before discovery has verified them.
- [x] **Verify offline.** 40 probe cases passed, including real FFmpeg decoding,
  both review regressions, and a disabled live test that skips. A broader
  backend run passed 408 tests and the focused WebUI run passed 215. Scoped
  Ruff and Bandit passed.
- [x] **Run with the designated test credential.** Confirm the model/voice and provider-side
  test spend limit before enabling the live command. Supply the local port,
  key, model, and voice in the test environment and activate the explicit flag:

  ```bash
  TLDW_OPENROUTER_TTS_SMOKE=1 python -m pytest -q -rP -m external_api \
    tldw_Server_API/tests/TTS_NEW/integration/test_openrouter_tts_live.py
  ```

  No test credential or approved budget means the live result remains pending.
  A mocked success, configured catalog result, or direct provider call does
  not qualify. Record date, dev/implementation SHA, backend, model, voice,
  audio format, byte count, and verified status without attaching audio.
- [x] **Document and commit the offline implementation.** Record how to run, how to tell a skip from a
  verified result, and what receipt details to retain. Run Bandit on any
  added code and commit `test(tts): add opt-in OpenRouter gateway certification`.

## Final verification

- [x] Verify the four stage success criteria on the V2 branch: 605 backend
  tests including legacy routing, 597 WebUI tests on rerun, and the Chromium
  preference flow. The four sign-out and Settings suites also passed in
  isolation. One concurrent WebUI run had two failures, including a
  logged-in rendering assertion in the Settings fixture.
- [x] Check whitespace, canonical Backlog format, scoped Ruff and ESLint,
  and Bandit. The 12 pre-existing UI typecheck diagnostics were unchanged.
  Bandit reported no findings in changed runtime code; its low-severity
  test-only matches are fake credential-scope strings.
- [x] Record the independent final review and Stage 4 receipt separately.
  Added red/green coverage for the three important review findings: stale
  Playground defaults after Settings Save, hidden storage cleanup failures
  on explicit removal, and dropped options on explicit gateway synthesis.
  Deferred one minor first-use issue: a new backend selection during
  static-only discovery may require choosing its model manually.

**Rebase verification (2026-12-10).** Replayed all 12 V2 commits onto
`dev` at `abf356d739`. Resolved conflicts in the ADR index, PlaygroundChat,
TldwAuth, and Watchlists without dropping upstream timeline support, logout
cache invalidation, or typed routes. The TTS decision moved to ADR-152 and later to ADR-309. Its
rationale is unchanged. Fixed a cookie logout fixture that could release
its mock before the request began.

- 606 offline backend tests passed. The opt-in live request was not rerun;
  the Stage 4 receipt records the exact pre-rebase snapshot it verified.
- 650 WebUI tests passed and the Chromium preference flow passed. The one
  WebUI failure, `voice-conversation.cross-surface.contract.test.ts`, also
  fails on clean `dev` because the upstream runtime error handler moved into
  the shared voice chat hook.
- Scoped Ruff and ESLint passed; Bandit found no issues in changed Python
  runtime files. Its test-only B106 findings are synthetic scope strings.
  All 32 WebUI typecheck diagnostics also occur on clean `dev`.

A future PR still requires the requester's Change summary and the normal
protected merge flow.

**Follow-up on draft PR #4474.** On reconnect, retry an unavailable owner and
retire drafts and previews from the old scope when a verified owner becomes
available. Reopening Settings captures a fresh save snapshot rather than
initializing from an older query-cache entry. Speech Playground offers a
retry after a failed initial catalog load without dropping the narration.
Browsers without Web Locks keep choices for the current session only;
durable writes still require the same conditional update. Sign-out and reset
warn when they could not verify durable cleanup. [ADR-309](../../ADR/309-browser-tts-selection-ownership.md)
still governs ownership and durable storage. No new ADR is needed for these
recovery fixes.

Verification: 662 UI tests passed; the one remaining failure reproduced
on clean `dev`. The mocked Chromium preference flow, production and strict
WebUI typechecks, scoped and shared UI lint, Backlog checks, and runtime Bandit
passed. No live provider probe was rerun.
