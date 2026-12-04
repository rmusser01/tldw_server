# TTS Gateway V2 Implementation Plan

> **For agentic workers:** Use superpowers:executing-plans for inline work or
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

**Base** `b57e7aa8d5ef66c5ff7fb846c03559a43d5d9fa0` on `origin/dev`,
including PR #2751. The gateway catalog, config, and API baseline passed all
174 tests on Python 3.12.13.

## Global constraints

- Maintain explicit backend identity, exact model and voice IDs, and config-first
  model and voice authorization. Metadata is read within the existing credential
  and config-scoped catalog. HTTP egress, BYOK, streaming fallback, and buffered
  conversion use the existing contracts.
- Discovery reuses one bounded public API response per refresh. Parse OpenRouter
  metadata only from its official built-in speech model list. Named gateways
  accept admin metadata overlays and continue model-ID discovery.
- Voice metadata limits are 1,000 entries and 512 characters per ID. Keep the
  existing 1 MiB catalog and 1,000-model bounds.
- Model selection memory is local and versioned, with 64 backend entries per
  account/server and surface. Use current authorization to restore a selection.
- Standard tests use mocks. Live certification sends at most 100 characters
  through one buffered POST with fallback disabled and no synthesis retry.
- Read `apps/tldw-frontend/AGENTS.md` before changing browser fixtures. Use the
  shared UI package for both WebUI and extension behavior. Run Python via the
  project virtual environment and UI tests with the Bun workspace and Node 20.

**ADR check** No new ADR is required for the additive catalog projection and
local selection memory. [ADR-011](../../ADR/011-audio-api-semantics.md) governs
Audio API auth and routing, [ADR-026](../../ADR/026-security-outbound-egress-and-ssrf-policy.md)
governs provider egress, and [ADR-047](../../ADR/047-per-user-audio-preset-ownership.md)
governs server-owned presets. Keep application settings and local history within
their existing storage boundaries.

## Stage 1. Discover OpenRouter voices and preserve admin overlays

**Status** Not started.

**Success criteria** One official OpenRouter model refresh exposes safe voice
choices for authorized models. Configured lists override discovery, including
explicit empty lists. Both Settings and Speech Playground offer the appropriate
listed and manual-entry controls.

**Files**

- Backend: `tldw_Server_API/app/core/TTS/gateway_catalog.py`, `gateway_config.py`,
  and `tts_service_v2.py` in the same directory. Use the existing
  `tldw_Server_API/app/api/v1/endpoints/audio/audio_tts.py` projection.
- UI: `apps/packages/ui/src/services/tldw/audio-providers.ts` and the
  `components/Option/Settings/TTSModeSettings.tsx`,
  `components/Option/Speech/TtsVoiceTab.tsx`, and
  `components/Option/Speech/VoicePickerModal.tsx` surfaces under
  `apps/packages/ui/src/`. Pass the selected model's metadata from
  `SpeechPlaygroundPage.tsx`. Scope requests in
  `apps/packages/ui/src/hooks/useTtsProviderData.ts` and the Settings queries.
- Tests: `test_tts_gateway_catalog.py`, `test_tts_gateway_config.py`,
  `test_tts_gateway_properties.py` under `tldw_Server_API/tests/TTS_NEW/unit/`,
  `tldw_Server_API/tests/TTS_NEW/integration/test_tts_gateway_endpoints.py`,
  and adjacent UI tests for provider normalization, Settings, and voice controls.

**Interfaces** `GatewayCatalogResult.models` stays a tuple of exact IDs.
`GatewayCatalogResult.model_metadata` adds a read-only
`Mapping[str, GatewayModelMetadata]`, with `voices: tuple[str, ...] | None`.
An optional `model_capabilities[model].voice_catalog` carries
`source: configuration | openrouter | unavailable`,
`freshness: configured | fresh | stale | unavailable`, and
`fetched_at: number | null` in Unix seconds. Add
`allows_manual_voice: boolean` next to the existing `requires_freeform_voice`.

- [ ] **Add failing tests.** Extend the existing `FakeClock` and
  `afetch_json` fixture with an official OpenRouter spec. For the primary case,
  use `{"data": [{"id": "vendor/tts", "supported_voices": ["Guide", "guide", "Guide"]}]}`.
  Assert `result.model_metadata["vendor/tts"].voices == ("Guide", "guide")`.
  Add cases for null and malformed lists, overflow, stale expiry, credential
  rotation, config generation, and an unauthorized model. Use identical upstream
  data for a named gateway and an OpenRouter base URL override and expect model
  IDs only. Cover omitted versus empty overlays through YAML and typed config,
  and verify both existing voice catalog response formats on the API.
- [ ] **Verify RED.** The catalog type lacks metadata and the gateway voices
  endpoint currently contains configured voices only.

  ```bash
  source .venv/bin/activate
  python -m pytest -q tldw_Server_API/tests/TTS_NEW/unit/test_tts_gateway_catalog.py \
    tldw_Server_API/tests/TTS_NEW/unit/test_tts_gateway_config.py \
    tldw_Server_API/tests/TTS_NEW/integration/test_tts_gateway_endpoints.py
  ```

- [ ] **Extend the snapshot and config projection.** Parse one immutable
  discovered model record per accepted ID and retain the first exact duplicate.
  Reuse the current LRU entry and authorization filter to expose only allowed
  records. Gate metadata on `spec.backend_id == "openrouter"`, the
  `build_gateway_url` result being `https://openrouter.ai/api/v1/models`, and
  `dict(spec.discovery_query) == {"output_modalities": "speech"}`. Give
  `ModelOverlay.voices` a default of `None` to distinguish it from `()`.
  Preserve these values in `model_dump`, config generation, and fallback tests.
  Reject blank/control-character/oversized IDs without normalizing valid case.
  Parse optional metadata separately from the model envelope.

  ```python
  configured = overlay.voices if overlay is not None else None
  discovered = metadata.voices if metadata is not None else None
  choices = configured if configured is not None else (discovered or ())
  allows_manual_voice = not bool(configured)
  ```

  Project the configured default ahead of the list when allowed by the current
  config rules, within the catalog's voice bound. Preserve the existing
  `requires_freeform_voice` meaning.
  Keep nonempty configured voice lists enforced by `gateway_preflight.py`
  and `gateway_execution.py`. Discovery supplies suggestions only.
- [ ] **Wire and verify the UI.** Extend `normalizeModelCapabilities` for the
  two optional fields and accept existing responses without them. In tests,
  render a discovered catalog with manual entry enabled, type a mixed-case ID,
  and assert preview receives that exact ID. Render a configured list with
  manual entry disabled and assert the input is absent. Let the user switch
  between a labeled catalog select and a labeled manual input where supported.
  Preserve manual input during a catalog refresh. Use an opaque scope from
  `resolveRecipePersistenceOwnerView()` and a local connection generation in
  the catalog query keys. Retire the generation on the existing config and
  principal-change events, including when no stable owner is available. Skip
  previous-data placeholders across scopes and ignore late results from a
  retired backend, model, or scope. Assert in `useTtsProviderData.test.tsx`
  that a pending query from account A cannot populate account B. Re-run the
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

- [ ] **Document and commit.** Update
  `Docs/STT-TTS/TTS-SETUP-GUIDE.md` and `Docs/API-related/TTS_API.md` with
  list precedence and manual-entry behavior. Run Bandit on the touched Python
  modules, review the diff, and commit `feat(tts): discover OpenRouter voices`.

## Stage 2. Compare published speech rates

**Status** Not started.

**Success criteria** The comparison ranks fresh USD character rates on a
common basis. It shows unit, source, and freshness. Zero, missing, mixed, and
stale prices remain distinguishable at both the API and UI.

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

**Interfaces** `ModelOverlay.price` accepts an admin tariff
`{currency: "USD", basis: "input_character" | "input_token" | "audio_second",
rate: string, per: 1 | 1000 | 1000000}`. Missing inherits discovery, null
suppresses it. `model_capabilities[model].pricing` adds the tariff fields and
`status: comparable | incomparable | unknown`,
`source: openrouter | configuration | unavailable`,
`freshness: fresh | stale | configured | unavailable`,
`fetched_at`, `fresh_until`, and `stale_until` in Unix seconds or null, and an
optional fixed reason code.
No tariff fields are required for unavailable pricing. TypeScript's normalizer
validates the same enum and numeric bounds before forwarding a quote.

- [ ] **Add failing tests.** Use these inputs with a genuine speech row
  (`architecture.output_modalities: ["speech"]`):

  ```python
  # Catalog fixture cases and exact expected public status.
  rates = [
      ({"prompt": "0.000015", "completion": "0"}, "comparable"),
      ({"prompt": "0", "completion": "0"}, "comparable"),
      ({"prompt": "0.000001", "completion": "0.00002"}, "incomparable"),
      ({"prompt": "0.000015", "completion": "0", "request": "0.01"}, "incomparable"),
      ({"prompt": "NaN", "completion": "0"}, "unknown"),
      ({"prompt": "0.000015"}, "unknown"),
  ]
  ```

  Assert the first result has unit USD per input character and the zero rate
  stays `"0"`. Test exponent-form and oversized prices, negative and conditional
  charges, optional future charge keys, ordinary text/audio model rows, null and
  omitted overlays, and stale cache projection. For the UI, assert the first
  rate displays as USD 0.015 per 1,000 characters, a 2-character Unicode input
  such as `"A😀"` uses two code points, and unknown rates never render as free.
- [ ] **Verify RED.** Run the Stage 1 backend and UI checks with the new cases.
  They fail before pricing appears in the model capabilities and UI.
- [ ] **Implement conservative pricing.** Use bounded fixed-point rate strings
  validated before constructing `Decimal`: at most 32 characters, no sign or
  exponent, and at most 12 fractional digits after dividing by `per`. Cap the
  normalized per-unit amount at USD 1,000. Reject booleans and raw floating-point
  inputs. Serialize with fixed decimal notation. Keep the admin object atomic
  and use `"price" in overlay.model_fields_set`; serialize nested overlay fields
  with `exclude_unset=True` in the config round trip and generation input so
  omitted values retain their meaning. Add a regression for `to_dict()` and the
  `GatewayConfig` normalization path.

  ```python
  if overlay is not None and "price" in overlay.model_fields_set:
      # An explicit null is an intentional suppression.
      effective_price = admin_quote(overlay.price)
  else:
      effective_price = metadata.pricing if metadata is not None else None
  ```

  Store the sanitized pricing record with the same authorized model metadata.
  Map official OpenRouter simple speech tariffs to character rates when prompt
  and completion are valid, completion is zero, and any recognized additional
  charge is zero. Treat nonzero completion, conditional tariffs, and unknown
  charge fields as incomparable. Use fixed reason codes such as
  `additional_charge` and `ambiguous_unit`, never raw vendor objects or text.
  Config-only per-token and per-second tariffs may show their stated units.
  Use the discovery cache deadlines for live pricing, with
  `configured` and null discovery timestamps for admin rates.
- [ ] **Render and verify.** Reuse the Speech Playground comparison region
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
- [ ] **Document and commit.** Document the rate schema and quotes in
  `Docs/API-related/TTS_API.md` and a quoted YAML config example in
  `Docs/STT-TTS/TTS-SETUP-GUIDE.md`. Run scoped Bandit, UI typecheck, and
  lint. Commit `feat(tts): compare published gateway speech rates`.

## Stage 3. Remember selections per backend and owner

**Status** Not started.

**Success criteria** Switching A → B → A restores a valid backend selection
including fallback choice. Settings only saves on Save. Playground remembers
its own selection after reload and each account/server sees its own history.

**Files**

- Add `apps/packages/ui/src/services/settings/tts-backend-preferences.ts` and
  `apps/packages/ui/src/services/settings/__tests__/tts-backend-preferences.test.ts`.
  Use `local-bucket.ts` for bounded local persistence.
- Wire `TTSModeSettings.tsx`, `SpeechPlaygroundPage.tsx`,
  `TtsAdvancedTab.tsx`, `apps/packages/ui/src/hooks/useTtsProviderData.ts`,
  and explicit account clearing in
  `apps/packages/ui/src/services/tldw/TldwAuth.ts` and
  `apps/packages/ui/src/store/connection.tsx`. Extend their existing tests.
  Keep `apps/packages/ui/src/services/tts.ts` global Settings consumers compatible.
- Add a deterministic flow to
  `apps/tldw-frontend/e2e/workflows/tier-2-features/speech-playground.spec.ts`.
  Seed existing auth fixtures and use route mocks for the two backend catalogs.

**Interfaces** `TtsBackendSelection` holds `backend` (canonical ID or internal
`legacy` key), `model`, `voice`, `voiceMode: catalog | manual`, `format`,
and `allowFallback`. `restoreTtsBackendSelection(saved, defaults, capability)`
is pure and returns a single reconciled selection. The local adapter uses the
existing `resolveRecipePersistenceOwnerView()` opaque account/server locator
and authorization revision. Use distinct keys for `settings` and `playground`.
The auth/config revision guards an operation. The stable owner locator keys
stored history across reloads.

- [ ] **Add failing tests.** Test a saved selection such as
  `{backend:"openrouter", model:"Vendor/Exact", voice:"Guide", voiceMode:"catalog",
  format:"mp3", allowFallback:false}`. Assert a matching selection restores
  exactly, an unauthorized model resets model-dependent values, and a manual
  case-sensitive voice persists only where manual entry is allowed. Test old
  versions, one malformed row, oversized input, 65 records, quota rejection,
  legacy round-trips, late catalog resolution, and logout/server switching
  during a pending read and write. In Settings test switch-without-save and then
  Save. In Playground test reload, apply a saved preset for an explicit render,
  and assert shared TTS defaults are unchanged by a local switch.
- [ ] **Verify RED.** From `apps/packages/ui` run:

  ```bash
  bun run test src/services/settings/__tests__/tts-backend-preferences.test.ts \
    src/components/Option/Settings/__tests__/TTSModeSettings.test.tsx \
    src/components/Option/Speech/__tests__/SpeechPlaygroundPage.render.test.tsx \
    src/hooks/__tests__/useTtsProviderData.test.tsx
  ```

- [ ] **Implement the local store and selection rules.** Use the existing
  storage bucket and owner resolution used by local prompt ownership. Persist
  `{version:1, entries:[...]}` as one bounded keyed record per owner and surface.
  Cap the encoded record at 256 KiB and individual model/voice IDs at 512
  characters. Keep latest-use order and evict the oldest entries first. Validate
  shape before use. Use the existing per-record lock for merge/read/write and
  guard the mutation with the captured owner generation. For an unavailable
  owner, keep session memory only and clear it on the next authority change.
  On a user-driven account removal or onboarding reset, capture the outgoing
  owner before clearing credentials, retire pending selections, and remove
  only that owner's two history records. Ordinary session refresh and account
  switching do not purge durable history.

  ```typescript
  const owner = await resolveRecipePersistenceOwnerView()
  if (!isCurrent(generation)) return
  const scopedKey = owner ? JSON.stringify([owner.ownerId, surface]) : null
  ```

  Keep authorization revisions in memory, with no tokens in stored records.
  Reuse the catalog scope from Stage 1 for async read and commit guards.
  Defer reconciliation if the authorized catalog is
  temporarily unavailable. A successful catalog lookup can replace invalid
  members of the current draft. It must not overwrite a newer draft or delete
  stored selections after a failed request. Retain exact valid model and voice
  IDs, restore defaults when the model disappears, and use the existing
  response-format resolver and server fallback availability.
- [ ] **Connect Settings and Playground.** Replace the unconditional defaults
  write in `handleTldwBackendChange` with capture-and-restore in one form update.
  Persist its draft selection map only after `setTTSSettings` succeeds and the
  owner is current. Store the gateway fallback choice in this scoped draft and
  pass it into Settings preview. Keep drafts on save failure and show the existing
  error feedback. A failed history write cannot make the current form unusable.
  Seed Playground from the same owner's saved defaults once per scope. Apply
  the legacy defaults for existing behavior, and only migrate a legacy
  selection into a durable history row once its current owner is established.
  Keep
  the explicit backend selection in Playground state, since currently it is
  derived from `ttsSettings.tldwTtsBackend`. Immediately remember only intentional
  controls in its own bucket. Apply an explicit clip, render strip, or project
  preset to that render without updating the default history record. Audit the
  existing calls to `setTTSSettings` in Playground preset and current-selection
  handlers so model, voice, backend, format, and fallback changes use the
  Playground store. Send the same explicit synthesis overrides as before.
- [ ] **Verify and commit.** Re-run the RED suite and relevant TTS provider and
  render strip tests. Use the two-backend browser fixture to exercise switching,
  reload, discard/Save, and account/server changes. Run the browser case with
  `bunx playwright test e2e/workflows/tier-2-features/speech-playground.spec.ts
  --grep "remembers gateway selections"` from `apps/tldw-frontend`.
  Check that an older server
  omitting explicit backend support preserves legacy operation. Run UI
  typecheck and lint. Commit `feat(tts): remember backend selections per account`.

## Stage 4. Certify the normal OpenRouter TTS route

**Status** Not started. The harness is deterministic in CI. The live run requires
the designated isolated server and test credential.

**Success criteria** Opt-in execution performs one model discovery operation
and one short buffered synthesis through tldw. It verifies the requested and
producing backend, exact model/voice selection, native MP3 audio, and decodability.

**Files**

- Add `tldw_Server_API/tests/TTS_NEW/integration/test_openrouter_tts_live.py`
  with a transport-injected helper, mocked contract cases, and one opt-in
  `external_api` test.
- Extend `Docs/STT-TTS/TTS-SETUP-GUIDE.md` with the operator command and the
  explicit development server configuration. Record the result in the Stage 4
  Backlog task.

**Interfaces** `certify_openrouter_tts(client: httpx.Client, *, model: str,
voice: str) -> CertificationReceipt` uses a loopback tldw URL and a supplied
client timeout. The receipt includes timestamp, requested/actual backend, model,
voice, native format, bytes, and pass/failure category.

- [ ] **Add failing mocked tests.** Use HTTPX MockTransport with the existing
  testing policy. Record requests and verify fresh OpenRouter discovery
  precedes synthesis and that any failed discovery precondition produces zero
  POSTs. Include stale/config-only catalog, unexpected backend or fallback
  headers, invalid content type, invalid/truncated audio, and an upstream error.
  Prove network and decoder failures yield only status/category in the record.
- [ ] **Verify RED.** Run `python -m pytest -q -m "not external_api"
  tldw_Server_API/tests/TTS_NEW/integration/test_openrouter_tts_live.py`.
- [ ] **Build the harness.** Require `TLDW_OPENROUTER_TTS_SMOKE=1`,
  `TLDW_OPENROUTER_TTS_SMOKE_PORT`, `TLDW_OPENROUTER_TTS_SMOKE_SERVER_KEY`,
  `TLDW_OPENROUTER_TTS_SMOKE_MODEL`, `TLDW_OPENROUTER_TTS_SMOKE_VOICE`, and FFmpeg.
  Test the configured OpenRouter backend on a fresh isolated tldw server with a
  single allowed model, discovery enabled, and its test provider credential
  supplied via the existing config or secret mechanism. Do not warm the catalog
  on that server. Use a loopback client with environment proxy settings disabled.
  The client sends one
  `GET /api/v1/audio/tts/providers/openrouter/model-info` and checks fresh
  discovery, the chosen model, a live voice catalog that includes the selected
  voice, and native MP3. Configure the smoke model's default voice without a
  `voices` overlay so the voice catalog can prove live discovery.
  Then sends one `POST /api/v1/audio/speech`:

  ```python
  body = {
      "backend": "openrouter", "model": model, "voice": voice,
      "input": "This is a tldw speech check.",
      "response_format": "mp3", "stream": False, "allow_fallback": False,
  }
  ```

  Use one bounded HTTP request per step with redirects disabled and a 2 MiB
  response cap. The server uses its established bounded discovery policy and
  single-attempt speech transport. Check HTTP 200, `audio/mpeg`, MP3 signature,
  `X-TLDW-TTS-Backend: openrouter`, and `X-TLDW-TTS-Fallback-Used: false`.
  Decode the returned bytes using fixed FFmpeg argv, a timeout, and
  `-f mp3 -i pipe:0 -f null -`. Discard audio after decoding. Record only the
  receipt fields, without HTTP bodies, header dumps, credentials, or retry.
- [ ] **Verify offline, then run with the designated test credential.** Run
  the offline contract command again. Confirm the model/voice and provider-side
  test spend limit before enabling the live command. Supply the local port,
  key, model, and voice in the test environment and activate the explicit flag:

  ```bash
  TLDW_OPENROUTER_TTS_SMOKE=1 python -m pytest -q -m external_api \
    tldw_Server_API/tests/TTS_NEW/integration/test_openrouter_tts_live.py
  ```

  No test credential or approved budget means the live result remains pending.
  A mocked success, configured catalog result, or direct provider call does
  not qualify. Record date, dev/implementation SHA, backend, model, voice,
  audio format, byte count, and verified status without attaching audio.
- [ ] **Document and commit.** Record how to run, how to tell a skip from a
  verified result, and what receipt details to retain. Run Bandit on any
  added code and commit `test(tts): add opt-in OpenRouter gateway certification`.

## Final verification

- [ ] Verify the four stage success criteria. Run the touched-unit and API
  tests, shared WebUI settings/voice/compare tests, the preference browser flow,
  and legacy TTS request-routing tests.
- [ ] Run `git diff --check`, the canonical Backlog format check, clean
  typecheck/lint on the touched scope, and touched Python Bandit. Record the
  live result separately in the certification task.
- [ ] Record review evidence and commit stage results. A future PR follows
  the repository's human-written Change summary and normal protected merge flow.
