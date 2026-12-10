# Kokoro Voice Mixer — Design

Date: 2026-12-09
Status: Draft, awaiting approval

## Intent

Let people make their own Kokoro voice by blending existing Kokoro voices, and ship a set of ready-made blended voices ("starter mixes") by default. This is for people who don't like the stock Kokoro voices and don't want to record a sample for voice cloning.

The feature ports the functionality of [soundglade/kokoro-voice-mixer](https://github.com/soundglade/kokoro-voice-mixer) (MIT) into the WebUI. Saved mixes live on the server under the user's account, so they can be picked anywhere a voice can be picked, not just on the page where they were made.

## Background (what exists today)

- **How the reference mixer works.** It does no audio math itself. It builds a recipe string such as `af_nicole+af_aoede(0.2)` and sends it as the `voice` to a Kokoro server (Kokoro-FastAPI), which averages the voices' style arrays, weighting them by share. It allows up to 5 voices. The first voice is the "base voice": its language prefix decides pronunciation. It ships 22 named presets (`src/mixer/voices.ts`), each with a name, recipe, speed and sample line.
- **Our server says it accepts recipes, but they fail.** `kokoro_adapter.py` `_process_voice` (~line 1246) passes a recipe through unchanged "for Kokoro to handle":
  - ONNX backend: `kokoro_onnx.Kokoro.create` / `create_stream` assert that the voice name is in the voices file, so a recipe fails. Both methods also accept a raw `NDArray[np.float32]` style array.
  - PyTorch backend: the recipe is looked up as a single voice file by name and fails. `KPipeline` accepts a voice tensor directly. The `kokoro` package isn't installed locally, so verify this.
- **One catalog feeds the voice pickers.** `GET /api/v1/audio/voices/catalog` (`audio_tts.py` ~1664) is used by about 8 screens: chat read-aloud settings (`TTSModeSettings`), Audiobook Studio, the Research workspace, Persona defaults, the workflow editor, Audio Studio, and the Speech and TTS playgrounds. The catalog is global today (`tts_service.list_voices()`), although the endpoint already knows the principal. `VoicePickerModal` reads `GET /api/v1/audio/providers`, which also carries voice lists.
- **Per-user audio presets exist.** The `audio_presets` table lives in the per-user Media DB, with SQLite and Postgres support, soft delete, a unique active name per `(user, kind)`, and CRUD at `/api/v1/audio/presets` (ADR-047). `kind` is a plain `TEXT` column (no CHECK constraint); the API restricts it with a Pydantic `Literal["tts","stt","speech"]`.
- **Where voice cloning lives in the UI.** The Speech Playground (`/speech`) has an inspector panel. Voice cloning (`VoiceCloningManager`) is in its Advanced tab, reached from the Voice tab via `onOpenVoiceCloning`.
- **Language support.** Kokoro is wired for English only in our adapter (`en-us` / `en-gb` from the `a`/`b` voice prefix; validation allows `en`).
- **Kokoro only lists 9 voices.** With the shipped ONNX config, the adapter knows only the 9 voices hard-coded in `KokoroAdapter.VOICES`. `_load_dynamic_voices()` can't read the `.bin` bundle, which actually holds 54 voices, 28 of them English. Any other ID is silently swapped for `af_bella` by `map_voice`: `_process_voice("af_nicole")` returns `af_bella`.
- **Validation rejects recipes and `mix:` IDs today.** `tts_validation._validate_voice` requires `^[a-zA-Z0-9_-]+$` for known providers, including Kokoro. It runs twice: once as a generic pass (`provider=None`) at the start of `_prepare_generate_speech_request`, before `custom:` enrichment, and again per provider. So `af_bella(2)+af_sky(1)` fails validation before it ever reaches the adapter.
- **Not every caller of `generate_speech` passes `user_id`.** Callers that do: the `/audio/speech` endpoints, the TTS and audiobook job workers, Research workspace outputs, Audio Studio, Persona live TTS, reading, realtime, speech chat. Callers that don't: the Workflows `tts` and `multi_voice_tts` adapters, `voice_assistant.py` (2 calls), `outputs_service.py` and `Audio/streaming_service.py`.
- **Installed bundle verified.** `models/kokoro/onnx/voices-v1.0.bin` holds 54 voices of shape `(510, 1, 256)`, `float32`. The 28 English voices are `af_{alloy,aoede,bella,heart,jessica,kore,nicole,nova,river,sarah,sky}`, `am_{adam,echo,eric,fenrir,liam,michael,onyx,puck,santa}`, `bf_{alice,emma,isabella,lily}` and `bm_{daniel,fable,george,lewis}`. A PyTorch `models/kokoro/voices/` folder also exists.
- **Some pickers reset unknown voices.** The TTS Playground (`TtsPlaygroundPage.tsx` ~397) and the Research workspace (`useAudioTtsSettings.tsx` ~410) replace a selected voice that isn't in the catalog with the first voice listed.

## Goals

0. **Kokoro offers every installed English voice.** Kokoro's voice list comes from the installed voice file (28 English voices in `voices-v1.0.bin`), not from the hard-coded 9. The user chose this on 2026-12-09.
1. **Working blends on the server.** Any Kokoro request may use a recipe as its voice, on both backends, in all three generation paths: complete, streaming and alignment.
2. **Saved mixes per user.** Create, rename, edit, delete and list mixes. A mix is a name, 1–5 weighted Kokoro voices and a suggested speed.
3. **Mixes are voices everywhere.** Saved mixes and starter mixes appear in Kokoro's voice list in the voice catalog and in the providers response. Any screen that lists Kokoro voices can pick them with no per-screen changes.
4. **Starter mixes ship by default.** They are available to every user without setup.
5. **A mixer in the Speech Playground.** Pick up to 5 voices, set each voice's share, choose a base voice, preview, "Surprise me", and save as a named mix. Starting from a starter mix or one of your own mixes is supported.

## Non-goals

- Mixing across providers. Blending only works within Kokoro's shared style space.
- Non-English Kokoro voices. The adapter only handles English today; adding languages is separate work.
- Sharing mixes between users, or admin-published org-wide mixes.
- Subtraction or other blend operators beyond weighted sums (Kokoro-FastAPI's `-` syntax).
- Exporting the blended style array as a file.
- A "takes" history like the reference app's. The Speech Playground already has render history.

## Anti-goals (would count as failure even if it technically works)

- A mix that silently stops working, or silently changes, in a screen where it was chosen because the user deleted it.
- Mixes that only appear on the mixer page. The point is "usable everywhere".
- Breaking existing plain Kokoro voice IDs or existing API callers.

## Approaches considered

- **A. Mixes become Kokoro voices (chosen).** Mixes are stored per user. The catalog lists the user's mixes and the starter mixes as Kokoro voices with `mix:` IDs, and the server resolves an ID to its recipe at speak time. Mixes appear in every picker that reads the catalog. Editing a mix reaches everywhere it's used, because screens store the ID, not the recipe. Cost: the catalog response becomes per-user.
- **B. Mixes become audio presets only.** The least server work, but only the Speech and STT playgrounds read presets. Other screens would each need wiring and would store raw recipes, so edits wouldn't reach them. Rejected: it doesn't deliver "usable everywhere".
- **C. Bake each mix into a voice file next to cloned voices.** Reuses the `custom:` plumbing, but that registry is built around uploaded audio clips (duration, upload quotas, file checks reconciled against disk), and every edit would mean re-baking. Rejected.

The user chose **A** (2026-12-09).

## Design

### 0. Voice discovery (server, Kokoro adapter)

- **ONNX:** after the model loads, read the voice names from the loaded bundle (the keys of `kokoro_instance.voices`). Keep the English ones (`a*` / `b*`) and merge them with the static `VOICES` metadata. Voices without static metadata get a derived name and gender from the ID: `af_nicole` becomes "Nicole", female, `en-us`.
- **PyTorch:** list the `.pt` files in `voice_dir` when it is configured. Otherwise, list the known English voice IDs of the configured Kokoro release; these download on demand. The builder should verify the list against the `hexgrad/Kokoro-82M` repo.
- This discovered list is the single source of truth for which voices the catalog shows, which IDs pass through `_process_voice`, and which voices recipes and saved mixes are validated against.
- `map_voice` keeps its generic aliases (`female`, `british_male`, …) and its fallback for unknown names, so existing API callers aren't broken. It no longer triggers for real voice IDs. Log a warning when the fallback is used. (Designer's call.)

### 1. Recipe blending (server, Kokoro adapter)

- **Recipe grammar** (compatible with Kokoro-FastAPI and the reference mixer): `voice[(weight)]` terms joined by `+`, for example `af_nicole+af_aoede(0.2)` or `af_bella(2)+af_sky(1)`. A term without a weight has weight 1.
- **Validation:** 1–5 terms, no duplicate voices, every voice is a known Kokoro voice, every weight is a finite number greater than 0. Invalid recipes produce a clear 4xx validation error, never a 500.
- **Blending:** `style = Σ(wᵢ · styleᵢ) / Σwᵢ` over the voices' style arrays. This is the weighted mean the reference mixer's README describes Kokoro doing.
- **Base voice:** the first term. It decides language and pronunciation (`_get_language_from_voice`, `_get_kpipeline_lang_code`).
- **Backends:** one helper resolves a voice string to whatever the backend accepts. A plain voice ID is returned as is. A recipe becomes a blended `np.ndarray` (ONNX) or a tensor (PyTorch). Every generation path uses this helper.
- Fix the `_process_voice` check (`"+" in voice and "(" in voice`), which wrongly sends weightless recipes like `af_bella+af_sky` to `map_voice`.
- No caching: a blend is at most 5 arrays of shape ~510×256, which is negligible next to inference.

### 2. Saved mixes (server, storage + API)

- **Storage (builder's call, recommended):** reuse the `audio_presets` table with a new kind, `voice_mix`. This gives ownership, soft delete, unique names, Postgres support and CRUD with no new table or migration. Add `"voice_mix"` to `AudioPresetKind`. For this kind, the `config` must be:
  ```json
  {"provider": "kokoro", "voices": [{"id": "af_nicole", "weight": 1.0}, {"id": "af_aoede", "weight": 0.2}], "speed": 0.9}
  ```
  It is validated on create/update with the same rules as recipes (§1). The order of `voices` is meaningful: the first entry is the base voice.
- **Keep mixes out of preset lists:** the existing preset pickers (Speech/STT playgrounds) must not show `voice_mix` rows as presets. Check how the UI lists presets without a `kind` filter, and the `validate` endpoint's per-kind behavior.
- **IDs:** a user mix is `mix:<preset_id>`. A starter mix is `mix:starter-<slug>`. Preset IDs never start with `starter-`, so the two can't collide, and one pattern covers both: `^mix:[A-Za-z0-9_-]{1,100}$`. There is deliberately no second colon, so nothing that splits on `:` is surprised.
- For `kind="voice_mix"`, reject `is_default=true`, and make the `validate` endpoint check the mix's voices against the discovered voice list instead of running the TTS gateway preflight.

### 3. Resolving `mix:` voices at speak time (server, TTS service)

- In `tts_service_v2`, where the user is known (the same place `custom:` voices are resolved), replace a `mix:` voice with its recipe before the request reaches the adapter.
  - A starter mix resolves from the built-in list.
  - A user mix resolves from the user's `audio_presets`, **including soft-deleted rows**. A deleted mix disappears from pickers but keeps speaking wherever its ID is still stored (chat read-aloud settings, saved workflows, API callers).
  - Pickers that reset unlisted voices (TTS Playground, Research workspace) will switch away from a deleted mix the next time they open. This is accepted rather than patched per screen. The mixer's delete confirmation must say so plainly ("Screens using this mix may switch to another voice"), so the change isn't silent. (Designer's call.)
  - An unknown ID, or another user's ID, gives a clear 4xx error.
- **Order matters.** Resolve `mix:` to a recipe *before* the generic validation pass in `_prepare_generate_speech_request`, so validation only ever sees recipes and plain IDs. Then widen `_validate_voice` so that, for Kokoro (and the generic pass), it accepts the recipe grammar from §1. Full recipe checks (known voices, at most 5 terms, positive weights) stay in the adapter, which knows the voice list. Nothing may treat `mix:` or recipes as clone or `custom:` semantics.
- **Thread `user_id` to callers that lack it.** The Workflows `tts` and `multi_voice_tts` adapters, `voice_assistant.py`, `outputs_service.py` and `Audio/streaming_service.py` must pass the acting user's ID. Without it a *user* mix can't be resolved there; starter mixes work regardless. If a caller truly has no user, a user `mix:` ID gets a clear 4xx error, never a silent fallback.
- **Outside a request** (job workers), resolution opens the user's Media DB with the same factory `get_media_db_for_user` uses, so the Postgres-backed Media DB works too.
- The mix's stored speed is **not** applied when a mix is used through another screen; that screen's own speed setting applies. The stored speed is the mixer's suggested default. (Designer's call; see below.)

### 4. Mixes in the catalog (server)

- `GET /api/v1/audio/voices/catalog` and `GET /api/v1/audio/providers` add entries to Kokoro's voice list. Starter mixes are always added; the requesting user's active (non-deleted) mixes are added when a user is known. Each entry looks like `{id: "mix:…", name: "<mix name>", language: <base voice language>, description: "Mix of …", kind: "mix", starter: true|false}`. The extra fields are additive, so existing clients ignore them.
- These endpoints must not be cached across users.
- Label starter entries so they can't be confused with a user's mix of the same name, for example "Grace · starter".
- Starter mixes are always listed. Kokoro still only appears in the catalog when it is configured and available.

### 5. Starter mixes (server data)

- A small constant list in the TTS core (for example `tldw_Server_API/app/core/TTS/kokoro_starter_mixes.py`): slug, name, voices with weights, speed and a sample line.
- Seed it from the reference mixer's English presets: Grace, Kate, Emily, James, Matthew, Ben and Santa. Five are true blends; Ben and Santa are single named voices. Credit the source (MIT) in the module docstring and in the docs.
- Filter at runtime: a starter mix whose voices aren't all present on this server (per §0) isn't listed, and its `mix:` ID returns a clear 4xx error.
- Read-only. Users who want to change one use "Duplicate", which creates a user mix.

### 6. Mixer UI (WebUI, Speech Playground)

- **Placement:** a "Voice mixer" section in the Speech Playground inspector's Advanced tab, beside voice cloning. A "Mix a voice" link on the Voice tab is shown when the provider is Kokoro and opens it, using the same pattern as `onOpenVoiceCloning`.
- **Controls:**
  - Add a voice from the Kokoro voices the server lists. Mix entries are excluded, so no mixes of mixes.
  - Up to 5 voices, each with a share slider. Shares are shown as percentages totalling 100 (largest-remainder rounding, as in the reference app).
  - Mark the base voice. Removing the base voice promotes the next one.
  - Speed slider, 0.6–1.3, step 0.05, default 0.9.
  - "Surprise me" makes a random 2–3 voice mix.
  - Preview speaks the sample text using the **recipe** directly, so nothing needs saving first.
  - Save / Save as new / Rename / Delete. A delete confirmation explains that the mix will still work where it's already in use.
- **Mix list:** "Starter mixes" (read-only; Use / Duplicate) and "My mixes" (Use / Edit / Delete). "Use" sets the current voice to the `mix:` ID.
- **Text sketch:**
  ```
  ┌ Voice mixer ─────────────────────────────┐
  │ Name [ Grace            ]                │
  │ ★ af_nicole  ███████████████░░  83%  ✕   │
  │   af_aoede   ███░░░░░░░░░░░░░░  17%  ✕   │
  │ [+ Add voice]            [Surprise me]   │
  │ Speed ──●────── 0.90                     │
  │ [▶ Preview]   [Save]  [Save as new]      │
  ├──────────────────────────────────────────┤
  │ My mixes:      Grace · Narrator2  …      │
  │ Starter mixes: James · Emily · Matthew … │
  └──────────────────────────────────────────┘
  ```
- After saving or deleting, invalidate the voice catalog and providers queries so other pickers refresh.
- Use the existing i18n and locale sync conventions. Add accessible names for sliders and buttons.

### 7. Docs

- Update the TTS docs (`Docs/` user guide for Kokoro and the API reference): recipe syntax, `mix:` IDs, starter mixes, and the delete behavior.

## Decisions made by the designer (open to override)

- Storage reuses `audio_presets` (`kind="voice_mix"`) rather than a new table.
- Deleted mixes keep resolving where already in use (soft delete) but leave pickers. Screens that reset unlisted voices are not patched; instead, the delete confirmation warns about them.
- A mix's stored speed applies only in the mixer; other screens use their own speed.
- English Kokoro voices only. Starter mixes are seeded from the reference mixer's 7 English presets; more can be added later because they're just a list.
- Unknown voice names keep the existing silent fallback to `af_bella` (now logged) rather than becoming errors, for API compatibility.
- The mixer lives in the Speech Playground inspector beside voice cloning; there is no new page.
- Starter mixes are read-only, with "Duplicate" to customize.
- Up to 5 voices per mix, matching the reference app.

## Left to the builder

- The exact helper locations and names, and how the TTS service gets the user's Media DB handle for `mix:` resolution. Follow how `custom:` voices are resolved.
- How the PyTorch path loads individual voice tensors for blending (`KPipeline.load_single_voice` or our `voice_dir` `.pt` files).
- Exact catalog entry field names beyond `id`/`name`, kept additive.
- Mixer component layout details, within the existing inspector styling.

## Delivery order

Ship in three independently useful stages:

1. **Server blending.** Voice discovery (§0), recipe blending (§1) and validation fixes. This alone fixes the silent Bella swap and makes recipes work for API callers.
2. **Mixes as voices.** Saved mixes (§2), `mix:` resolution and `user_id` threading (§3), the catalog overlay (§4) and starter mixes (§5).
3. **Mixer UI** (§6) and docs (§7).

## Testing

- Unit: voice discovery from a fake bundle (English filter, derived metadata, merge with static `VOICES`); starter-mix runtime filtering; recipe parsing and validation (good and bad cases); weighted-mean math against hand-computed arrays; base-voice language selection; `mix:` resolution covering starter, own, soft-deleted, unknown and another user's ID.
- Integration: create/update/delete a `voice_mix` via `/api/v1/audio/presets`; the catalog includes starter mixes plus only the caller's own mixes; `/audio/speech` with a recipe and with a `mix:` ID on a mocked Kokoro backend.
- Real-model check: one integration test speaks a recipe through the actual ONNX bundle and produces non-silent audio, skipped when the model files are absent. The current breakage went unnoticed because every Kokoro test mocks the backend.
- Validation: recipes and `mix:` IDs pass both validation passes; malformed ones (`mix:../x`, 6 terms, `af_bella(-1)`, `af_bella(nan)`) are rejected with a 4xx error.
- UI (Vitest): the mixer's share math (percentages total 100, base promotion), save/delete flows, preview sending the recipe, and the catalog query being invalidated after a save.
