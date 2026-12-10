# Audio Studio AudioMass Implementation Plan

> **For agentic workers** Use superpowers:executing-plans for inline execution, or superpowers:subagent-driven-development when delegation is authorized. Track each step with its checkbox.

**Goal**

Ship an opt-in AudioMass editor for one saved Narration chapter, Podcast segment or Briefing section at a time, with editable saves, reviewable mixdowns and explicit Ready exports.

**Architecture**

The WebUI hosts a pinned AudioMass fork in an opaque sandbox and sends it scoped audio and edit state over a private port. Audio Studio owns saved revisions, audio files, Ready selections and export review. Its existing Jobs worker assembles a WAV from the inputs captured at admission.

**Tech stack**

Next.js Pages Router and standalone image, React and TanStack Query, Web Audio and MessageChannel, FastAPI and Pydantic, Collections on SQLite and PostgreSQL, AuthNZ quota reservations, WorkerSDK, FFmpeg, Vitest, Playwright and pytest.

**Spec and ADR assessment**

Implement the approved [section-editing design](../../Design/2026-12-10-audio-studio-audiomass-fork.md). The maintainer approved per-export omissions and operator-managed archive cleanup on 2026-12-10. ADR required. [Proposed ADR-157](../../ADR/157-audio-studio-section-editing-and-ready-mixes.md) covers the durable browser/server and persistence boundary. [ADR-003](../../ADR/003-jobs-vs-scheduler-default.md) governs export Jobs and [ADR-020](../../ADR/020-db-management-per-user-paths-and-content-backend.md) governs per-user storage and content DB selection. Follow the existing quota and file publication patterns. [Native quota precedent](../../ADR/070-native-chat-retained-byte-quota-authority.md) · [File publication precedent](../../ADR/118-file-artifact-job-handoffs.md) · [API type generation](../../ADR/069-frontend-api-contract-package.md)

## Global constraints

- Vendor AudioMass at `21f5ee1362a47be6f0dbe6e4969a15e43d21b044`. Ship the reviewed runtime asset list with its MIT and applicable third-party notices. Use the existing editor and mixer. Keep upstream network features, standalone session handling, extra codecs and unqualified assets out of the runtime.
- One active saved section per editor. Limit the timeline to five minutes, eight tracks, 64 clips and 64 MiB per source file. Accept mono or stereo 16- or 24-bit PCM WAV as an import. Use a 48 kHz integer-frame timebase, 256 MiB of unique live decoded audio, 128 MiB of additional history and a 512 MiB estimated operation peak. Load one source at a time.
- Browser mix output is **48 kHz, stereo, 16-bit PCM WAV**. Preserve exact compatible mix frames in project export. Selected generated takes follow server quota and RIFF/WAV bounds. Keep a 120-second deadline per binary transfer and retain the current control-request deadline.
- Leave project revisions, legacy tracks/clips, speech generation, legacy rendering/export, Music, the extension and Audiobook compatibility on their existing paths. Multi-hour and whole-project editing, cross-section transitions, server-side effects and `.amss` interchange are follow-up work.
- Gate new editing and publication behind default-off `TLDW_AUDIO_STUDIO_SECTION_EDITOR_ENABLED`. Owner-scoped preview, downloads, Ready selection and export for existing section audio work without the editor. Enable the pilot in isolated qualification environments. Operator rollout follows the release checks in Stage 5.
- Start each implementation slice with its own Backlog.md task or an existing matching task. Link this plan and the ADR assessment. Activate the workspace virtual environment before Python tools and verify it meets the repository's Python 3.12+ requirement before running backend suites. Use `backlog-py` for task changes and update stage status after verification. Commit each reviewed slice with its tests and task record. Use normal commit hooks.

## File and contract map

| Area | Existing entry points | New files and responsibilities |
| --- | --- | --- |
| Web delivery | `apps/tldw-frontend/next.config.mjs`, `package.json`, `scripts/build-with-profile.mjs`, `pages/audio-studio.tsx`, `Dockerfiles/Dockerfile.webui` | `apps/tldw-frontend/vendor/audiomass/` holds pinned source, fork changes and the runtime list. `apps/tldw-frontend/scripts/prepare-audiomass.mjs` publishes allowlisted assets. |
| Shared WebUI | `apps/packages/ui/src/routes/option-audio-studio.tsx`, `components/Option/AudioStudio/{AudioStudioPage,AudioStudioSession,SpeechSections,ProjectSidebar,ArtifactOutput,RenderExportPanel}.tsx`, `generationPayload.ts`, `useAudioStudioJobs.ts`, `services/audio-studio.ts`, `hooks/useAudioStudioProjects.ts` under `apps/packages/ui/src/` | Add `sectionEditorBridge.ts`, `SectionAudioEditor.tsx` and `ReadyExportPanel.tsx` under the Audio Studio component directory. The Next wrapper supplies the editor URL to the shared route. |
| HTTP and persistence | `tldw_Server_API/app/api/v1/endpoints/audio/audio_studio.py`, `api/v1/schemas/audio_studio_schemas.py`, `core/DB_Management/Collections_DB.py`, `services/storage_quota_service.py` under `tldw_Server_API/app/` | `core/Audio_Studio/section_editor.py` validates manifests and coordinates edits. `core/Audio_Studio/section_audio_storage.py` owns WAV validation, staged bytes and cleanup. Collections owns SQL and transactions. |
| Ready Jobs | `tldw_Server_API/app/core/Audio_Studio/{jobs,jobs_worker,render}.py`, `core/Jobs/manager.py`, `core/TTS/audio_converter.py` under `tldw_Server_API/app/` | `tldw_Server_API/app/core/Audio_Studio/ready_export.py` builds the review, binds the Jobs request and assembles the approved WAV. |
| Operations | `tldw_Server_API/app/services/startup_cleanup_workers.py`, `Docs/Audio_Studio.md` | `Helper_Scripts/purge_audio_studio_section_audio.py` provides inspect and explicit apply for one archived project. |

### HTTP contract

Paths below are relative to `/api/v1/audio-studio/projects/{project_id}`. In the table, `S` stands for `/sections/{section_id}/editor`. Define these in the existing Pydantic schemas and regenerate the committed OpenAPI path union and fingerprint whenever routes or schemas change.

| Method and path | Request | Response and constraints |
| --- | --- | --- |
| `GET S` | Optional `receipt_operation` (`save_edit`, `publish_mix` or `change_ready`) and `request_key` as a pair | `SectionEditorRead` with audio-state version, saved edit, manifest, eligible sources and mixes, Ready selection and receipt when available. |
| `POST S/stages` | `StageAudioRequest` with `request_key`, `byte_length`, `sha256` and optional `derived_from` | `SectionAudioStage` with stage ID, expiry, status and trusted WAV metadata after upload. Same key and input resolve the same stage. |
| `PUT S/stages/{stage_id}/content` | Raw `audio/wav` body under the reservation | Completed `SectionAudioStage`. A completed stage can also be recovered by replaying the reserve request. |
| `PUT S/edit` | `SaveSectionEdit` with `expected_audio_state_version`, `manifest` and `request_key` | `SavedSectionEdit` with `edit_id`, `audio_state_version` and the canonical manifest with artifact IDs. |
| `POST S/mixes` | `PublishSectionMix` with `edit_id`, `stage_id` and `request_key` | `AudioStudioArtifactResponse` for the immutable section mix. |
| `PUT S/ready` | `ChangeSectionReady` with `artifact_id` or null, `expected_audio_state_version` and `request_key` | `SectionReady` with selected artifact ID or null and the new version. |
| `POST /ready-exports/review` | `ReviewReadyExport` with `omitted_section_ids`, default empty | `ReadyExportReview` with `review_id`, all rows in saved order, inclusion flags, eligibility and provenance. |
| `POST /ready-exports` | `QueueReadyExport` with `review_id`, the same `omitted_section_ids` and `request_key` | HTTP 202 and the existing project-job state shape. Reuse project job listing and cancellation. |
| `GET /ready-exports/{job_id}` | Exact project and Job IDs | The existing project-job state shape with the Ready result or section error. Verify owner, project, domain and type even after the Job leaves the active store. |

Use `404` for inaccessible owners or resources, `409` for changed heads, mismatched keys, active conflicting Jobs or stale export reviews, and `410` for expired stages that cannot be recovered. Return `413` on a byte limit, `415` on unsupported media, `422` for invalid edit or selection data, and the existing quota failure contract for allocation failure. Replayed write responses come from stored receipts. Persist scope and payload hashes with the receipt. The edit manifest contains artifact references and audio settings only.

## Stage 1 — Qualify the packaged editor

**Status** Not Started

**Goal** Load the pinned editor and mix a deterministic section from the actual WebUI deployable.

**Success criteria** The packaged editor loads with the production headers in the required desktop browsers, starts playback on a local gesture and returns the fixture mix over its port. Element focus works inside and outside the frame. Fixture audio and credentials never leave the WebUI. Keep this milestone on fixture data.

**Tests** Static runtime and header checks, bridge unit tests, a browser fixture exercise against the development build and the standalone image, and a native Safari pass.

### Task 1. Package the runtime and apply the frame policy

**Files** Create `apps/tldw-frontend/vendor/audiomass/{UPSTREAM.md,runtime-assets.json,LICENSE,THIRD_PARTY_NOTICES.md,index.html}` and `apps/tldw-frontend/scripts/{prepare-audiomass.mjs,__tests__/prepare-audiomass.test.mjs}`. Modify the Next config, build wrapper, dev scripts and frontend gitignore for generated assets.

**Produces** `/audiomass/v1/index.html` and reviewed sibling assets under `public/audiomass/v1/`. `runtime-assets.json` lists the relative files consumed by the packager. Keep scripts and CSS on the asset list explicit.

- [ ] Write tests for a missing listed file, path escape rejection, exact allowed output and exclusion of demo payloads, encoder codecs and server files. Verify `headers()` applies the regular denial outside the editor document and a single effective frame policy to its exact route.

  ```js
  assert.equal(await readHeader(editorRoute, "X-Frame-Options"), "SAMEORIGIN")
  assert.match(await readHeader(editorRoute, "Content-Security-Policy"), /sandbox allow-scripts/)
  assert.equal(await readHeader("/audio-studio", "X-Frame-Options"), "DENY")
  ```

- [ ] Run `node --test apps/tldw-frontend/scripts/__tests__/prepare-audiomass.test.mjs`. Expect absence of the packager or editor policy.
- [ ] Import the pinned source. Capture original paths, upstream notices and the fork diff in `UPSTREAM.md`. Review WaveSurfer and regions plugin notices. Put a small local bootstrap in an external script, keep necessary waveform markup and use text controls where icon-font provenance or loading is uncertain. Remove the standalone server, worker, remote URL/sample, storage and popout features from the shipped runtime. Build to the generated versioned directory before Next starts.

  ```text
  /audiomass/v1/index.html
    X-Frame-Options: SAMEORIGIN
    Content-Security-Policy: sandbox allow-scripts; frame-ancestors 'self'; default-src 'none'; script-src 'self'; style-src 'self' 'unsafe-inline'; connect-src 'none'; frame-src 'none'; worker-src 'none'; form-action 'none'; base-uri 'none'
    Referrer-Policy: no-referrer
  ```

  Use this as the starting policy. Permit only media and other approved local assets the fixture demonstrates it needs. Verify the response's script and style resource set against the runtime inventory. Leave other routes under the existing rules. The standalone Dockerfile already copies `public`. [Next.js standalone output](https://nextjs.org/docs/pages/api-reference/config/next-config-js/output) · [CSP response policy](https://w3c.github.io/webappsec-csp/#initialize-global-object-csp)
- [ ] Run the same Node tests and `bun run --cwd apps/tldw-frontend build:prod`. Start the quickstart WebUI via the [existing Docker overlay](../../../Dockerfiles/docker-compose.webui.yml), assert the document and runtime files return 200 with their expected MIME types and headers, and check downloads contain the required notices. Commit the packaging slice.

### Task 2. Bind the frame and prove fixture playback and mixdown

**Files** Create `apps/packages/ui/src/components/Option/AudioStudio/sectionEditorBridge.ts`, its `__tests__/sectionEditorBridge.test.ts` and `apps/tldw-frontend/vendor/audiomass/tldw-bridge.js`. Modify `apps/tldw-frontend/pages/audio-studio.tsx` and `apps/packages/ui/src/routes/option-audio-studio.tsx` to supply the optional frame URL. Create `apps/tldw-frontend/e2e/workflows/audio-studio-audiomass-frame.spec.ts` and add targeted browser projects to `apps/tldw-frontend/playwright.config.ts`.

**Produces** `connectSectionEditor(frame: HTMLIFrameElement, src: string, signal: AbortSignal): Promise<SectionEditorPort>`. The port exposes `request<T>(command: SectionEditorCommand): Promise<T>`, `onDirty(listener: (dirty: boolean) => void): () => void` and `close(): void`. Commands are `loadSource`, `restore`, `readArrangement`, `mixdown`, `readDerivedSource` and `stop`. Each request and response carries the same request ID. The only unsolicited event is a validated dirty-state flag. Define the production command data in Task 6.

- [ ] Test one accepted handshake, wrong source, origin and nonce rejection, duplicate hello, navigation, abort and timeout. Include a late response from a closed port and a WAV over the byte limit.

  ```ts
  expect(acceptsEditorHello({ source: frameWindow, origin: "null", nonce: liveNonce }, frameWindow, liveNonce)).toBe(true)
  expect(acceptsEditorHello({ source: retiredWindow, origin: "null", nonce: liveNonce }, frameWindow, liveNonce)).toBe(false)
  ```

- [ ] Run `bun run --cwd apps/packages/ui test src/components/Option/AudioStudio/__tests__/sectionEditorBridge.test.ts`. Expect a missing bridge or an unhandled command.
- [ ] Register the parent listener before setting the frame URL. Set `sandbox="allow-scripts"` and pass a fresh nonce and exact parent origin in the fragment. The frame sends its port once after initialization. Accept it from the current window with origin `null`, matching nonce and exactly one transferred port. Treat any later load as a fresh mount requiring a new nonce. Close ports, cancel the pending request map and stop playback on exit. Enforce a one-at-a-time binary command and size checks before attaching buffers.

  ```js
  const channel = new MessageChannel()
  window.parent.postMessage({ type: "audiomass-ready", nonce }, parentOrigin, [channel.port2])
  ```

  Bundle a test-only parent harness that imports the same bridge with the existing Bun CLI and run it on the WebUI origin through Playwright evaluation. Reuse the harness on that origin for the native Safari check. Load the frame and assets from the running WebUI. Use a mono impulse at the last frame of a 27-frame arrangement and a silent gap. Check that the clip loads, a user gesture starts the live transport and offline mixdown returns 27 stereo frames with the last impulse present. Use a longer tone when checking audible playback. Wait for the frame to report open before transferring fixture data. Capture its resource requests and check for browser policy or Web Storage errors.
- [ ] Run the bridge unit suite, then run the same browser spec with the dev WebUI and with `TLDW_WEB_AUTOSTART=false TLDW_WEB_URL=http://localhost:8080 bun run e2e:pw e2e/workflows/audio-studio-audiomass-frame.spec.ts --project=chromium --project=audiomass-firefox --project=audiomass-webkit` from `apps/tldw-frontend` against the standalone image. Run the same fixture interaction in desktop Safari with the deployed headers. Record browser versions and outcomes. Resolve failures within the frame boundary before starting Stage 2. Commit the qualified bridge and fixture.

## Stage 2 — Persist section audio

**Status** Not Started

**Goal** Save and reopen an authorized section edit with immutable file references under the project and quota rules.

**Success criteria** Arrangement-only saves transfer zero audio bytes. Stage upload, publish and receipt replay survive interruption on both DB backends. Archived audio remains available to its owner.

**Tests** Schema bootstrap and migration, Hypothesis manifest invariants, owner-scoped HTTP and binary transport, archive race, missing response replay, and quota scan reconciliation.

### Task 3. Define the manifest and independent section head

**Files** Create `tldw_Server_API/app/core/Audio_Studio/section_editor.py` and `tldw_Server_API/tests/Audio_Studio/unit/test_section_editor.py`. Modify `Collections_DB.py`, `audio_studio_schemas.py`, `tldw_Server_API/app/core/DB_Management/backends/pg_rls_policies.py` and `tldw_Server_API/tests/Collections/test_collections_postgres_bootstrap.py`.

**Produces** `SectionEditManifest`, `WavInfo` and `validate_section_manifest(manifest, source_info) -> int` returning total output frames. Collections exposes an owner-bound section snapshot with an absent head represented as version 0. Local DB writes use the existing Collections transaction boundary.

- [ ] Test existing project rows read with version 0 and original project revision. Generate valid trims and intervals with Hypothesis, then mutate bounds to prove out-of-range edits are rejected. Check duplicate IDs, missing tracks, missing and foreign source refs, invalid pair membership, incompatible schema versions and non-finite gain.

  ```python
  section_end = max((c.start_frame + c.source_out_frame - c.source_in_frame for c in clips), default=0)
  assert section_end <= 5 * 60 * 48_000
  assert source_frames_at_48k == wav.frames * 48_000 // wav.sample_rate_hz
  ```

- [ ] Run `python -m pytest tldw_Server_API/tests/Audio_Studio/unit/test_section_editor.py tldw_Server_API/tests/Collections/test_collections_postgres_bootstrap.py -q`. Expect failure at the missing head or manifest imports.
- [ ] Add an additive `audio_studio_section_audio` table keyed by project row and section ID with `audio_state_version`, nullable `edit_revision_id` and nullable `ready_artifact_id`. Add SQLite and PostgreSQL DDL and register the table's required columns and key with the PostgreSQL runtime checks. Populate the new tables' owner ID from the scoped project and use the Collections ledger RLS policy for those tables. Run serving-role tests for both reads and writes. Reuse the existing revision store for `section_audio.save` rows. Store the manifest plus observed project revision as provenance. Use `_insert_audio_studio_revision(..., connection=conn)` inside the new section transaction. The public `create_audio_studio_revision` advances the project head and serves a different contract.

  ```text
  SectionEditManifest v1
    schema_version: 1, sample_rate_hz: 48000, master_gain
    tracks[]: track_id, label, gain, pan, muted, solo
    clips[]: clip_id, track_id, source, source_in_frame, source_out_frame,
             start_frame, gain, muted, fade_in_frames, fade_out_frames
    crossfades[]: first_clip_id, second_clip_id
    markers[]: marker_id, frame, label
  source: exactly one of {artifact_id} or {stage_id}; persisted edits use {artifact_id}
  WavInfo: frames, sample_rate_hz, channels, sample_width_bytes, byte_length, sha256
  ```

  Use strict integers for frames and finite nonnegative linear gains. Normalize round trips so an edit yields the same manifest after reload. Constrain pan to `[-1, 1]`, reject duplicate/unordered-pair duplicates, and keep a valid pair if its clips move apart. Bound labels and request size using the existing Audio Studio schema conventions. Let a blank edit save while reserving mixdown for nonempty audio. Use PostgreSQL row locks and the SQLite write transaction for project liveness and section mutation serialization.
- [ ] Rerun the failing tests, `tldw_Server_API/tests/Audio_Studio/unit/test_audio_studio_collections_db.py` and `tldw_Server_API/tests/Collections/test_collections_schema_bootstrap.py`. Verify fresh and upgraded DBs, repeated startup and PostgreSQL serving-role ownership using the repo fixtures. Commit the additive schema and manifest.

### Task 4. Stage bounded WAV bytes with a single quota allocation

**Files** Create `tldw_Server_API/app/core/Audio_Studio/section_audio_storage.py`, `tldw_Server_API/tests/Audio_Studio/unit/test_section_audio_storage.py` and `tldw_Server_API/tests/Audio_Studio/integration/test_section_audio_upload_api.py`. Modify `Collections_DB.py`, `db_path_utils.py`, `storage_quota_service.py`, the Audio Studio endpoint and schema files, and `startup_cleanup_workers.py`. Regenerate API types for the new stage routes.

**Produces** `inspect_section_wav(path: Path) -> WavInfo`, `reserve_section_stage(scope, request) -> SectionAudioStage`, `write_section_stage(scope, stage_id, body) -> SectionAudioStage`, and `sweep_expired_section_audio(owner, now) -> int`. Here `scope` is the authenticated owner with resolved project and section rows and `body` is the request's async byte iterator.

- [ ] Test invalid RIFF headers, compressed and float formats, unsupported channels and sample width, truncated PCM, wrong digest, a stream exceeding its reserved length with no length header, lost response, and two writers for one stage. Inject disconnects before quota reservation acknowledgement, file completion and metadata commit. Verify a successful stage and publication share one allocation after a storage rescan.

  ```python
  if bytes_written + len(chunk) > stage.byte_length:
      raise SectionAudioTooLarge("section_audio_byte_limit")
  ```

- [ ] Run `python -m pytest tldw_Server_API/tests/Audio_Studio/unit/test_section_audio_storage.py tldw_Server_API/tests/Audio_Studio/integration/test_section_audio_upload_api.py -q`. Expect missing endpoints or storage methods.
- [ ] Persist the stage UUID, owner/project/section, length, digest, 24-hour expiry, write state and optional original source before asking AuthNZ to reserve. Use the same stable candidate key on retry. Count outstanding stages against a 256 MiB per-owner starting budget and apply existing owner quota. Serialize the owner budget check and row creation with a PostgreSQL transaction-scoped owner lock or the SQLite write transaction. Resolve the canonical AuthNZ UUID from the authenticated owner ID, including the seeded single-user account whose request principal can lack a UUID. Retain the original owner identity with the allocation for cleanup. Create the default-off server gate here and check it before stage reservation and upload. Reserve both budgets before reading the raw body with `Request.stream()`. Use the existing ingestion `get_default_file_validator().validate_file(...)` with a WAV allowlist. Inspect PCM with bounded reads, verified frame alignment and actual byte count.
- [ ] Write private bytes on the shared owner volume under a dedicated `audio_studio_section_audio` directory resolved by DatabasePaths. Exclude this directory from both legacy quota scans, as for chat assets. Keep bytes invisible until their Collections artifact row is committed. Use the shared staging file guard pattern for active writers and verify an expired or replaced claim cannot complete publication. Use an atomic same-filesystem rename for completed bytes. A resumable cleanup record remains until the file is absent and its allocation is released. Register the scoped, batched expiry sweep in the existing cleanup lifecycle. Enumerate owner IDs using the Files export GC precedent and open a separate owner-scoped Collections operation per batch. Run the sweep even if the editor is later disabled. [Ingestion staging](../../../tldw_Server_API/app/core/Ingestion_Media_Processing/staged_upload.py) · [Files cleanup](../../../tldw_Server_API/app/services/file_artifacts_export_gc_service.py)
- [ ] Rerun the storage and upload tests plus the targeted storage quota regression. Send an actual 64 MiB valid WAV through the endpoint directly and through the quickstart rewrite. Verify the application path counts streamed bytes and that ingress buffering retains the configured deployment limit. Regenerate the API types and commit the stage and quota path.

### Task 5. Commit edits and mixes, recover receipts and allow archive reads

**Files** Modify `section_editor.py`, `section_audio_storage.py`, `Collections_DB.py`, `audio_studio.py` and `audio_studio_schemas.py`. Create `tldw_Server_API/tests/Audio_Studio/integration/test_section_audio_editor_api.py`. Extend `test_audio_studio_media_tickets_api.py` and the PostgreSQL Collections tests. Regenerate `apps/packages/api-types/{paths.d.ts,openapi.fingerprint.json}`.

**Produces** `read_section_editor(scope, operation=None, request_key=None) -> SectionEditorRead`, `save_section_edit(scope, request) -> SavedSectionEdit` and `publish_section_mix(scope, request) -> AudioStudioArtifactResponse`. Project detail exposes `section_editing_enabled` and `has_section_audio` for the WebUI. Artifacts use distinct `section_audio_source`, `section_audio_mix` and, in Stage 4, `ready_project_wav` types.

- [ ] Write endpoint tests for two tabs saving from version 0, a generation job completing across a save, same-key replay after a later edit, changed body with the original key, late mix upload for the previous revision and archive racing with publication. Parameterize archive access across listing, authenticated media, ticket mint and redemption. Test an older project and both auth modes.

  ```python
  saved = put_edit(expected=0, key="original-save-key")
  assert put_edit(expected=0, key="second-tab-edit").status_code == 409
  assert put_edit(expected=0, key="original-save-key").json() == saved.json()
  assert get_project().json()["current_revision_id"] == before_project_revision
  ```

- [ ] Run `python -m pytest tldw_Server_API/tests/Audio_Studio/integration/test_section_audio_editor_api.py -q`. Expect missing editor resources or missing scope/replay behavior.
- [ ] Factor same-transaction helpers for artifact insert and receipt write from the existing Collections methods. Scope the receipt namespace to project, section and operation. Authorize the scope and resolve the exact receipt before applying liveness or version preconditions on a new write. Lock the live project and section, then check the receipt again before applying the version condition so a concurrent same-key winner can replay. Resolve complete sources, validate their WAV metadata and rewrite stage IDs to artifact IDs. Promote a staged original referenced by a derived source in the same transaction. Resolve the exact input edit and frame count when publishing a mix. Keep mix publication independent of the Ready pointer and of the section version. Store the result with the receipt before returning.
- [ ] Use the default-off capability for reserve, upload, save and mix publication. Allow owned archived metadata and media reads, including large downloads through existing ticket checks, only on the read and ticket paths. Keeping the liveness check in other entry points preserves their current behavior. Resolve the dedicated storage root for the new artifact types only. Do not widen legacy render/export input type allowlists.
- [ ] Run `python -m pytest tldw_Server_API/tests/Audio_Studio -q` and `bun run --cwd apps/tldw-frontend generate:api-types` from the activated environment. Verify the PostgreSQL write/receipt and archive races with the established fixture. Commit schema, endpoints, generated contracts and tests.

## Stage 3 — Open, edit, save and render from the WebUI

**Status** Not Started

**Goal** Complete the spoken-section editing flow with real artifacts and verified persistence.

**Success criteria** A user can open a generated take, add local or recorded audio, edit, save and reopen the arrangement, and render the committed snapshot. Switching owner releases audio state. A dropped response can be resolved without uploading or writing again under a new key.

**Tests** Frame mix and effect fixtures, React and transport regressions for dirty state and receipt recovery, then a browser test against the real section API.

### Task 6. Round-trip frames, effects and bounded buffers in the fork

**Files** Modify `apps/tldw-frontend/vendor/audiomass/{multitrack.js,state.js,tldw-bridge.js}` and the runtime list. Create `apps/tldw-frontend/vendor/audiomass/tldw-pcm.mjs`, `apps/tldw-frontend/scripts/__tests__/audiomass-pcm.test.mjs`, `apps/packages/ui/src/utils/encode-pcm-wav.ts` and `apps/packages/ui/src/utils/__tests__/encode-pcm-wav.test.ts`. Extend `audio-studio-audiomass-frame.spec.ts`.

**Consumes** The frame commands from Task 2 and manifest shape from Task 3. `loadSource` accepts a local source ID, verified media shape and private WAV buffer. `restore` consumes a manifest and previously loaded IDs. `readArrangement` returns that shape using loaded IDs and bounded derived-source metadata. `readDerivedSource` returns one derived buffer at a time on request. `mixdown` consumes an already restored edit and returns float PCM channels and an integer frame count. The parent encodes the returned PCM.

- [ ] Test exact 27-frame conversion, mono and stereo panning, clip and track mute/gain, solo, master gain, fade and overlap edges, silence and the final impulse. Compress a selected source range and verify the tail, frame count and unaffected sibling and undo buffer. Normalize a silent selection and a selection with a known peak. Assert over-budget operations leave the active arrangement intact.

  ```js
  assert.equal(secondsToEditorFrame(27 / 48_000), 27)
  assert.equal(renderLengthFrames([{ start_frame: 13, source_in_frame: 4, source_out_frame: 18 }]), 27)
  ```

  ```ts
  expect(() => encodePcm16Wav([Float32Array.of(Infinity)], 48_000)).toThrow(RangeError)
  expect(new DataView(encodePcm16Wav([Float32Array.of(0)], 48_000)).getUint32(40, true)).toBe(2)
  ```

- [ ] Run `node --test apps/tldw-frontend/scripts/__tests__/audiomass-pcm.test.mjs` and the frame spec. Expect the timebase/encoding unit tests or the new mix fixtures to fail.
- [ ] Use `Math.round(seconds * 48000)` at the upstream adapter boundary. Calculate source offsets, clip ends and render length in frames. Decode and preserve channel count at 48 kHz. Reuse upstream clip and track controls, adding clip gain/mute and sharing gain, pan and fade envelope rules across live and offline playback. Apply only configured crossfades with overlap greater than 240 frames on the same track. Keep pair IDs across a move. Process compression into a copy using the compressor tail and align the selected frames after removing delay. Store effect-derived audio as WAV, with its source lineage when known. Use text nodes for user labels. Stage the quantized effect result and use those samples on reopen, playback and render.
- [ ] Calculate bytes across unique live and undo buffers. Prune older undo entries to fit history, account for decode, resample, clone, transport and offline/encoding copies before creating them, and release failed operations. Keep transient effect buffers and pending recordings out of saved arrangements. Build the parent-side `encodePcm16Wav(channels: readonly Float32Array[], sampleRate: number): ArrayBuffer` from the existing WAV encode pattern, for capture, committed stereo render and derived sources. Reject non-finite and out-of-range samples before encoding. [Current WAV encoder](../../../apps/packages/ui/src/utils/audio-concat.ts#L40) · [Web Audio compressor](https://www.w3.org/TR/webaudio/#DynamicsCompressorNode)
- [ ] Rerun the PCM, encoder and packaged browser tests. Compare float playback fixtures with the offline fixture before PCM quantization, and compare saved/reopened WAV data at the frame boundaries. Commit the fork adapter and fixtures.

### Task 7. Connect the WebUI to saves, imports, capture and mix publication

**Files** Create `SectionAudioEditor.tsx`, `__tests__/SectionAudioEditor.test.tsx` and `apps/tldw-frontend/e2e/workflows/audio-studio-audiomass-section.spec.ts`. Modify `AudioStudioPage.tsx`, `AudioStudioSession.tsx`, `SpeechSections.tsx`, `ProjectSidebar.tsx`, `ArtifactOutput.tsx`, `generationPayload.ts`, `useAudioStudioProjects.ts`, `services/audio-studio.ts` and its tests. Extend `apps/packages/ui/src/hooks/useAudioRecorder.ts` and `apps/packages/ui/src/audio/source-types.ts` for the capture owner.

**Consumes** The editor read, stage, save and mix endpoints and the frame port. Extend the Audio Studio service with `readSectionEditor`, `reserveSectionStage`, `uploadSectionStage`, `saveSectionEdit` and `publishSectionMix`, using the request/response types in the HTTP contract. Each method takes project and section IDs and the current Audio Studio request scope.

- [ ] Test first-open auto-seeding with the existing matching WAV, reopening a saved edit instead of reseeding, an empty arrangement without a match, explicit Replace take with out-of-range trims, lost uploads and lost saves, unload and cross-owner cleanup, and disabled editor with saved playback. Include keyboard and focus return on close.

  ```ts
  expect(await savedArrangementAfterReload()).toEqual(saved.manifest)
  expect(uploadRequestsForArrangementOnlySave).toHaveLength(0)
  expect(publishMix).toHaveBeenCalledWith(projectId, sectionId, expect.objectContaining({ edit_id: saved.edit_id }), scope)
  ```

- [ ] Run `bun run --cwd apps/packages/ui test src/components/Option/AudioStudio src/services/__tests__/audio-studio.test.ts src/hooks/__tests__/useAudioStudioProjects.test.tsx`. Expect the new route actions or editor flow tests to fail.
- [ ] Open one full-width editor from a saved section. Use the current take matcher for first open. Existing WAV takes, file selection and parent-side recording add sources. Give the existing recorder an optional Audio Studio capture owner, preserving its current default. Reuse capture coordination and late-permission teardown. Stop capture at the available frame budget, decode and encode the captured PCM in the parent, then offer the recording as a clip in the selected track. Replacing a take keeps placement and calls out invalid trims for explicit repair.
- [ ] Use the shared scoped request transport for JSON and raw WAV, setting the 120-second binary timeout and byte cap only on editor transfers. Reuse the bounded arraybuffer response path and binary body support. Apply scope and abort checks before and after each request and transfer. Stage only imported, recorded and effect-derived bytes used by the current snapshot. Send a single mutation key and snapshot, then replace local refs with committed artifact IDs. For an unknown result, keep the draft and replay the key and payload. Keep only scoped identifiers in tab storage for the read-only receipt check after reload. On a visible version conflict, let the user reload or deliberately retry the retained draft against the shown version with a new key.
- [ ] Keep Save, Render and Ready status separate. Freeze edits while taking a save or render snapshot. Block render on dirty edits and pending effects. After save, use the committed manifest and its exact WAV samples for derived sources, reusing the bytes uploaded by the parent when available. Render only the acknowledged edit and publish with its ID. Offer Save and close, Discard and Keep editing on dirty navigation, and use the browser's prompt for unload. Implement accessible save progress, error announcements, named controls and focus restore. Cancel requests, stop capture and release editor buffers on close or session change. If the saved media fails to load, show the affected source and leave the saved state intact.
- [ ] Add an Archive action that sends the current project revision to the existing endpoint after confirming audio retention. Add an Archived view using the existing archived project list and the owner-scoped artifact list, with downloads via `ArtifactOutput`. Keep editor features behind the server capability and the Next-only frame URL. Show legacy timeline access before the first section edit when the project has legacy tracks or clips.
- [ ] Rerun the failing suite and `bun run --cwd apps/tldw-frontend typecheck`. Run the section E2E with real uploaded WAV bytes and server-issued artifacts. Assert save/reopen, a rendered mix with the correct frame count, and an archived download. Commit the section workflow.

## Stage 4 — Select Ready audio and export a reviewed project

**Status** Not Started

**Goal** Make explicit Ready choices and assemble a full or partial ordered WAV through the existing Jobs surface.

**Success criteria** Each included section has an explicit audio selection. An unfinished section can be omitted for one export. A queued job and its output remain bound to the approved order and artifact bytes across edits and retries.

**Tests** Section audio concurrency, review hashing and scope, legacy and Ready Jobs coexistence, PCM and converter worker fixtures, and WebUI summary and admission recovery.

### Task 8. Store Ready choices and admit the reviewed inputs

**Files** Create `tldw_Server_API/app/core/Audio_Studio/ready_export.py` and `tldw_Server_API/tests/Audio_Studio/integration/test_ready_export_api.py`. Modify `section_editor.py`, `Collections_DB.py`, `audio_studio.py`, `audio_studio_schemas.py` and `jobs.py`. Regenerate the committed API types.

**Produces** `change_section_ready(scope, request) -> SectionReady`, `build_ready_export_review(collections_db, project_row_id, omitted_section_ids) -> ReadyExportReview` and `enqueue_ready_export(job_manager, collections_db, project, request) -> AudioStudioJobStateResponse`. Use internal job type `audio_studio_ready_export` in domain `audio_studio`, queue `default`, and the existing project batch group. The immutable job payload contains the project and revision IDs, review ID and the ordered included rows with artifact/hash and provenance pins. Return all rows, including omissions, to the review UI. Keep admission gated in isolated fixtures until the new worker dispatches this type.

- [ ] Test saved A remains Ready after rendering B and after regeneration. Verify the generated-take route accepts an eligible same-section take and refuses foreign artifacts. Test clearing, omission and all-omitted rejection, new review after project reorder, request replay after the live review changes, active conflict, duplicate admission and coexistence with an active legacy job.

  ```python
  assert replay(request_a).job_id == admitted_a.job_id
  assert after_reorder.review_id != review_a.review_id
  assert admitted_payload["sections"] == approved_included_rows
  ```

- [ ] Run `python -m pytest tldw_Server_API/tests/Audio_Studio/integration/test_ready_export_api.py -q`. Expect missing Ready or review endpoints.
- [ ] Update the Ready pointer and section version in one transaction using the existing section write and receipt order. Read current project revision, saved section order, section audio versions and pinned metadata in a single Collections read snapshot. Retain original order, including ties by section ID. Validate omitted IDs belong to the live project. Hash canonical UTF-8 JSON with sorted object keys and stable array order. Include project ID and revision, all section IDs/titles and inclusion flags, and included rows' audio versions, artifact IDs, content hashes and edit IDs. Allow review of incomplete selections. Require at least one included section and every included selection to be eligible at queue time.
- [ ] Build a `CreateJobCommand` and `IdempotentOperationCommand`. Hash the project-bound client key separately from the request fingerprint. Use the review digest and canonical omission IDs to bind the request. Set `batch_group` and `operation_scope` to `audio-studio:<project_id>` and leave the Jobs create key unset. Replay by exact owner/key and fingerprint before rebuilding the review. For a fresh request, compare the fresh digest and submit the captured payload. Translate stale review, key reuse and active conflicts to distinct `409` codes. Set receipt expiry beyond the Jobs minimum of 30 days. Add the job type to owner project listing and queued cancellation. Use `get_job_or_archived_by_uuid` for exact Ready job status and apply the project and type checks before returning it. Preserve legacy creation and polling. Document operator-configured Jobs allowlists. [Jobs operation contract](../../../tldw_Server_API/app/core/Utils/jobs_operation_contracts.py#L1282)
- [ ] Run the Ready API test and `tldw_Server_API/tests/Audio_Studio/integration/test_audio_studio_render_export_api.py` with both configured Jobs backends. Assert a different owner's key or job ID cannot resolve. Regenerate API types and commit the selection and admission contract.

### Task 9. Assemble the reviewed WAV and publish once per Job

**Files** Modify `ready_export.py`, `section_audio_storage.py`, `jobs_worker.py`, `render.py` and `Collections_DB.py`. Create `tldw_Server_API/tests/Audio_Studio/unit/test_ready_export_worker.py` and extend `test_ready_export_api.py` for worker completion and status.

**Consumes** The Ready-export job payload and existing owner-scoped worker factory. **Produces** `run_ready_export(job, *, collections_db) -> dict` with status and durable output artifact ID, bound to the Job UUID.

- [ ] Test concatenation of a compatible stereo mix, a 24 kHz mono generated take and an intentional silence. Include missing or altered pinned bytes, an output larger than RIFF limits, an archive during assembly, a Job retry after commit, a partial attempt and two simultaneous finishing attempts.

  ```python
  with wave.open(str(completed_path), "rb") as result:
      assert (result.getframerate(), result.getnchannels(), result.getsampwidth()) == (48_000, 2, 2)
      assert result.readframes(first_mix_frames) == first_mix_pcm
  ```

- [ ] Run `python -m pytest tldw_Server_API/tests/Audio_Studio/unit/test_ready_export_worker.py -q`. Expect missing Ready dispatch or bounded WAV assembly.
- [ ] Resolve the exact owner, live project and recorded artifact/hash for each included section. Hash bounded reads of the same immutable bytes used for processing. Preserve compatible PCM frames. For incompatible generated WAV takes use `AudioConverter.convert_to_wav(..., sample_rate=48000, channels=2, bit_depth=16)`. Calculate expected sizes from trusted headers, reserve a bounded temporary allocation and verify the converted size and total before joining. Preflight the output against `36 + 4 * total_frames <= 2**32 - 1`. Stream the compatible PCM via bounded reads and check the frame/byte count written. Leave the legacy WAV path compatible. Return only allowlisted section IDs and stable error reasons through owner job status.
- [ ] Use server-generated unique attempt files on the shared owner volume. Track temp and output reservations using the stage storage identity and cleanup mechanism. Under a live-project guard, publish one WAV plus ordered provenance and a receipt keyed by the owner and Job UUID. Store provenance in Collections with the artifact. A retry reuses the committed output, regardless of later Ready choices. Retire losing or expired attempts and release after confirmed byte removal. Use the existing Jobs lease and retry handling. Guard against an old worker committing once archive or purge wins. Qualify deployment with the new worker version before enabling admission.
- [ ] Rerun the worker, render/export and Ready admission tests. Include a checksum on the published artifact, a failure immediately after publication and before Jobs completion, and a retry that returns that same artifact. Commit the worker and output path.

### Task 10. Add Ready actions, review and output recovery to the WebUI

**Files** Create `ReadyExportPanel.tsx` and `__tests__/ReadyExportPanel.test.tsx`. Modify `SpeechSections.tsx`, `SectionAudioEditor.tsx`, `RenderExportPanel.tsx`, `useAudioStudioJobs.ts`, `audioStudioAdmission.ts` and `services/audio-studio.ts`. Extend `audio-studio-audiomass-section.spec.ts`.

**Consumes** The Ready and review/queue routes, existing owner-scoped artifact playback and project jobs. Add `changeSectionReady`, `reviewReadyExport` and `queueReadyExport` to the client service with the HTTP contract above.

- [ ] Test **Use generated take** and preview without loading the iframe, mix A still Ready after rendering B, choosing an unedited take with saved edits, an unfinished included section blocking confirmation, and a successful explicit omission. Test stale review refresh with no auto-submit, pending job recovery after reload, and access to stored mixes after disabling editing.

  ```ts
  expect(screen.getByRole("checkbox", { name: "Include Scratch" })).toBeChecked()
  expect(screen.getByRole("button", { name: "Queue export" })).toBeDisabled()
  ```

- [ ] Run `bun run --cwd apps/packages/ui test src/components/Option/AudioStudio src/services/__tests__/audio-studio.test.ts`. Expect the Ready controls or admission recovery tests to fail.
- [ ] Display current draft, latest render and Ready selection independently. Preview a mix or generated take before marking it Ready, and show whether it uses unedited, older or unverifiable audio using provenance. Default to all live sections included. Keep omissions local to the current review, show them in saved project order, and clear them when starting a new review. Disable admission until every included section is eligible. On a changed review, show updated choices and require explicit confirmation. Store the scoped request key, review ID and omission IDs using the existing project Jobs admission pattern. Retain the key on unknown outcomes and require a fresh review when the receipt window ends. Surface returned quota or active-job reasons. Use existing project-job polling and output playback/download, including after browser restart.
- [ ] Run the same Vitest suite, WebUI typecheck and the section E2E from Stage 3 with Ready choices, omission, export completion, order and retained access when editing is disabled. Commit the Ready workflow.

## Stage 5 — Finish archive cleanup and qualify the pilot

**Status** Not Started

**Goal** Make opt-in operation recoverable and qualify the full feature before a default entry-point change.

**Success criteria** Owner archive access and scoped cleanup work with concurrent writers and retries. The documented checks pass on the packaged production flow and both content DBs. The pilot requires a deliberate operator opt-in.

**Tests** Archived-project purge faults and replay, documented operator inspection, end-to-end API and browser compatibility, large transfers, memory, and audio parity.

### Task 11. Reclaim an archived project's pilot audio

**Files** Create `Helper_Scripts/purge_audio_studio_section_audio.py` and `tldw_Server_API/tests/Audio_Studio/integration/test_section_audio_purge.py`. Modify `section_audio_storage.py`, `Collections_DB.py`, the worker if necessary to reuse its file guard, and `Docs/Audio_Studio.md`.

**Produces** `inspect_archived_section_audio(owner, project_id) -> PurgeSummary` and `purge_archived_section_audio(owner, project_id) -> PurgeSummary`. The command requires `--user-id` and `--project-id`, reports eligible bytes and artifacts by default, and writes only with `--apply`.

- [ ] Test dry-run, an active project refusal, a different owner, queued retry, an active writer finishing, a replayed ticket after tombstoning, partial deletion and repeat cleanup. Keep the fixture's legacy generated and export rows and bytes.

  ```python
  assert inspect_archived_section_audio(owner, project_id).bytes == pilot_bytes
  assert get_legacy_artifact().content == original_legacy_bytes
  assert quota_bytes_after_second_purge == quota_bytes_after_first_purge
  ```

- [ ] Run `python -m pytest tldw_Server_API/tests/Audio_Studio/integration/test_section_audio_purge.py -q`. Expect missing command or cleanup behavior.
- [ ] Resolve the archived project under the specified owner scope and preview counts and reserved size. On apply, atomically retire pilot section heads, their edit revisions, affected receipts, pilot artifacts and staged attempts, while leaving a durable deletion list. Keep a retired identity so old keys and Jobs retries cannot restore purged audio. Synchronize with active staging and export writers via the same file guard. Wait or report a pending file when an existing write or read still holds it. Remove only the resolved pilot files, then release each recorded quota allocation. Use the same deletion path on repeated runs and let the normal cleanup loop finish any pending deletion. Document the dry-run, apply and retry commands, plus how to retrieve archived audio before applying.

  ```bash
  python -m Helper_Scripts.purge_audio_studio_section_audio --user-id 1 --project-id example-archived-project
  python -m Helper_Scripts.purge_audio_studio_section_audio --user-id 1 --project-id example-archived-project --apply
  ```
- [ ] Rerun the purge and media ticket tests. On a fixture-only project, run the operator command with and without `--apply` and verify the expected scope. Commit the cleanup path and runbook.

### Task 12. Qualify the production pilot

**Files** Extend the targeted Audio Studio suites and `Docs/Audio_Studio.md`. Record the actual QA results on the implementation Backlog task. Update `tldw_Server_API/Config_Files/.env.example` with the pilot setting and the default-off behavior.

- [ ] Run the following from the repository root after activating the workspace virtual environment. Run PostgreSQL with the existing test fixture or configured test DB and record actual coverage for both SQLite and PostgreSQL.

  ```bash
  python -m pytest tldw_Server_API/tests/Audio_Studio tldw_Server_API/tests/Collections/test_collections_schema_bootstrap.py tldw_Server_API/tests/Collections/test_collections_postgres_bootstrap.py -q
  bun run --cwd apps/packages/ui test src/components/Option/AudioStudio src/services/__tests__/audio-studio.test.ts src/hooks/__tests__/useAudioStudioProjects.test.tsx
  bun run --cwd apps/tldw-frontend typecheck
  bun run --cwd apps/tldw-frontend build:prod
  ```

- [ ] Build and start the standalone quickstart WebUI and start a direct WebUI against an isolated server. Run both planned Playwright specs on Chromium, Firefox and WebKit. Run the actual device check on desktop Safari. Exercise the following with deterministic WAVs, including a real generated take in each spoken workflow.

  ```bash
  TLDW_WEB_AUTOSTART=false TLDW_WEB_URL=http://localhost:8080 \
    bun run --cwd apps/tldw-frontend e2e:pw \
    e2e/workflows/audio-studio-audiomass-frame.spec.ts \
    e2e/workflows/audio-studio-audiomass-section.spec.ts \
    --project=chromium --project=audiomass-firefox --project=audiomass-webkit
  ```

  | Scenario | Pass condition |
  | --- | --- |
  | In-frame playback and mix fidelity | Round-trip trim/split, move, gain, fades, crossfade, normalization, compression, undo and redo, and preserve the expected first and last frames, stereo balance and audible timing. |
  | Memory and transfers | At the pilot limits, report estimated bytes at each operation and observed process memory, then repeat open and close. Confirm 120-second transfers at 10 Mbps over both deployment paths. Reject an over-limit clip, buffer and upload while preserving the current draft. |
  | Ready and project output | Export a generated take and an edited mix in saved order. Omit one scratch section, then change order and Ready selection. Existing receipt replay returns the output originally queued. |
  | Interruption | Drop save and upload acknowledgement, switch account during capture and transfer, reopen, then recover or reject under the original scope. Check the recorded quota after the re-scan and after expiry and purge. |
  | Compatibility | Verify Narration, Podcast, Briefing, legacy tracks and generated-speech export, Music and Audiobook. Keep the extension on its existing entry points. Repeat with the pilot disabled and an unavailable frame, confirming access to existing Ready audio. |

- [ ] Run targeted frontend lint and Bandit on all touched Python code. Use the portable report convention in [ADR-006](../../ADR/006-bandit-report-path-portability.md). Verify generated API artifacts match the server and record return codes, browser versions and known skips in Backlog. Correct failures before opting into the pilot. Commit release documentation and tests with the verified stage status.

An operator enables the pilot by setting `TLDW_AUDIO_STUDIO_SECTION_EDITOR_ENABLED=1` on the API server. A later default entry-point change needs the recorded pilot results. This plan leaves the default off.
