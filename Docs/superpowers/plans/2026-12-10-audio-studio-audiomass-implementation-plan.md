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

### Execution setup

Use the implementation worktree for dependencies and fixtures. Reuse a compatible virtual environment in that checkout. To set up a fresh worktree, use the installed Python 3.12 and activate the new environment before installing test dependencies. Use the repository PostgreSQL fixture for tests that require it. [Local CI setup](../../Development/Local-CI.md)

```bash
uv venv --python 3.12 .venv
source .venv/bin/activate
uv pip install -e ".[dev,multiplayer]"
python --version
bun install --cwd apps --frozen-lockfile
```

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
| `GET S` | Optional `receipt_operation` (`save_edit`, `publish_mix` or `change_ready`) and `request_key` as a pair | `SectionEditorRead` with audio-state version, saved edit, manifest, metadata for its sources, Ready selection and receipt when available. The receipt describes the original write and the head describes the current saved revision. |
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

**Status** Complete

**Goal** Load the pinned editor and mix a deterministic section from the actual WebUI deployable.

**Success criteria** The packaged editor loads with the production headers in the required desktop browsers, starts playback on a local gesture and returns a one-second fixture mix over its port. Element focus works inside and outside the frame. Fixture audio and credentials never leave the WebUI. Run the 27-frame regression after the frame arithmetic fix in Stage 3.

**Tests** Static runtime and header checks, bridge unit tests, a browser fixture exercise against the development build and the standalone image, and a native Safari pass.

### Task 1. Package the runtime and apply the frame policy

**Files** Create `apps/tldw-frontend/vendor/audiomass/{UPSTREAM.md,runtime-assets.json,LICENSE,THIRD_PARTY_NOTICES.md,index.html}` and `apps/tldw-frontend/scripts/{prepare-audiomass.mjs,__tests__/prepare-audiomass.test.mjs}`. Modify the Next config, build wrapper, dev scripts and frontend gitignore for generated assets.

**Produces** `/audiomass/v1/index.html` and its license and third-party notices under `public/audiomass/v1/`. `runtime-assets.json` lists the classic scripts, styles and notices consumed by the packager.

- [x] Write tests for a missing listed file, path escape rejection, exact allowed output and exclusion of demo payloads, encoder codecs and server files. Verify `headers()` applies the regular denial outside the editor document and a single effective frame policy to its exact route.

  ```js
  assert.equal(await readHeader(editorRoute, "X-Frame-Options"), "SAMEORIGIN")
  assert.match(await readHeader(editorRoute, "Content-Security-Policy"), /sandbox allow-scripts/)
  assert.equal(await readHeader("/audio-studio", "X-Frame-Options"), "DENY")
  ```

- [x] Run `node --test apps/tldw-frontend/scripts/__tests__/prepare-audiomass.test.mjs`. Expect absence of the packager or editor policy.
- [x] Import the pinned source. Capture original paths, upstream notices and the fork diff in `UPSTREAM.md`. Retain AudioMass's multitrack waveform, playback and mixer. Embed the reviewed classic scripts and styles when packaging. The frame uses text controls and leaves out the standalone recorder, storage, remote loading, workers, single-file runtime and the Tab shortcut for centering the playhead. Build to the generated versioned directory before Next starts. [Upstream multitrack source](https://github.com/pkalogiros/AudioMass/blob/21f5ee1362a47be6f0dbe6e4969a15e43d21b044/src/multitrack.js)

  ```text
  /audiomass/v1/index.html
    X-Frame-Options: SAMEORIGIN
    Content-Security-Policy: sandbox allow-scripts; frame-ancestors 'self'; default-src 'none'; script-src 'sha256-<packaged script hash>'; style-src 'unsafe-inline'; connect-src 'none'; frame-src 'none'; worker-src 'none'; form-action 'none'; base-uri 'none'
    Referrer-Policy: no-referrer
  ```

  Generate the document and script hash from the same source. Older Safari releases block same-origin script and stylesheet URLs inside opaque sandboxes. The hash allows the packaged script to execute while the sandbox remains opaque. Check that the frame makes no subresource requests and that other routes retain their existing policies. The standalone Dockerfile already copies `public`. [WebKit fix](https://results.webkit.org/commit?id=315247%40main&repository_id=webkit) · [Next.js standalone output](https://nextjs.org/docs/pages/api-reference/config/next-config-js/output)
- [x] Run the same Node tests and `bun run --cwd apps/tldw-frontend build:prod`. Start the standalone quickstart image built from the overlay's [WebUI Dockerfile](../../../Dockerfiles/Dockerfile.webui) on loopback. Verify the document's MIME type, headers and script hash, and check the downloadable notices byte for byte.

### Task 2. Bind the frame and prove fixture playback and mixdown

**Files** Create `apps/packages/ui/src/components/Option/AudioStudio/sectionEditorBridge.ts`, its `__tests__/sectionEditorBridge.test.ts` and `apps/tldw-frontend/vendor/audiomass/tldw-bridge.js`. Create `apps/tldw-frontend/e2e/workflows/audio-studio-audiomass-frame.spec.ts` and the shared fixture HTML and TypeScript under `e2e/workflows/fixtures/`. Add targeted browser projects to `apps/tldw-frontend/playwright.config.ts`. Task 7 wires the shared route to the Next-only frame URL.

**Produces** `connectSectionEditor(frame: HTMLIFrameElement, src: string, signal: AbortSignal): Promise<SectionEditorPort>`. The port exposes a typed request for each supported command, `onDirty(listener: (dirty: boolean) => void): () => void` and `close(): void`. Stage 1 implements fixture `loadSource`, `restore`, `mixdown` and `stop`. Each request and response carries the same request ID. The only unsolicited event is a validated dirty-state flag. Task 6 completes the production command data and adds `readArrangement`, `readDerivedSource` and `setEditLocked`.

- [x] Test one accepted handshake with hello arriving before and after the first iframe load, wrong source, origin and nonce rejection, duplicate hello, navigation, abort and timeout. Include a pending request invalidated by navigation, a mismatched or truncated response and a WAV over the byte limit.

  ```ts
  expect(acceptsEditorHello({ source: frameWindow, origin: "null", nonce: liveNonce }, frameWindow, liveNonce)).toBe(true)
  expect(acceptsEditorHello({ source: retiredWindow, origin: "null", nonce: liveNonce }, frameWindow, liveNonce)).toBe(false)
  ```

- [x] Run `bun run --cwd apps/packages/ui test src/components/Option/AudioStudio/__tests__/sectionEditorBridge.test.ts`. Expect a missing bridge or an unhandled command.
- [x] Register the parent listener before assigning the editor URL to its new iframe. Set `sandbox="allow-scripts"` and pass a fresh nonce and exact parent origin in the fragment. The frame sends its port once after initialization. Accept it from the current window with origin `null`, matching nonce and exactly one transferred port. Wait for both the first load of the editor URL and the matching hello before sending data. Invalidate the port on a later load and use a fresh iframe and nonce to reconnect. Close ports, cancel the pending request and stop playback on exit. Validate command, matching response type and byte size before using a response. Keep one command in flight.

  ```js
  const channel = new MessageChannel()
  window.parent.postMessage({ type: "audiomass-ready", nonce }, parentOrigin, [channel.port2])
  ```

  Bundle the real parent bridge with `bun build --target=browser --format=iife` for a test-only harness. In Playwright, serve the harness HTML and its classic script on a fixture path on the real WebUI origin, with the parent page's policy. Load the editor document from the running WebUI. For native Safari, mount the same harness in a temporary test-only public directory on that origin before startup. Use a one-second 48 kHz mono fixture with a tone, a silent gap and a final impulse. Check that a user gesture starts audible playback and the stereo mix has 48,000 frames with the last impulse present. Verify focus in both directions using each browser's keyboard navigation for buttons. Capture child requests and check for browser policy or Web Storage errors. Remove harness files from the test deployment after the run.
- [x] Run the bridge unit suite, then run the same browser spec with the dev WebUI and with `TLDW_WEB_AUTOSTART=false TLDW_WEB_URL=http://localhost:8080 bun run e2e:pw e2e/workflows/audio-studio-audiomass-frame.spec.ts --project=chromium --project=audiomass-firefox --project=audiomass-webkit` from `apps/tldw-frontend` against the standalone image. Run the same fixture interaction in desktop Safari with the deployed headers. Record browser versions and outcomes. Resolve failures within the frame boundary before starting Stage 2. Commit the qualified bridge and fixture.

Chromium 159.0.8154.6, Firefox 159.0 and Playwright WebKit 27.2 passed on the dev WebUI and the standalone Docker image. Native Safari 26.5.2 passed on the standalone build and Docker image using Option-Tab for buttons. The fixture returned 48,000 stereo frames with the tone, silent gap and final impulse intact. The editor made zero subresource requests. Packaging tests, typecheck, targeted lint and 109 Audio Studio tests passed on the Node 20 toolchain. The WebUI route is wired in Task 7.

## Stage 2 — Persist section audio

**Status** Complete

**Goal** Save and reopen an authorized section edit with immutable file references under the project and quota rules.

**Success criteria** Arrangement-only saves transfer zero audio bytes. Stage upload, publish and receipt replay survive interruption on both DB backends. Archived audio remains available to its owner.

**Tests** Schema bootstrap and migration, Hypothesis manifest invariants, owner-scoped HTTP and binary transport, archive race, missing response replay, and quota scan reconciliation.

### Task 3. Define the manifest and independent section head

**Files** Create `tldw_Server_API/app/core/Audio_Studio/section_editor.py` and `tldw_Server_API/tests/Audio_Studio/unit/test_section_editor.py`. Modify `Collections_DB.py`, `audio_studio_schemas.py`, `tldw_Server_API/app/core/DB_Management/backends/pg_rls_policies.py` and `tldw_Server_API/tests/Collections/test_collections_postgres_bootstrap.py`.

**Produces** `SectionEditManifest`, `WavInfo` and `validate_section_manifest(manifest, source_info) -> int` returning total output frames. Collections exposes an owner-bound section snapshot with an absent head represented as version 0. Local DB writes use the existing Collections transaction boundary.

- [x] Test existing project rows read with version 0 and original project revision. Generate valid trims and intervals with Hypothesis, then mutate bounds to prove out-of-range edits are rejected. Check duplicate IDs, missing tracks, missing and foreign source refs, invalid pair membership, incompatible schema versions and non-finite gain. Test an upgraded PostgreSQL catalog under the restricted serving role with the pilot off, including existing project operations.

  ```python
  section_end = max((c.start_frame + c.source_out_frame - c.source_in_frame for c in clips), default=0)
  assert section_end <= 5 * 60 * 48_000
  assert source_frames_at_48k == wav.frames * 48_000 // wav.sample_rate_hz
  ```

- [x] Verify the manifest and section head regressions fail before the implementation exists.
- [x] Add an additive `audio_studio_section_audio` table keyed by project row and section ID with `audio_state_version`, nullable `edit_revision_id` and nullable `ready_artifact_id`. Add SQLite and PostgreSQL DDL and register the table's columns and key with the runtime checks. Attach the Collections ledger RLS policy in the same migration as the table and populate its owner ID from the scoped project. Apply migrations with the schema owner before starting restricted API or worker roles, even on deployments leaving the pilot disabled. Reuse the existing revision store for `section_audio.save` rows. Store the manifest, source metadata and observed project revision as provenance. Use `_insert_audio_studio_revision(..., connection=conn)` inside the new section transaction.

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
- [x] Rerun the manifest and Collections regressions. Verify fresh and upgraded DBs, repeated startup and PostgreSQL serving-role ownership using the repo fixtures.

### Task 4. Stage bounded WAV bytes with a single quota allocation

**Files** Create `tldw_Server_API/app/core/Audio_Studio/section_audio_storage.py` and `section_wav.py` with unit tests. Cover staging through the shared editor HTTP integration suite. Modify `Collections_DB.py`, `db_path_utils.py`, `storage_quota_service.py`, the Audio Studio endpoint and schema files, and the existing `storage_cleanup_service.py` cycle. Regenerate API types for the new stage routes.

**Produces** `inspect_section_wav(path: Path) -> WavInfo`, `reserve_section_stage(scope, request) -> SectionAudioStage`, `write_section_stage(scope, stage_id, body) -> SectionAudioStage`, and `sweep_expired_section_audio(owner, now) -> int`. Here `scope` is the authenticated owner with resolved project and section rows and `body` is the request's async byte iterator.

- [x] Test invalid RIFF headers, compressed and float formats, unsupported channels and sample width, truncated PCM, wrong digest, a stream exceeding its reserved length with no length header, lost response, and two writers for one stage. Pause reservation or upload across the expiry sweep. Inject interruption after AuthNZ commits and before the stage acknowledges, and an unlink error during cleanup. Verify a successful stage contributes one quota charge after a storage rescan.

  ```python
  if bytes_written + len(chunk) > stage.byte_length:
      raise SectionAudioTooLarge("section_audio_byte_limit")
  ```

- [x] Run the storage and editor HTTP tests and observe missing staging behavior before implementation. Use `test_section_audio_editor_api.py` for the HTTP staging cases.
- [x] Check the default-off gate before admitting a new stage or reading upload bytes. Create the private owner directory before committing an allocation intent so the sweep can find the owner on PostgreSQL even if the next call never runs. Persist the stage UUID, owner/project/section, length, digest, 24-hour expiry, write state and optional original source before asking AuthNZ to reserve. Count pending and uploaded stages until promotion or completed cleanup against the 256 MiB per-owner staging budget. Serialize the check and row creation with a PostgreSQL transaction-scoped owner lock or the SQLite write transaction. Resolve the canonical AuthNZ UUID from the authenticated owner ID, including the seeded single-user account. Retain the original owner identity for cleanup.
- [x] Serialize AuthNZ reserve, upload and expiry with the same allocation guard. Re-read the stage state after acquiring it. Reuse the exact candidate key on an unknown outcome, and require a confirmed active allocation before upload. Run the AuthNZ call outside the Collections transaction. Read the body with `Request.stream()` under a 120-second server deadline. Count bytes before each write. Set the OpenAPI body to raw binary `audio/wav` using the existing binary route pattern. Run the ingestion validator with its WAV allowlist, then verify the actual RIFF/PCM header, frame alignment, byte length and digest. [Raw binary OpenAPI precedent](../../../tldw_Server_API/app/api/v1/endpoints/skills.py#L847)
- [x] Write under the private `audio_studio_section_audio` owner directory. Exclude this directory from both legacy quota scans, as for chat assets. Atomically rename complete audio on the same filesystem. Promote the file by committing its Collections artifact row while keeping the original allocation. For expiry, retire the stage before deleting bytes so it cannot be resumed. Protect published inputs and active writers using the same file guard pattern. An unlink error keeps cleanup pending and quota charged. Release only after verified absence and reconcile the original release after interruption. Run the scoped expiry sweep even if the editor is later disabled. [Ingestion staging](../../../tldw_Server_API/app/core/Ingestion_Media_Processing/staged_upload.py) · [Files cleanup](../../../tldw_Server_API/app/services/file_artifacts_export_gc_service.py)
- [x] Rerun the storage and upload tests. Send a valid 64 MiB WAV directly and through the quickstart rewrite. Reject an oversized or truncated body without committing the stage. Verify direct streaming and the quickstart buffering limit separately. Regenerate the API types and commit the stage and quota path. [Next.js request buffering](https://nextjs.org/docs/app/api-reference/config/next-config-js/proxyClientMaxBodySize)

### Task 5. Commit edits and mixes, recover receipts and allow archive reads

**Files** Add `section_edit_service.py` alongside `section_editor.py` and `section_audio_storage.py`. Modify `Collections_DB.py`, `audio_studio.py` and `audio_studio_schemas.py`. Add `tldw_Server_API/tests/Audio_Studio/integration/test_section_audio_editor_api.py` and extend the PostgreSQL Collections tests. Regenerate `apps/packages/api-types/{paths.d.ts,openapi.fingerprint.json}`.

**Produces** `read_section_editor(scope, operation=None, request_key=None) -> SectionEditorRead`, `save_section_edit(scope, request) -> SavedSectionEdit` and `publish_section_mix(scope, request) -> AudioStudioArtifactResponse`. Project detail exposes `section_editing_enabled` and `has_section_audio` for the WebUI. Artifacts use distinct `section_audio_source`, `section_audio_mix` and, in Stage 4, `ready_export_wav` types.

- [x] Write endpoint tests for two tabs saving from version 0, a generation job completing across a save, same-key replay after a later edit, changed body with the original key, late mix upload for the previous revision and archive racing with publication. Return a recovered receipt and a different current head in the same read. Verify stage promotion retains one charge after a quota rescan. Parameterize archive access across listing, authenticated media, ticket mint and redemption. Test an older project and both auth modes.

  ```python
  saved = put_edit(expected=0, key="original-save-key")
  assert put_edit(expected=0, key="second-tab-edit").status_code == 409
  assert put_edit(expected=0, key="original-save-key").json() == saved.json()
  assert get_project().json()["current_revision_id"] == before_project_revision
  ```

- [x] Run the editor HTTP tests and observe missing editor resources or save/replay behavior before implementation.
- [x] Factor same-transaction helpers for artifact insert and receipt write from the existing Collections methods. Scope the receipt namespace to project, section and operation. Authorize the scope and resolve the exact receipt before applying liveness or version preconditions on a new write. Lock the live project and section, then check the receipt again before applying the version condition so a concurrent same-key winner can replay. Resolve complete sources, validate their WAV metadata and rewrite stage IDs to artifact IDs. Promote a staged original referenced by a derived source in the same transaction. Resolve the exact input edit and frame count when publishing a mix. Keep mix publication independent of the Ready pointer and of the section version. Store the result with the receipt before returning.
- [x] Keep the capability checks on new reserve, upload, save and mix publication. Read the requested receipt and current editor head in one owner-scoped snapshot. Resolve a committed manifest's source metadata by exact artifact IDs. When a generated source lacks frame metadata, inspect the bounded WAV outside the read transaction and validate its pin when saving. Use existing project artifact pagination for other take and mix candidates. Allow owned archived metadata and media reads, including large downloads through existing ticket checks, only on the read and ticket paths. Resolve the dedicated storage root for the new artifact types only. Keep the legacy render/export input allowlists.
- [x] Run `python -m pytest tldw_Server_API/tests/Audio_Studio -q` and `bun run --cwd apps/tldw-frontend generate:api-types` from the activated environment. Verify the PostgreSQL write/receipt and archive races with the established fixture. Commit the backend, generated contracts, tests and task record.

Stage 2 verification passed for the save and reopen HTTP flow on SQLite and PostgreSQL Collections, including a restricted-role migration, concurrent same-key save, archive race and archived ticket redemption. The same 64 MiB WAV passed through direct Uvicorn and the production Next quickstart rewrite. The direct API rejected one byte over its reservation, and the rewrite rejected a chunked body above its buffer limit. The final targeted suites passed 381 tests. The existing unrelated file-export test failed with an unseeded AuthNZ owner on both Stage 1 and Stage 2. The OpenAPI fingerprint and committed path union match the generated schema.

## Stage 3 — Open, edit, save and render from the WebUI

**Status** Complete

**Goal** Complete the spoken-section editing flow with real artifacts and verified persistence.

**Success criteria** A user can open a generated take, add local or recorded audio, edit, save and reopen the arrangement, and render the committed snapshot. Switching owner releases audio state. A dropped response can be resolved without uploading or writing again under a new key.

**Tests** Frame mix and effect fixtures, React and transport regressions for dirty state and receipt recovery, then a browser test against the real section API.

### Task 6. Round-trip frames, effects and bounded buffers in the fork

**Files** Modify `apps/tldw-frontend/vendor/audiomass/{multitrack.js,state.js,tldw-bridge.js}` and the runtime list. Create `apps/tldw-frontend/vendor/audiomass/tldw-pcm.js`, `apps/tldw-frontend/scripts/__tests__/audiomass-pcm.test.mjs`, `apps/packages/ui/src/utils/encode-pcm-wav.ts` and `apps/packages/ui/src/utils/__tests__/encode-pcm-wav.test.ts`. Extend `audio-studio-audiomass-frame.spec.ts`.

**Consumes** The frame commands from Task 2 and manifest shape from Task 3. `loadSource` accepts a local source ID, verified media shape and private WAV buffer. `restore` consumes a manifest and previously loaded IDs. `readArrangement` returns that shape using loaded IDs and bounded derived-source metadata. `readDerivedSource` returns one derived buffer at a time on request. `setEditLocked` acknowledges when user edits and hotkeys are held. `mixdown` uses the locked, restored edit and returns float PCM channels and an integer frame count. The parent encodes the returned PCM.

- [x] Add the 27-frame regression and assert mono and stereo panning, clip and track mute/gain, solo, master gain, fade and overlap edges, silence and the final impulse. Compress a selected source range and verify the tail, frame count and unaffected sibling and undo buffer. Normalize a silent selection and a selection with a known peak. Include a 64 MiB low-rate WAV whose 48 kHz float PCM would exceed the decoded limit. Assert rejection before decode. Render a valid five-minute stereo fixture whose float channels exceed 64 MiB.

  ```js
  assert.equal(secondsToEditorFrame(27 / 48_000), 27)
  assert.equal(renderLengthFrames([{ start_frame: 13, source_in_frame: 4, source_out_frame: 18 }]), 27)
  ```

  ```ts
  expect(() => encodePcm16Wav([Float32Array.of(Infinity)], 48_000)).toThrow(RangeError)
  expect(new DataView(encodePcm16Wav([Float32Array.of(0)], 48_000)).getUint32(40, true)).toBe(2)
  ```

- [x] Run `node --test apps/tldw-frontend/scripts/__tests__/audiomass-pcm.test.mjs` and the frame spec. Expect the timebase/encoding unit tests or the new mix fixtures to fail.
- [x] Use `Math.round(seconds * 48000)` at the upstream adapter boundary. Calculate source offsets, clip ends and render length in frames. Decode and preserve channel count at 48 kHz. Reuse upstream clip and track controls, adding clip gain/mute and sharing gain, pan and fade envelope rules across live and offline playback. Apply only configured crossfades with overlap greater than 240 frames on the same track. Keep pair IDs across a move. Process compression into a copy using the compressor tail and align the selected frames after removing delay. Store effect-derived audio as WAV, with its source lineage when known. Use text nodes for user labels. Stage the quantized effect result and use those samples on reopen, playback and render.
- [x] Calculate bytes across unique live and undo buffers. Estimate decoded bytes from `ceil(source_frames * 48000 / source_sample_rate) * channels * 4` before decode. Use bounded RIFF metadata reads for local files and older takes that lack trusted frame metadata. Enforce decoded limits again after decode. Use the 64 MiB HTTP limits for WAVs and validate PCM messages by exact frame count, channel count and operation budget. A five-minute stereo float mix takes about 110 MiB before encoding. Copy samples into transfer-owned buffers when the renderer or undo still needs the originals. Count temporary decode, clone, channel transfer and encoding copies. Prune oldest history to make room when possible. A refused operation keeps the arrangement intact. Build the parent-side `encodePcm16Wav(channels: readonly Float32Array[], sampleRate: number): ArrayBuffer` for capture, committed stereo render and derived sources. Reject non-finite and out-of-range samples before encoding. [Current WAV encoder](../../../apps/packages/ui/src/utils/audio-concat.ts#L40) · [Web Audio buffer ownership](https://www.w3.org/TR/webaudio/#AudioBuffer)
- [x] Rerun the PCM, encoder and packaged browser tests. Compare float playback fixtures with the offline fixture before PCM quantization, and compare saved/reopened WAV data at the frame boundaries. Commit the fork adapter and fixtures.

### Task 7. Connect the WebUI to saves, imports, capture and mix publication

**Files** Create `SectionAudioEditor.tsx`, `__tests__/SectionAudioEditor.test.tsx` and `apps/tldw-frontend/e2e/workflows/audio-studio-audiomass-section.spec.ts`. Modify `AudioStudioPage.tsx`, `AudioStudioSession.tsx`, `SpeechSections.tsx`, `ProjectSidebar.tsx`, `ArtifactOutput.tsx`, `generationPayload.ts`, `useAudioStudioProjects.ts`, `services/audio-studio.ts` and its tests. Pass the optional frame URL through `apps/tldw-frontend/pages/audio-studio.tsx` and `apps/packages/ui/src/routes/option-audio-studio.tsx`. Extend `apps/packages/ui/src/hooks/useAudioRecorder.ts` and `apps/packages/ui/src/audio/source-types.ts` for the capture owner.

**Consumes** The editor read, stage, save and mix endpoints and the frame port. Extend the Audio Studio service with `readSectionEditor`, `reserveSectionStage`, `uploadSectionStage`, `saveSectionEdit` and `publishSectionMix`, using the request/response types in the HTTP contract. Each method takes project and section IDs and the current Audio Studio request scope.

- [x] Test first-open auto-seeding with the existing matching WAV, reopening a saved edit instead of reseeding, an empty arrangement without a match, explicit Replace take with out-of-range trims, lost uploads and lost saves, unload and cross-owner cleanup, and disabled editor with saved playback. Cover an iframe edit racing Save, a recovered save that a second tab has already superseded, and recording bytes received after a duration limit or owner change. Include keyboard and focus return on close.

  ```ts
  expect(await savedArrangementAfterReload()).toEqual(saved.manifest)
  expect(uploadRequestsForArrangementOnlySave).toHaveLength(0)
  expect(publishMix).toHaveBeenCalledWith(projectId, sectionId, expect.objectContaining({ edit_id: saved.edit_id }), scope)
  ```

- [x] Run `bun run --cwd apps/packages/ui test src/components/Option/AudioStudio src/services/__tests__/audio-studio.test.ts src/hooks/__tests__/useAudioStudioProjects.test.tsx`. Expect the new route actions or editor flow tests to fail.
- [x] Open one full-width editor from a saved section. Use the current take matcher for first open, then check whether the take fits the editor's media limits. A take too large to open can still be used for a Ready export when eligible. Existing WAV takes, file selection and parent-side recording add sources. Give the existing recorder an optional Audio Studio capture owner and duration and byte ceilings, preserving its current defaults. Stop at the available budget, count delivered bytes before retaining them and reject an over-limit take before decoding it. Release late streams and buffers. Verify decoded frame count before adding a recording to the selected track. Replacing a take keeps placement and calls out invalid trims for explicit repair. [Recorder lifecycle](../../../apps/packages/ui/src/hooks/useAudioRecorder.ts#L102) · [MediaRecorder chunk timing](https://developer.mozilla.org/en-US/docs/Web/API/MediaRecorder/dataavailable_event)
- [x] Use the shared scoped request transport for JSON and raw WAV, setting the 120-second binary timeout and byte cap only on editor transfers. Reuse the bounded arraybuffer response path and binary body support. Apply scope and abort checks before and after each request and transfer. Stage only imported, recorded and effect-derived bytes used by the current snapshot. Send a single mutation key and snapshot, then replace local refs with committed artifact IDs. For an unknown result, keep the draft and replay the key and payload. Keep only scoped identifiers in tab storage for the read-only receipt check after reload. On a visible version conflict, let the user reload or deliberately retry the retained draft against the shown version with a new key.
- [x] Keep Save, Render and Ready status separate. Lock the iframe and await its acknowledgement before taking a snapshot. The frame holds mutating controls and shortcuts during the lock. Block render on dirty edits and pending effects. After save, use the committed manifest and exact WAV samples for derived sources. A receipt confirms the original save and a newer server head stays current. If those revisions differ, show the newer revision and reload or resolve the draft explicitly before rendering. Offer Save and close, Discard and Keep editing on dirty navigation. Wait for acknowledgement or receipt before Save and close. Add the browser unload prompt and accessible progress, errors, named controls and focus restore. Cancel requests, stop capture and release buffers on close or session change. Show which saved source failed to load and keep its saved arrangement intact.
- [x] Add an Archive action that sends the current project revision to the existing endpoint after confirming audio retention. Add an Archived view using the existing archived project list and the owner-scoped artifact list, with downloads via `ArtifactOutput`. Keep editor features behind the server capability and the Next-only frame URL. Show legacy timeline access before the first section edit when the project has legacy tracks or clips.
- [x] Rerun the failing suite and `bun run --cwd apps/tldw-frontend typecheck`. Run the section E2E with real uploaded WAV bytes and server-issued artifacts. Assert save/reopen, a rendered mix with the correct frame count, and an archived download. Commit the section workflow.

Stage 3 passed 248 targeted WebUI tests and 21 PCM and packager tests. The production standalone build and Next typecheck passed. Chromium, Firefox and WebKit verified saving through the real section API, reopening a committed manifest, rendering its exact frame count and downloading after archive. Each engine rendered a five-minute stereo fixture. Browser checks also covered focus return and a dropped save acknowledgement. Chromium verified saving and reopening a recording with a synthetic microphone. The Firefox and WebKit capture cases were skipped because this fixture uses Chromium's synthetic device. Real-device capture, native Safari and rollout checks are part of Stage 5.

## Stage 4 — Select Ready audio and export a reviewed project

**Status** Complete

**Goal** Make explicit Ready choices and assemble a full or partial ordered WAV through the existing Jobs surface.

**Success criteria** Each included section has an explicit audio selection. An unfinished section can be omitted for one export. A queued job and its output remain bound to the approved order and artifact bytes across edits and retries.

**Tests** Section audio concurrency, review hashing and scope, legacy and Ready Jobs coexistence, restricted PostgreSQL Jobs and Collections roles, PCM and converter worker fixtures, and WebUI summary and admission recovery.

### Task 8. Store Ready choices and admit the reviewed inputs

**Files** Create `tldw_Server_API/app/core/Audio_Studio/ready_export.py` and `tldw_Server_API/tests/Audio_Studio/integration/test_ready_export_api.py`. Modify `Collections_DB.py`, `audio_studio.py`, `audio_studio_schemas.py`, `jobs.py` and the receipt-backed Jobs admission contract. Regenerate the committed API types.

**Produces** `change_section_ready(scope, request) -> SectionReady`, `build_ready_export_review(collections_db, project_row_id, omitted_section_ids) -> ReadyExportReview` and `enqueue_ready_export(job_manager, collections_db, project, request)`. The API projects the admitted Job to `AudioStudioJobStateResponse`. Use internal job type `audio_studio_ready_export` in domain `audio_studio`, queue `default`, and the existing project batch group. The immutable job payload contains the project and revision IDs, review ID and the ordered included rows with artifact hashes, audio state versions, edit IDs, and provenance. Ready admission uses the Jobs exact-payload policy to reject redaction and truncation before creating a Job or receipt. Return all rows, including omissions, to the review UI.

- [x] Test saved A remains Ready after rendering B and after regeneration. Verify the generated-take route accepts an eligible same-section take and refuses foreign artifacts. Test clearing, omission and all-omitted rejection, new review after project reorder, request replay after the live review changes, active conflict, duplicate admission and coexistence with an active legacy job. Include a project that used only generated Ready selections. Disable the pilot and verify that project can still queue. Check that a never-enabled project cannot create Ready state through the API.

  ```python
  assert replay(request_a).job_id == admitted_a.job_id
  assert after_reorder.review_id != review_a.review_id
  assert admitted_payload["sections"] == approved_included_rows
  ```

- [x] Run `python -m pytest tldw_Server_API/tests/Audio_Studio/integration/test_ready_export_api.py -q`. Expect missing Ready or review endpoints.
- [x] Update the Ready pointer and section version in one transaction using the existing section write and receipt order. For a new Ready mutation or export, require the pilot capability or existing section audio on an active spoken project. Count a saved section head even if it only recorded a generated-take selection. In one Collections snapshot read the project revision, ordered sections, audio state versions and pinned metadata. Retain original order, including ties by section ID. Validate omitted IDs belong to the live project. Hash canonical UTF-8 JSON with sorted object keys and stable array order. Include project ID and revision, all section IDs/titles and inclusion flags, and included rows' audio versions, artifact IDs, content hashes and edit IDs. Allow review of incomplete selections. Require at least one included section and every included selection to be eligible at queue time.
- [x] Build a `CreateJobCommand` and `IdempotentOperationCommand`. Hash the project-bound client key separately from the request fingerprint. Use the review digest and canonical omission IDs to bind the request. Set `batch_group` and `operation_scope` to `audio-studio:<project_id>` and leave the Jobs create key unset. Replay by exact owner/key and fingerprint before rebuilding the review or checking new-work admission. For a fresh request, compare the fresh digest and submit the captured payload. Translate stale review, key reuse and active conflicts to distinct `409` codes. Set receipt expiry to 31 days after admission to satisfy the Jobs minimum. Add the job type to owner project listing and queued cancellation. Use `get_job_or_archived_by_uuid` for exact Ready job status and verify owner, project, domain and type before returning it. Allow this read on an owned archived project. Preserve legacy creation and polling. Document operator-configured Jobs allowlists. [Jobs operation contract](../../../tldw_Server_API/app/core/Utils/jobs_operation_contracts.py#L1282)
- [x] Run the Ready API test and `tldw_Server_API/tests/Audio_Studio/integration/test_audio_studio_render_export_api.py` with both configured Jobs backends. Assert a different owner's key or job ID cannot resolve. Regenerate API types and commit the selection and admission contract.

### Task 9. Assemble the reviewed WAV and publish once per Job

**Files** Create `ready_export_worker.py`, `artifact_storage.py`, `tldw_Server_API/tests/Audio_Studio/unit/test_ready_export_worker.py` and `tldw_Server_API/tests/Audio_Studio/integration/test_ready_export_worker_api.py`. Modify `section_audio_storage.py`, `jobs_worker.py`, `tldw_Server_API/app/core/TTS/audio_converter.py` and `Collections_DB.py`. Extend `test_ready_export_api.py` for worker completion and status.

**Consumes** The Ready-export job payload and existing owner-scoped worker factory. **Produces** `run_ready_export(job, *, collections_db) -> dict` with status and durable output artifact ID, bound to the Job UUID. An asynchronous wait for the owner-scoped Job file lock lets an overlapping lease reuse a published result before reserving more quota.

- [x] Test concatenation of a compatible stereo mix, a 24 kHz mono generated take and an intentional silence. Cover short generated files and odd resample lengths with real FFmpeg. Include missing or altered pinned bytes, a converter exceeding its output budget, an output larger than RIFF limits, archive during assembly, retry after commit, an interrupted attempt and two simultaneous finishers. Keep the Jobs heartbeat running during a slow disk copy.

  ```python
  with wave.open(str(completed_path), "rb") as result:
      assert (result.getframerate(), result.getnchannels(), result.getsampwidth()) == (48_000, 2, 2)
      assert result.readframes(first_mix_frames) == first_mix_pcm
  ```

- [x] Run `python -m pytest tldw_Server_API/tests/Audio_Studio/unit/test_ready_export_worker.py -q`. Expect missing Ready dispatch or bounded WAV assembly.
- [x] Resolve the exact owner, live project and recorded artifact/hash for each included section. Hash bounded reads of the immutable bytes used for processing. Preserve compatible PCM frames. For incompatible generated WAV takes, add a bounded PCM output path to `AudioConverter` using the same sample-rate, channel and codec options as `convert_to_wav`. Stream FFmpeg's raw stereo PCM to a reserved attempt file. Cap accepted bytes before each write, terminate the subprocess on error or timeout, and require nonempty, frame-aligned output even on a successful process exit. Bound the conversion with trusted source metadata and use verified output frames for joining. A short take that converts to zero frames fails with its section identified. Temporary raw PCM avoids guessing the size of FFmpeg's WAV headers. [Existing audio converter](../../../tldw_Server_API/app/core/TTS/audio_converter.py#L256)
- [x] Preflight the output against `36 + 4 * total_frames <= 2**32 - 1` and reserve its bytes before writing. Join in bounded blocks, count the frames written and leave legacy WAV rendering compatible. Run blocking reads, hashing and writes off the Jobs event loop so the lease can renew. Return allowlisted section IDs and stable error reasons through owner-scoped job status. [Worker lease renewal](../../../tldw_Server_API/app/core/Jobs/worker_sdk.py#L476)
- [x] Use unique attempt files on the shared owner volume and reuse the allocation and cleanup mechanism from Task 4. Under the live-project guard, publish one WAV plus ordered provenance and a receipt keyed by the owner and Job UUID. A retry reuses a committed output that is still retained. An archive that wins before publication prevents an output and reports a terminal reason. Retire losing or expired attempts and release after confirmed byte removal. Deploy the new handler on every worker consuming the Audio Studio queue before enabling Ready admission.
- [x] Rerun the worker, render/export and Ready admission tests. Include a checksum on the published artifact, a failure immediately after publication and before Jobs completion, and a retry that returns that same artifact. Record the worker and output path in the Stage 4 commit.

### Task 10. Add Ready actions, review and output recovery to the WebUI

**Files** Create `SectionReadyAudio.tsx`, `ReadyExportPanel.tsx` and `__tests__/ReadyExportPanel.test.tsx`. Modify `SpeechSections.tsx`, `SectionAudioEditor.tsx`, `RenderExportPanel.tsx`, `useAudioStudioJobs.ts`, `audioStudioAdmission.ts`, `ArchivedAudioStudioProjects.tsx` and `services/audio-studio.ts`. Extend `audio-studio-audiomass-section.spec.ts`.

**Consumes** The Ready and review/queue routes, existing owner-scoped artifact playback and project jobs. Add `changeSectionReady`, `reviewReadyExport`, `queueReadyExport` and `getReadyExportJob` to the client service with the HTTP contract above.

- [x] Test **Use generated take** and preview without loading the iframe, mix A still Ready after rendering B, choosing an unedited take with saved edits, an unfinished included section blocking confirmation, and a successful explicit omission. Test stale review refresh with no auto-submit. Simulate a lost admission response, a Job already in the archive when the tab reloads and a saved pre-pilot admission intent. Verify stored mixes remain available after disabling editing.

  ```ts
  expect(screen.getByRole("checkbox", { name: "Include Scratch" })).toBeChecked()
  expect(screen.getByRole("button", { name: "Queue export" })).toBeDisabled()
  ```

- [x] Run `bun run --cwd apps/packages/ui test src/components/Option/AudioStudio src/services/__tests__/audio-studio.test.ts`. Expect the Ready controls or admission recovery tests to fail.
- [x] Display current draft, latest render and Ready selection independently. Preview a mix or generated take before marking it Ready. Show whether it uses unedited, older or unverifiable audio. Default to all live sections included, with omissions local to the current review and visible in saved order. Require confirmation of an updated review. Extend the existing admission-intent parser and dispatch for the Ready request shape while preserving pre-pilot intents. Store the scoped key, review ID, omission IDs and first submission time before dispatch. Reuse the same request for unknown admission outcomes within 30 days of first dispatch, then require a fresh review for new work. Use the exact status endpoint for a known Ready Job missing from the active project list. Clear its pending intent after terminal status and artifact refresh. Keep published output discoverable from the project artifacts after a browser restart. [Admission recovery](../../../apps/packages/ui/src/components/Option/AudioStudio/audioStudioAdmission.ts#L22) · [Active job listing](../../../tldw_Server_API/app/core/Jobs/manager.py#L6080)
- [x] Run the same Vitest suite, WebUI typecheck and the section E2E from Stage 3 with Ready choices, omission, export completion, order and retained access when editing is disabled. Record the Ready workflow in the Stage 4 commit.

Stage 4 passed 393 Audio Studio and Collections tests across SQLite and PostgreSQL, including enforced owner policies. The Jobs receipt compatibility suite passed 96 tests and the legacy converter suite passed 20. The WebUI passed 298 tests and Next typecheck. Chromium, Firefox and WebKit passed 25 browser tests. The microphone fixture ran in Chromium and skipped in Firefox and WebKit. An optimized Quickstart build and same-origin Ready export smoke passed. Bandit found no new issues in changed modules.

The backend run excluded the baseline PostgreSQL file-export test `test_export_job_failure_cleans_its_temp_file_under_rls`, which lacks its AuthNZ user fixture. Shared UI package-wide typecheck still reports 32 diagnostics in unrelated tests. Scoped UI TypeScript and lint passed. Operator-managed archive purge and pilot rollout qualification continue in Stage 5.

## Stage 5 — Finish archive cleanup and qualify the pilot

**Status** Complete.

**Goal** Make opt-in operation recoverable and qualify the full feature before a default entry-point change.

**Success criteria** Owner archive access and scoped cleanup work with concurrent writers and retries. The documented checks pass on the packaged production flow and both content DBs. The pilot requires a deliberate operator opt-in.

**Tests** Archived-project purge faults and replay, documented operator inspection, end-to-end API and browser compatibility, large transfers, memory, and audio parity.

### Task 11. Reclaim an archived project's pilot audio

**Files** Create `Helper_Scripts/purge_audio_studio_section_audio.py` and `tldw_Server_API/tests/Audio_Studio/integration/test_section_audio_purge.py`. Modify `section_audio_storage.py`, `Collections_DB.py`, the pilot artifact media handlers in `audio_studio.py` and `Docs/Audio_Studio.md`.

**Produces** `inspect_archived_section_audio(owner, project_id) -> PurgeSummary` and `purge_archived_section_audio(owner, project_id) -> PurgeSummary`. The command requires `--user-id` and `--project-id`, reports eligible bytes and artifacts by default, and writes only with `--apply`.

- [x] Test dry-run, an active project refusal, a different owner, queued retry, an active writer finishing, a range download held open during purge, a replayed ticket after tombstoning, partial deletion and repeat cleanup. Keep the fixture's legacy generated and export rows and bytes.

  ```python
  assert (await inspect_archived_section_audio(owner, project_id)).reserved_bytes == pilot_bytes
  assert get_legacy_artifact().content == original_legacy_bytes
  assert quota_bytes_after_second_purge == quota_bytes_after_first_purge
  ```

- [x] Run `python -m pytest tldw_Server_API/tests/Audio_Studio/integration/test_section_audio_purge.py -q`. Expect missing command or cleanup behavior.
- [x] Resolve the archived project under the specified owner scope and preview counts and reserved size. On apply, atomically retire pilot section heads, their edit revisions, affected receipts, pilot artifacts and staged attempts, while leaving a durable deletion list. Remove the project's section source pins so legacy generated takes return to the ordinary archive access policy. Leave their original files and quota accounting intact. Keep retired identities for old keys and Jobs retries. Use the allocation guard to wait or report pending files for active staging and export attempts. Acquire a read guard and recheck the artifact before opening pilot media. Hold the guard through range and full response streaming so deletion and quota release wait for any open file. Retired artifacts fail new media reads and ticket redemptions. Remove only resolved pilot files. Reconcile each release after verified removal and let the normal cleanup loop finish pending work. Document the dry-run, apply and retry commands, plus how to retrieve archived audio before applying.

  ```bash
  python -m Helper_Scripts.purge_audio_studio_section_audio --user-id 1 --project-id example-archived-project
  python -m Helper_Scripts.purge_audio_studio_section_audio --user-id 1 --project-id example-archived-project --apply
  ```
- [x] Rerun the purge and media ticket tests. On a fixture-only project, run the operator command with and without `--apply` and verify the expected scope. Commit the cleanup path and runbook.

### Task 12. Qualify the production pilot

**Files** Extend the targeted Audio Studio suites and `Docs/Audio_Studio.md`. Record the actual QA results on the implementation Backlog task. Update `tldw_Server_API/Config_Files/.env.example` with the pilot setting and the default-off behavior.

- [x] Run the following from the repository root after activating the workspace virtual environment. Run PostgreSQL with the existing test fixture or configured test DB and record actual coverage for both SQLite and PostgreSQL.

  ```bash
  python -m pytest tldw_Server_API/tests/Audio_Studio tldw_Server_API/tests/Collections/test_collections_schema_bootstrap.py tldw_Server_API/tests/Collections/test_collections_postgres_bootstrap.py -q
  bun run --cwd apps/packages/ui test src/components/Option/AudioStudio src/services/__tests__/audio-studio.test.ts src/hooks/__tests__/useAudioStudioProjects.test.tsx
  bun run --cwd apps/tldw-frontend typecheck
  bun run --cwd apps/tldw-frontend build:prod
  ```

- [x] Build and start the standalone quickstart WebUI and start a direct WebUI against an isolated server. Run both planned Playwright specs on Chromium, Firefox and WebKit. Give the transfer scenario its own timeout beyond the 120-second per-file budget so Playwright's default 60 seconds cannot end an otherwise valid run. Run the native Safari check. Exercise the following with deterministic WAVs, including a real generated take in each spoken workflow.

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

- [x] Run targeted frontend lint and Bandit on all touched Python code. Use the portable report convention in [ADR-006](../../ADR/006-bandit-report-path-portability.md). Verify generated API artifacts match the server and record return codes, browser versions and known skips in Backlog. Correct failures before opting into the pilot. Commit release documentation and tests with the verified stage status.
- [x] Verify recording, save and reopen with a physical microphone in an interactive browser session.

Chromium 159.0.8154.6, Firefox 159.0 and Playwright WebKit 27.2 covered the direct and Quickstart flows across the full and focused runs. Native Safari 26.5.2 covered keyboard editing, playback, exact mix output, and saving and reopening a recording from its mock microphone. Chromium used a synthetic device. Extension compatibility used the existing shared UI tests.

On 2026-12-11 the maintainer recorded a physical microphone take on macOS using the ChatGPT in-app browser and the standalone Quickstart WebUI. Saving advanced the section to audio revision 1. A full page reload followed by reopening the editor restored the clip. The authenticated media endpoint served the 6.66-second mono PCM16 WAV at 48 kHz, and its SHA-256 matched the saved source metadata. The cross-process file-lock test passed on macOS.

The same committed guard passed a cross-process check on Windows Server 2025 x64 with Python 3.12.10. Shared readers overlapped, exclusive locks rejected competing access, and both lock modes succeeded after release. The check verified the guard's source hash after normalizing checkout line endings. [Windows qualification run](https://github.com/rmusser01/tldw_server/actions/runs/48843756255)

Each 57,600,044-byte stereo WAV transfer fit the 120-second limit at 10 Mbps. The slowest was 67.55 seconds direct and 89.59 seconds through Quickstart. The audio budget estimated 172,800,044 bytes for decode, save and reopen and 403,200,044 bytes for mixdown. Aggregate Chromium process RSS peaked at 1.73 GiB direct and 1.40 GiB through Quickstart. Close and reopen measurements and the interrupted-transfer results are recorded in TASK-16158.5.

Archive cleanup uses the existing per-user catalog, quota reservations and recoverable file publication model. Media tickets use the existing database retry policy for transient contention observed during concurrent browser runs. [ADR-020](../../ADR/020-db-management-per-user-paths-and-content-backend.md) · [ADR-051](../../ADR/051-retry-backoff-schedules.md) · [ADR-070](../../ADR/070-native-chat-retained-byte-quota-authority.md) · [ADR-118](../../ADR/118-file-artifact-job-handoffs.md) · [ADR-157](../../ADR/157-audio-studio-section-editing-and-ready-mixes.md) · [Operator runbook](../../Audio_Studio.md#archived-audio-cleanup)

Before setting `TLDW_AUDIO_STUDIO_SECTION_EDITOR_ENABLED=1`, apply the database migration, deploy the Ready handler to all Audio Studio workers and verify they share the API's artifact volume. Check the retained-byte quota and available space on that volume. Usage quotas can be disabled or unset, and the 256 MiB staging budget does not limit retained audio. For the pilot, configure the existing per-user quota or use a bounded pilot volume. Set the environment flag on the API server after the release checks. A later default entry-point change needs the recorded pilot results. [Usage quota resolution](../../../tldw_Server_API/app/core/Usage/quota_resolver.py#L99)
