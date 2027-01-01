# Audio Studio

Audio Studio is the server-backed workspace for Narration, Podcast, and Briefing workflows. It replaces the Audiobook-first studio surface with `/audio-studio` while keeping `/audiobook-studio` as a compatibility interstitial/fallback route into Narration until migration is stable.

Music and SFX generation remain planned Audio Studio expansion areas. The remaining roadmap defers standalone music composition and full ACE-Step workflow work until the spoken-audio creator MVP and shared platform contracts are stable.

## Workflows

- Narration: long-form chapter narration, voice settings, subtitle-oriented output, and legacy Audiobook migration.
- Podcast: multi-speaker scripts with speaker-specific sections and speech generation.
- Briefing: source-driven sections for summaries, updates, and analyst notes.
- Music/SFX: planned prompt-based cues, beds, stingers, loops, and ambience through provider adapters such as ACE-Step.

The stabilization priority treats `narration`, `podcast`, and `briefing` as first-class spoken-audio workflows. Clients should pass workflow ids instead of inferring behavior from route names. `music` may appear in compatibility or experimental surfaces, but implementation planning treats ACE-Step and standalone music composition as later roadmap slices.

## Routes

- `/audio-studio`: canonical WebUI route.
- `/audio-studio?workflow=narration`: opens the Narration workflow.
- `/audio-studio?workflow=podcast`: opens the Podcast workflow.
- `/audio-studio?workflow=briefing`: opens the Briefing workflow.
- `/audio-studio?workflow=music`: planned/follow-up Music workflow; deployments may hide or disable it until the music adapter slice lands.
- `/audiobook-studio`: compatibility interstitial/fallback route that checks for local Audiobook projects and routes users into Narration without requiring a hard redirect during stabilization.

## API Overview

Base path: `/api/v1/audio-studio`

- `GET /workflows`: list supported workflow ids and labels.
- `GET /providers`: list configured generation providers without secrets.
- `POST /projects`: create a project.
- `GET /projects?workflow=narration`: list projects for the current user.
- `GET /projects/{project_id}`: fetch one project.
- `PATCH /projects/{project_id}`: update project metadata/settings with `base_revision_id`.
- `DELETE /projects/{project_id}`: archive a project with `base_revision_id`.
- `PUT /projects/{project_id}/sections/{section_id}`: upsert narration, podcast, or briefing sections.
- `PUT /projects/{project_id}/tracks/{track_id}`: upsert tracks for generated or imported assets.
- `PUT /projects/{project_id}/clips/{clip_id}`: upsert timeline clips.
- `POST /projects/{project_id}/generations`: queue speech or music generation.
- `GET /projects/{project_id}/generations/{job_id}`: inspect a generation job.
- `GET /projects/{project_id}/artifacts`: list generated, render, and export artifacts.
- `GET /projects/{project_id}/artifacts/{artifact_id}/media`: stream one allowed audio artifact.
- `POST /projects/{project_id}/renders`: queue a render job.
- `GET /projects/{project_id}/renders/{job_id}`: inspect a render job.
- `POST /projects/{project_id}/exports`: queue an export job.
- `GET /projects/{project_id}/exports/{job_id}`: inspect an export job.
- `POST /migrations/audiobook/preview`: preview legacy Audiobook import counts.
- `POST /migrations/audiobook/commit`: commit selected legacy Audiobook projects into Narration.

Mutating project, section, track, clip, generation, render, and export calls use optimistic concurrency through revision ids. For existing projects, send the latest `base_revision_id` or target revision id returned by the server. Stale revision ids are rejected instead of silently overwriting user work.

Generation, render, and export requests require a caller-provided `idempotency_key` between 16 and 200 characters. Reusing the same key for the same project, target resource, and target revision returns the existing job instead of enqueuing duplicate work.

## Section Editor Persistence

The section editor API uses `/projects/{project_id}/sections/{section_id}/editor` under the Audio Studio base path. It serves saved Narration, Podcast, and Briefing sections.

| Request | Result |
| --- | --- |
| `GET` | Read the current edit, version, retained source metadata, and optional original mutation receipt. |
| `POST /stages` | Reserve WAV bytes by request key, length, and SHA-256. |
| `PUT /stages/{stage_id}/content` | Stream the reserved WAV and recover the stage metadata. |
| `PUT /edit` | Save the arrangement under the expected section audio version and commit its source artifacts. |
| `POST /mixes` | Publish a stereo 48 kHz PCM16 mix for the current saved edit. |

Arrangement-only saves reuse artifact IDs and send no audio bytes. Use a new request key for a new mutation and repeat the original key and payload after a lost response. To recover a receipt and see the current edit together, pass `receipt_operation` and `request_key` on the editor GET. The section audio version advances independently of the project revision used by generation. Media downloads use the artifact endpoints.

Writes are gated by `TLDW_AUDIO_STUDIO_SECTION_EDITOR_ENABLED` and default off. The storage cleanup service expires unused stages after 24 hours when `STORAGE_CLEANUP_ENABLED` is true and `STORAGE_CLEANUP_INTERVAL_SEC` is positive. It releases quota after confirming file deletion. Published sources and mixes count toward quota after archive, and their owner can still list and download them. This includes generated takes referenced by a saved edit.

With the pilot enabled, **Edit audio** opens a saved Narration, Podcast, or Briefing section in the WebUI. On first open, Audio Studio starts with the current matching speech take when it fits the editor. You can add other takes, import a mono or stereo 16- or 24-bit PCM WAV up to 64 MiB, or record from the microphone. A section timeline holds up to five minutes. Capture is limited by the remaining space on the selected track, the editor's memory budget, and 16 MiB of recording data. The WebUI trims brief stop delays and codec padding to the reserved duration. When the recording codec decodes peaks above full scale, the WebUI lowers the take just enough to fit PCM16.

**Save edits** commits the arrangement and any new audio it uses. **Render mix** produces a downloadable stereo WAV from the saved edit. If another edit reaches the server, reload it or explicitly save your draft over the displayed version. Saved mixes stay available from the section list when the pilot is disabled. After archiving, open **Archived projects** to find the retained audio.

## Ready Audio and Project Export

Preview a generated speech WAV or saved mix, then choose it as the section's **Ready** audio. Saving a new arrangement, generating a take, or rendering a mix leaves the current Ready choice in place. You can switch choices or clear Ready from the section.

Open **Export Ready audio** to review the saved playback order. Omit an unfinished section for this export by clearing its checkbox. Every included section needs Ready audio, and at least one section must be included. The queued job uses the exact reviewed artifacts and order. If the review changed before admission, the WebUI asks you to review the current selections and confirm again.

Moving an omitted section leaves the review valid when the included sections keep their relative order and content. Changing an included section’s text, title, speaker, settings, saved edit, Ready selection or playback order requires a new review. For example, if you omit A from C → A → B, moving A to the end still exports C → B on the first confirmation. Moving B ahead of C requires another confirmation.

Follow the job in **Project jobs**. Its output is a 48 kHz stereo PCM16 WAV with the selected sections joined in order. The artifact records the reviewed choices, including their SHA-256 digests, source revisions, section audio versions, edit IDs, and provenance labels. Archived projects retain published Ready exports and the takes referenced by their section audio history.

The section editor pilot is off by default. The Ready controls are available in the Next.js WebUI. Spoken projects with existing section audio can continue to use Ready choices and export after the editor is disabled. Deploy the Ready worker on every consumer of the `audio_studio` domain before enabling the pilot. If Jobs uses a job type allowlist, add `audio_studio_ready_export` to the effective `JOBS_ALLOWED_JOB_TYPES` or `JOBS_ALLOWED_JOB_TYPES_AUDIO_STUDIO` configuration. The worker uses the `default` queue and needs FFmpeg for takes that require conversion.

During assembly, the worker reserves storage quota for verified source copies, any converted PCM, and the output. It releases the scratch reservations after removing those files. A retry first reconciles its earlier unpublished attempts. The storage cleanup service can reclaim abandoned attempts after 24 hours. The finished WAV remains charged to the owner. Ready export admission requires the complete reviewed payload to fit `JOBS_MAX_JSON_BYTES` and pass the configured Jobs secret policy without redaction.

API clients use `PUT /projects/{project_id}/sections/{section_id}/editor/ready` to change a selection and `POST /projects/{project_id}/ready-export/review` to review omissions. Submit the reviewed digest, omissions and an idempotency key to `POST /projects/{project_id}/ready-export`. `GET /projects/{project_id}/ready-export/jobs/{job_id}` resolves the owner's exact job, including jobs in the archive.

For PostgreSQL, run the Collections schema migration as the schema owner and provide the normal serving grants on `audio_studio_section_audio`, `audio_studio_section_audio_stages`, `audio_studio_section_source_pins`, and `audio_studio_ready_export_attempts` before starting the restricted serving role. The migration installs owner policies on these tables even when editor writes are disabled.

## Archived Audio Cleanup

Archiving a project keeps its section audio and Ready exports on disk and charged to the owner. Before cleanup, open **Archived projects** in Audio Studio, select the project, and download any audio you want to retain.

Run the operator command with the API server's configuration and artifact volume. Use the project ID from the Audio Studio URL and its owner's numeric user ID. The first command reports how many pilot artifacts and allocations are eligible and how many bytes are still reserved. Add `--apply` after reviewing that report.

```bash
python -m Helper_Scripts.purge_audio_studio_section_audio --user-id 1 --project-id example-archived-project
python -m Helper_Scripts.purge_audio_studio_section_audio --user-id 1 --project-id example-archived-project --apply
```

Applying cleanup permanently retires this archived project's saved section edits, imported or recorded sources, rendered mixes, and Ready export WAVs. Generated takes and legacy exports keep their files and return to their ordinary archive access rules. New downloads of purged audio stop immediately, including through previously issued media tickets. Downloads already streaming can finish.

The command returns JSON with the artifact count, pending allocations and remaining reserved bytes. An apply exits with status 0 when cleanup is complete, 2 when files or quota reconciliation remain pending, and 1 on an error or ineligible project. Run the same command again to continue a partial cleanup. With the storage cleanup service enabled, its normal sweep also retries retired allocations. Quota remains charged until the files have been removed.

## Enable the Section Editor Pilot

Set `TLDW_AUDIO_STUDIO_SECTION_EDITOR_ENABLED=1` on the API server after applying the Collections migration and deploying the Ready export handler to every Audio Studio worker. The API, workers and cleanup command need the same artifact volume and the volume must support cross-process file locks. Configure a per-user retained-byte quota through the existing usage quota settings, or use a bounded pilot volume. The 256 MiB staging budget covers uncommitted uploads. Retained sources, mixes and exports use the installation's storage quota.

The pilot edits one section of up to five minutes at a time. Set the flag back to `0` to close the editor to new writes while keeping access to saved and Ready audio.

## Roadmap Alignment

The accepted remaining-work roadmap is `Docs/superpowers/specs/2026-06-24-audio-studio-remaining-roadmap-design.md`. It supersedes the earlier MVP timing for first-class music generation and ACE-Step while preserving the adapter-pattern, external HTTP provider, allowlisting, and secret-handling requirements.

## Artifact Media Access

Artifact metadata is listed through `GET /projects/{project_id}/artifacts`. Artifact bytes are served separately through `GET /projects/{project_id}/artifacts/{artifact_id}/media` so clients never receive filesystem paths.

The media endpoint uses the normal Audio Studio auth path, including single-user API key mode and multi-user request scoping. It verifies the artifact belongs to the authenticated user's project before reading bytes. Storage paths must resolve under the user's configured Audio Studio output roots, URL-like paths are rejected, symlink escapes are rejected, and only allowlisted audio MIME/extension pairs are served.

The endpoint supports authenticated streaming responses, `Range` requests, `Accept-Ranges: bytes`, safe `Content-Disposition`, and `X-Content-Type-Options: nosniff`. The WebUI fetches small selected-clip artifacts as authenticated Blobs through the background proxy and renders only Blob URLs in `<audio>` and download links. It does not put raw `/api/v1/audio-studio/.../media` URLs into DOM attributes.

## Large Artifact Media Tickets

Audio Studio supports short-lived media tickets for native browser playback and downloads when a Blob fetch would be too large or when the artifact is not audio-previewable.

- Mint endpoint: `POST /api/v1/audio-studio/projects/{project_id}/artifacts/{artifact_id}/tickets`
- Redeem endpoint: `GET /api/v1/audio-studio/media-tickets/{token}`
- Playback tickets are audio-only, reusable for 30 minutes, support `Range`, and use `Content-Disposition: inline`.
- Download tickets are single-use, expire after 10 minutes, ignore browser `Range` headers, and force `Content-Disposition: attachment`.
- Download ticket filenames preserve the artifact id plus a safe, non-dangerous file suffix such as `.json` or `.zip`.
- The server stores only the SHA-256 hash of the ticket token.
- Redemption repeats ownership, artifact existence, safe-root containment, symlink, file size, content hash, MIME, and extension checks.
- Playback ticket content-hash verification is reused only while the resolved file path and stat identity remain unchanged, avoiding repeated full-file hashes for browser range requests.
- Responses use `Cache-Control: private, no-store`, `Referrer-Policy: no-referrer`, and `X-Content-Type-Options: nosniff`.
- `Cross-Origin-Resource-Policy: same-origin` is intentionally not set for ticket media responses until WebUI and extension/shared UI playback compatibility is verified.

Application access logs and intercepted stdlib/uvicorn access log messages redact media ticket tokens. Operators running a reverse proxy should also redact or suppress `/api/v1/audio-studio/media-tickets/{token}` in proxy access logs because the token is a short-lived bearer credential.

The WebUI uses Blob transport for small known-size audio artifacts, playback tickets for oversized or unknown-size audio artifacts, and click-only download tickets for ticket-backed audio and non-audio artifacts. Download ticket URLs are held only long enough to click a temporary hidden anchor.

The current regression coverage includes single-user API key access, per-user isolation, traversal and symlink rejection, duplicate relative-path disambiguation, range handling, download headers, WebUI Blob URL download/preview, media-ticket playback and download flows, hash-verification reuse for repeated range playback, no-artifact and missing-metadata states, fetch failures, stale async UI guards, and oversized or unknown-size ticket playback.

## Provider Adapters

Audio Studio providers use an adapter registry. External HTTP services remain the preferred shape for generation work, and Audio Studio should not execute ACE-Step locally inside the WebUI. Full ACE-Step/music workflow integration is deferred behind artifact playback, minimum provider capabilities, migration compatibility, render/export UI, spoken-workflow stabilization, and platform hardening.

Provider requests are normalized before they are persisted in Jobs:

- Client payloads must not include API keys, bearer tokens, passwords, callback URLs, provider base URLs, or other external URL-bearing fields.
- Provider secrets are read from environment variables or secret config only.
- External provider base URLs must pass `AUDIO_STUDIO_EXTERNAL_ENDPOINT_ALLOWLIST`.
- HTTP endpoints are rejected unless explicitly allowed for local development.
- Provider errors are redacted before they are stored or returned.

### ACE-Step

ACE-Step is the `ace_step` music provider. Set `AUDIO_STUDIO_ACE_STEP_API_VERSION=1.5` for the official ACE-Step 1.5 asynchronous API. The default `legacy` preserves existing `/generate` services. Version 1.5 submits once to `/release_task`, polls that task through `/query_result`, and downloads its same-origin `/v1/audio` result within the configured overall timeout. Handled adapter protocol, HTTP and timeout failures are not automatically resubmitted; inspect the service before using an explicit user Retry. The upstream task ID is not durably reconciled after worker process loss or lease recovery, so duplicate prevention across those failures is not qualified.

```bash
AUDIO_STUDIO_EXTERNAL_ENDPOINT_ALLOWLIST=
AUDIO_STUDIO_ALLOW_HTTP_ENDPOINTS=false
AUDIO_STUDIO_ACE_STEP_BASE_URL=
AUDIO_STUDIO_ACE_STEP_API_VERSION=legacy
AUDIO_STUDIO_ACE_STEP_TIMEOUT_SECONDS=60
AUDIO_STUDIO_ACE_STEP_API_KEY=
```

For local development with an HTTP ACE-Step sidecar, set an allowlist entry for that exact loopback origin and set `AUDIO_STUDIO_ALLOW_HTTP_ENDPOINTS=true`. Do not allow broad internal networks or wildcard hosts. The adapter should read these environment variables server-side; `config.txt` keys are not active for Audio Studio providers yet.

## Render And Export Separation

Generation jobs produce source artifacts such as speech clips or music beds. Render jobs compose approved project artifacts into a mixed output. Export jobs package a render or project artifact into a user-facing format.

This separation matters because each step has different provenance:

- Generation artifact: provider, source resource kind/id, source revision id, content hash.
- Render artifact: render id, source artifact ids, target revision id, mix settings, content hash.
- Export artifact: export id, source render/artifact id, manifest, package format, content hash.

Render services validate that source artifacts belong to the current user, project, and expected revision before reading storage paths. Export manifests include source artifact hashes so packages can be audited later.

## Legacy Audiobook Migration

The compatibility route exports local Dexie Audiobook projects as sanitized payloads and sends them to the server in two steps:

1. Preview reports how many projects, chapters, and audio assets would be imported. Preview does not create server projects and does not mutate local Dexie rows.
2. Commit creates Narration projects and sections. The MVP imports legacy audio asset metadata for preview counts but does not copy local Dexie blobs or create renderable clip artifacts from metadata-only references; blob upload/import is a later migration slice. Local Dexie rows are marked migrated only after commit succeeds.

The server never deletes local Dexie data. Cleanup remains a client-side decision after a successful migration.

## Security Notes

- Never send provider secrets in Audio Studio request bodies.
- Never store external provider URLs in project, section, track, clip, job, or migration payloads.
- Use exact allowlist entries for provider origins.
- Prefer HTTPS provider endpoints. Only enable HTTP for local loopback development.
- Treat migration payloads as untrusted user input and keep them under API size limits.
- Use `base_revision_id`, target revision ids, and idempotency keys on every mutating workflow.
