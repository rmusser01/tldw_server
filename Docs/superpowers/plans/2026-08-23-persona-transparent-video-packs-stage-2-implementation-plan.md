# Persona Transparent-Video Packs Stage 2 Implementation Plan

TASK-15058.1 tracks this work. Stage 1 landed in PR #2817. The December 4,
2026 Stage 2 branch was rebased onto `dev`
`07d5b7083f9cc343cb759d9f575bdcee6dec3b9a` for PR publication. All three
Stage 2 patches replayed unchanged from the previously tested
`6115697339fcb01b6fc70faf492661295d0116b1` base. The upstream changes touched
other paths, and the Persona migration slots remain available.

The [approved design](../specs/2026-08-23-persona-ambient-companion-transparent-video-design.md)
governs the feature. [ADR-121](../../ADR/121-persona-video-packs-require-reviewed-raster-fallback.md)
records the new renderer and fallback boundary. ADR-003, ADR-018, ADR-020,
ADR-080, and ADR-094 govern Jobs, scoped requests, storage, owner checkouts,
and publication fencing.

## Stage 1 — Native pack contract and migration

**Goal** Add reviewed silent VP9-alpha WebM packs while preserving existing
sprite packs and their reviews.

- [x] Register `video_clips` v1 and the `video_clip` asset role. Keep the
  existing portable archive envelope and dispatch the renderer/version pair.
- [x] Validate clip, poster, and raster references, mirror flags, alignment,
  and the embedded strict `sprite_frames` v1 fallback. Require one native
  idle clip, all nine fallback states, and an actual single-frame PNG for
  each state's reduced-motion selection.
- [x] Preserve existing rows, foreign keys, active-pack uniqueness, and
  review lineage through SQLite 87–88 and PostgreSQL 93–94. Apply forced
  owner policies to the new source and receipt tables.
- [x] Bind the exact manifest, behavior, and verified asset checksums to
  a review. Publish an immutable inactive revision and use the existing
  versioned activation control.

Run the video manifest and existing visual core suites, the SQLite migration
and structure pins, and the PostgreSQL upgrade and restricted-role tests.
Use Python 3.12 for structural checks and the official PostgreSQL fixture.

## Stage 2 — Fallback-first playback

**Goal** Keep the Buddy visible and interactive through loading, reduced
motion, and media failures.

- [x] Reuse the authenticated Blob loader for both WebUI and extension. Cap
  video at 64 MiB and verify content length, MIME, and checksum.
- [x] Present the nested sprite fallback first. Upgrade after a real
  browser alpha probe and first presented video frame. Reduced motion
  selects the declared PNG and skips the probe and fetch.
- [x] Keep semantic priority, viewport bounds, and position ownership in
  the Buddy engine. Start video action timing on the first presented frame,
  fence completion by action and generation, and keep the offset monotonic
  through one bounded retry. Respect authored mirroring permissions.
- [x] Resolve recursive raster fallbacks consistently in rendering and
  diagnostics. Exercise transition, stale callback, retry, and failure
  behavior in the existing Buddy suites and practical Chromium checks.

## Stage 3 — Local creation and Jobs

**Goal** Guide the owner from a staged clip to a reviewed pack with
recoverable publication and cleanup.

- [x] Expose creator capability for Linux/macOS with the portability worker,
  FFmpeg, ffprobe, and libvpx alpha support. Gate new staging and Jobs by
  capability while keeping existing Job status and recovery available.
- [x] Sample the source and propose the key, crop, scale, and baseline.
  Show protected before/after previews and the nine-state fallback.
  Require low-confidence adjustments and explicit confirmation of the
  matching preview and controls.
- [x] Run local media subprocesses in private process groups with fixed
  arguments, local protocols, bounded allocation, CPU, file and wall-clock
  limits, and complete process reaping. Linux enforces address-space
  limits. macOS checks resident memory.
- [x] Use owner-scoped Jobs admission, exact live attempt checks, and a
  filesystem lock shared by conversion and cleanup. Use the owner as
  the PostgreSQL checkout identity. Verify output before the ChaCha
  write transaction and bind the exact bytes to the publication receipt.
- [x] Replay exact publish submissions after source cleanup or preview
  archival. Remove staging after durable completion by default. Retain
  the original source on request and expire each preview independently.

## Stage 4 — Archive compatibility and release verification

**Goal** Import supported dsh-pet assets as reviewed native packs and supply a
raster edition to the current Chatbook importer.

- [x] Stream eligible local ZIP and gzip-compressed TAR uploads within archive,
  member, and expanded-size limits. Parse declarative JSONC data and map
  idle, turn, move, click, drag, and category pools. Preserve labels and
  relative weights and disclose motion clamps, size hints, and ignored
  layout and event fields.
- [x] Verify every distinct clip using the same effective controls for
  preview and publication. Preserve existing alpha and propose opaque
  backgrounds when needed. Show the idle before/after together with
  output dimensions, duration, and key treatment for each mapped clip.
- [x] Support native `.tldw-persona-vpack` round trips with all referenced
  video and raster bytes. Reuse SQLite-backed portability Jobs and a
  separate `chatbook_fallback` export option.
- [x] Project only the reachable strict sprite v1 assets into a standalone
  fallback edition. Report omitted states and actions and keep the
  originating pack fingerprint in the server export record.
- [x] Refresh operator guides, their published copies, and the canonical
  OpenAPI path union and fingerprint.

## Verification record

The local media integration tests exercise upload, leased analyze and preview,
reviewed publication, cleanup, and native archive re-import. Cases cover a
single clip, clips referenced by several dsh actions, and mixed native-alpha
and chroma-key sources. The golden raster archive was accepted by the released
Chatbook v0.2.3 importer at `f3aeb32fb3d230c0774c7fc349729d9f75c96366` as an
activatable inactive pack with nine state mappings and one asset.

- The focused backend matrix passed 272 tests, including the SQLite upgrade,
  live PostgreSQL upgrade, and restricted-owner security tests. Both targeted
  HTTP tests passed for staging capability, owner scoping, safe failure
  reporting, and durable publication replay.
- Node 20 passed 396 tests across 24 Buddy, Creator, and asset suites. The
  final retry and editor rerun passed another 167 test executions. Real
  Chromium decoded and released the alpha probe. The Creator review worked
  at 1440px and 375px in Chromium with mocked conversion responses.
- The Buddy interaction suite passed ten scenarios in the first run, and
  controls-close passed on a focused rerun. Persona-switch timing and drag
  persistence failures reproduced on an untouched snapshot of `dev`.
  Full UI typecheck reports 12 diagnostics in existing non-Persona tests.
- Published documentation parity, strict MkDocs, backend compilation,
  changed-path ESLint, and Git diff checks passed. Bandit reported zero
  findings across 27 production files. The OpenAPI export matches the
  committed fingerprint and all 2174 client paths.

## PR #4392 review follow-up

Qodo reported that the workspace ran out of credits. The Superpowers
independent review found gaps in publish retry replay, native import review,
activation latency, raster action completion, clip alignment, and conversion
failure messages. The requester waived the human-written Change summary for
this PR.

An explicit retry now has a stable identity linked to the unsuccessful Job.
An exact publish replay finds the current attempt even after staging cleanup.
A failed clip can complete through an authored raster action, while an action
with only an implicit idle raster reports failure. Video and raster use the
same centered dock bounds.

Imported revisions show the fallback for each state and preview selected
clips on demand. The manual review runs in the existing owner-scoped Jobs
worker. Activation rechecks stored bytes against the exact durable review
fingerprint and uses the existing versioned write. ADR-003 governs the Job
integration and proposed ADR-121 governs the media and activation boundary.

The focused backend review and conversion run passed 49 tests, including
ownership, retry lineage, replay, revision conflicts, and cancellation
rollback. A 32-clip in-process HTTP smoke test returned 202 in 0.35 seconds.
The leased worker took 11.7 seconds to validate the media and the status
endpoint returned the exact revision receipt. The activation verification
also rejected changed clip bytes and kept the previous pack active. Chromium
measured equal raster and video bounds before and after playback. The
OpenAPI export now matches 2175 paths and 3367 schemas.

All 217 focused Buddy, Persona Garden, and client tests passed with the
existing timeout after the concurrent typecheck finished. Both WebUI
typechecks, the published guide byte comparison, strict MkDocs, and the
scoped Bandit scan passed.

The re-review reproduced a video startup deadline that could preempt the
renderer before it reported its fallback. The engine now hands that action
to the authored raster on timeout with a fresh token. The editor also reloads
archived video revisions to reuse the server's durable review and current
activation version. The five focused Buddy suites passed 118 tests, and six
targeted editor cases covered new, imported, archived, and sprite revisions.
