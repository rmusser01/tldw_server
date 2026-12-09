# Release Notes

This page is the release notes index placeholder for published versions.

## Unreleased

### Canonical admin webhooks

- Added the default-off canonical admin webhook control and delivery runtime,
  six privacy-bounded durable user/incident event producers, encrypted incident
  recovery markers, SQLite/PostgreSQL recovery parity, and the operational
  admin Webhooks and incident-notification workflows.
- Added canonical migration, key rotation, activation, delivery, retention,
  controlled-receiver, and safe-disable procedures. Operators must complete the
  documented `migrate` preflight and one no-traffic `on` canary before private-
  beta activation; deployment does not enable the feature automatically.
- Receiver delivery is explicitly at-least-once and unordered. Automatic
  retries can repeat an event/delivery identity, and manual redelivery retains
  the historical event ID with a new delivery ID. Receivers must verify the
  exact-body HMAC and deduplicate business effects by event ID.

## 0.1.43 - 2026-09-20

This release includes all 616 commits merged into the frozen development
snapshot through PR #2970 after `v0.1.42`, preserving the release-only repairs.

- OSCE scenario practice, advanced quiz fixtures/metrics, structured prompt
  recipes and Writing Predict/Fill service prompts.
- Provider-aware scheduled-task authoring, Explainer navigation and visual-novel
  asset generation preflight/recovery.
- Chat drafts, tab restoration, regeneration, provider/model selection, source
  evidence and account-isolation repairs.
- PostgreSQL ownership, queries, migrations, timestamps and transaction/shutdown
  repairs across Notes, Study, Characters, World Books, media, prompts and auth.
- Fresh-install usability/recovery fixes and real macOS guest recovery drills.
- Prompt Studio optimization events recover correctly when optional WebSocket
  transport finishes loading after a startup import cycle.
- Release review fixes preserve image quality options during chat retry and
  regeneration, retire media requests/actions on account changes, isolate saved
  media collections/favorites, limit OSCE traffic, and keep local model paths out
  of anonymous setup progress while preserving administrator resume.

Media collections and favorites now belong to an account on a server. Existing
unscoped local entries are retained in browser storage but are not automatically
assigned to a signed-in account, because their original owner cannot be verified.

Back up persistent data before upgrading. UAT261 remains open by requester
direction; the previous full four-configuration UAT matrix failed and subsequent
targeted repairs do not establish a new full-matrix pass. Wider certification
remains separately tracked. The release passed all 73 reported CI checks and final protected-source verification;
the requester approved the release and its PR-specific human-summary waiver.

The approved protected source record uses a September 20, 2026 release date and
September 20, 2028 at 12:00 UTC Countdown start.
The prior 0.1.42 grant is unchanged. Server packages/images exclude protected
frontend material; no protected frontend binary is published.

See the repository [complete change inventory](https://github.com/rmusser01/tldw_server/blob/main/Docs/Development/releases/0.1.43-change-inventory.md)
and [execution plan](https://github.com/rmusser01/tldw_server/blob/main/Docs/superpowers/plans/2026-09-20-release-0.1.43-plan.md)
for the full change inventory, verification, and separately tracked readiness work.

## 0.1.42 - 2026-09-10

This candidate refreshes the frozen development train through PR #2941
(`6c4bdcbc48f4fe4bab7019d59ad8cf962ab240da`). See `CHANGELOG.md` for the
complete grouped rollup and the release-refresh plan for outstanding gates.

### Chat, notes, research, and personal context

- Added chat macros, prompt improvement workflows, scoped history, resumable
  character chat, and customizable service prompts across ingestion, titles,
  summaries, study assistance, and writing.
- Expanded notes and task-activity synchronization, attachment/link/organization
  contracts, shared-workspace cloning, personal-context profiles and ongoing
  sync, article extraction, ClinicalTrials/PMC discovery, and Research Workspace
  usability.
- Added Migu/persona voice and buddy workflows, OpenRouter/generic and audio.cpp
  TTS support, realtime speech, and MCP Unified HTTP/SSE transports.

- Preserve artwork credits across Buddy copies and native visual-pack
  export/import, with lifecycle regression coverage for bounded pack loads
  during route updates (#2940, #2941).

### Administration and upgrade preparation

- Added durable webhook delivery and producer activation, admin improvements,
  automation-definition/agent-task execution, and a production reference
  deployment with health, backup, and rollback checks.
- Hardened trusted-proxy login isolation, embeddings authentication, migration
  durability, media cleanup, schema compatibility, and required CI enforcement.
- Repaired full-account export of registered media artifacts and excluded
  unexpected credential fields from saved speech preferences. Slash-command
  parsing also avoids quadratic backtracking on malformed multiline input.
- Fixed worker package/configuration inputs and added backend image import checks.
  Erasure now honors SQLite foreign keys and keeps private exception details out
  of logs; ACP health and embedding requeue warnings also redact raw errors.
- Aligned shared frontend dependency majors and added an incremental strict
  TypeScript check for URL/API-key guards and request timeout selection. Restored
  shared UI hook enforcement and corrected moderation expiry/workflow clocks.
- Validate local model directories before loading and reject audio input
  symlinks before path resolution. Manual CI comparisons honor the selected base.
- Prevent delayed voice-message saves from discarding newer turns, retain zero
  tokens after clearing a conversation, and redact additional DSR diagnostics.
- Repository rollups 0.1.39–0.1.41 are not published-artifact evidence. At
  candidate preparation, GitHub and GHCR app `latest` were 0.1.38; public PyPI
  listed 0.1.32. Identify the installed digest before choosing a rollback baseline.
- Back up persistent databases, content, and configuration before upgrading.
  Conversation, authentication, notes sync, personal-context, presentations, and
  webhook schemas have changed. Use a compatible backup for rollback; see
  `Docs/Deployment/Production_Reference_Deployment.md` and
  `Docs/Admin_Webhooks_Migration_Runbook.md`.

### Presentation Studio

- Added standalone HTML + JavaScript presentations as a separately gated,
  default-off project kind. Generation runs asynchronously through Jobs and an
  administrator-selected built-in provider adapter. Saved projects remain
  readable when generation or provider egress is disabled.
- The WebUI edits the complete document as inert text, offers a bounded
  text-only Safe outline, uses explicit strong-ETag saves, and downloads exact
  bytes as an attachment. It never previews or executes the document. Opening
  a downloaded HTML file outside tldw can execute its JavaScript and should be
  treated accordingly.
- The browser extension remains source-free for standalone projects and offers
  a metadata-only handoff to the canonical WebUI. Operators should complete the
  schema-v2 backup and default-off rollout steps in
  `Docs/Deployment/Standalone_HTML_Presentations.md` before enabling
  generation.

### Provider credentials and embeddings

- Consolidated server-side provider credential resolution across Chat, RAG,
  embeddings, and audio, with fail-closed BYOK handling and safer streaming.
- Added the inline embeddings workflow facade and hardened its runtime and CI
  contracts.

### Operations and CI

- DSR previews query only requested categories and explicitly fail when embedding
  coverage cannot be counted, preventing misleading zero/partial intake summaries.
- RAG search input ownership now passes compiler ref validation without changing
  query, filter or focus behavior.
- Notification counts recover after account changes while keeping previous
  account data hidden. Notification adapters support immutable shared APIs;
  web-clipper extension storage now has required strict TypeScript coverage.
- The API image includes the local Personal Context core package needed at
  startup. Its build now checks imports of both local Python packages.
- Hardened Jobs admission transactions, quotas, idempotency, and concurrent
  capacity enforcement.
- Added strict live-integration certification for Skills.
- Added a required WebUI TypeScript check and a reusable capacity runner with
  explicit overload/recovery and resource-measurement thresholds. See
  `Docs/Development/Release_Capacity_Soak.md`; a real artifact run is still
  required to establish a supported operating envelope.
- Established the protected frontend source-available boundary, trusted license
  gate, protected-branch prerequisites, and license-first PR sequencing.

### Licensing

- The tagged source release includes protected frontend source under PolyForm
  Perimeter 1.0.1. The release-specific Countdown grant adds
  `AGPL-3.0-only` as an additional option on September 10, 2028 at 12:00 UTC.
- The immutable record, completed grant, exact source revision, and file
  manifest are in `LICENSES/releases/0.1.42/`.
- This release publishes no protected frontend binaries. The Python package and
  `app`, `worker`, and `audio-worker` images remain server-only under
  GPL-3.0-only.

## 0.1.41 - 2026-07-16

### Research and source-grounded learning

- Added source-grounded spaced repetition and advanced quiz controls, plus
  Paperless source review and saved-view workflows.
- Expanded the Research Workspace foundations for source discovery and PDF
  handoff, with beginner UAT coverage, workspace status rails, and current
  decision and reconciliation records.

### Skills and service prompt groundwork

- Added Skills MCP catalog rendering, render-tool binding, WebUI and extension
  parity, and focused Skills UAT quality gates.
- Documented the reviewed groundwork for user-customizable service prompts as
  follow-on work rather than presenting it as a completed user feature.

### Operations and reliability

- Hardened Quick Ingest advanced transport when no server URL is persisted,
  default and render-loop behavior, preset provider selection, and E2E
  analysis-provider guards.
- Closed Chatbooks post-merge UAT issues, strengthened Watchlists briefing
  contracts across backend and shared product surfaces, and added Jobs
  admission and operations extraction.
- Fixed Parakeet ONNX feature configuration, extension launch and cancellation
  races, frontend CodeQL paths, and related release-review regressions.

### Security, authentication, and provider egress

- Improved single-user API-key device persistence, media authentication refresh
  behavior, metadata-only ingestion guards, and stale-session recovery after a
  WebUI relaunch.
- Centralized checked outbound access for configured local providers and public
  custom OpenAI-compatible adapters.

## 0.1.40 - 2026-07-10

### Chatbooks

- Chatbooks Backup & Import now treats omitted `content_selections` or `content_selections: {}` as a full user-account export. Non-empty selections are explicit allowlists, and zero-item allowlists are rejected.
- Full-account exports are driven by the account-data inventory and include media records, derived media data, bundled tldw-stored account file artifacts, embeddings, settings, prompts, evaluations, generated documents, and sensitive values required for restore. External source URLs/paths remain pointer metadata unless tldw stored the bytes.
- Chatbook archive imports now restore all restorable archive data present by default. OpenWebUI imports remain reference-first and use the OpenWebUI attachment hydration workflow for copied images/files.
- The WebUI and browser extension now use the primary Backup all flow with a redacted scope summary, while Settings links to Chatbooks Backup & Import instead of acting as the full backup/restore workflow.

### Character Chat

- Resolved the Character Chat GA database-health release dependency tracked by
  `TASK-429` and PR #1862: corrupt per-user `ChaChaNotes` databases are reported
  through sanitized health metadata, startup warm-up fails open, and operators
  are directed to `Docs/Operations/ChaChaNotes_DB_Recovery.md` for recovery
  steps. This removes the release-blocking R11 backend recovery gap for
  first-class character chat.

### Release hardening

- Fixed Guardian notification timestamp handling, visual identity ZIP unsafe-path
  detection on Windows, legacy audio WebSocket config handling, macOS PyAudio CI
  setup, sandbox concurrency test stability, CodeQL alert paths, and media
  ingest worker startup defaults.

For release process details, see `Docs/Release_Checklist.md`.
