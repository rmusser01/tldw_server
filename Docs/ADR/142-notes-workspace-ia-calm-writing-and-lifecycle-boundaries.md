# ADR-142: Notes Workspace IA, Calm Writing Canvas, Dark-Paper Studio, Tasks Scope, and Sync-Aware Purge Policy

**Status:** Accepted
**Date:** 2026-12-05
**Backfilled from:** not backfilled
**Decision owner:** Repository owner (product decisions 1–6)
**Related task:** TASK-16052
**Related spec/plan:** `IMPLEMENTATION_PLAN_notes_ux_remediation.md`

## Decision

Establish `/notes` around a unified 4-concept organization model (Scopes/Views, Collections with Manual + Smart Rules, Tags, and lightweight Saved Filters), a calm full-height writing surface with zero-click draft capture and a collapsible Right Inspector rail, a theme-aware Dark-Paper Notes Studio with an explicit Light-Paper Print Preview toggle, a first-class `/notes?view=tasks` scope inside `/notes`, retention of the uncontrolled `contentEditable` Rich bridge for Horizons 0–1 (deferring any `@tiptap/react` migration to ADR-031-gated Horizon 2 evaluation), and explicit Sync-aware Permanent Delete / Empty Trash operations behind `confirmDanger`.

## Context

An independent HCI/UX and backend-to-UI audit of `/notes` (`TASK-16052`) identified systemic usability friction across writing, organization, connected knowledge, tasks, Notes Studio, and cross-surface handoffs:

- **Taxonomy sprawl:** Nine overlapping primitives competed inside a `50%`-height sidebar control stack, with inverted API naming (`/notes/collections` exposed as `"Saved filter"` while `/notes/moodboards` was exposed as `"Collection"`), no UI to remove a note from a Collection, and `Inbox` conflated as a mutually exclusive view mode.
- **Chrome suffocation:** Duplicate titles, top-level `Create study pack`/`Save & new` buttons, Connections and Table of Contents stacked above text, wrapping 2-to-4-row Formatting+Assist toolbars, and restrictive `notesEditorMaxHeight` caps (`0.42×` viewport in Split) squeezed the writing canvas to ~200px on `1024×768` and ~131px on `390×844`.
- **Dark-Mode & Token defects:** `NotesStudioView` hardcoded `#fffdf8` white paper under `text-text` (`#e7e9ee` in Dark Mode, ~1.19:1 contrast); Cytoscape ignored runtime theme changes; `text-error`/`border-error`/`bg-surface3` were absent from `tailwind.config.js`; `TaskChecklistPreview` had zero CSS rules and received wikilink-transformed preview content.
- **Unexposed backend depth & missing Trash lifecycle:** 10 of 14 `notes_tasks.py` endpoints (global tasks, metadata, reconcile, drift resolution), 9 of 11 attachment management endpoints, Studio diagram generation, Graph orphans, and Moodboard unpin/smart rules had no UI, while Trash lacked Permanent Delete / Empty Trash.

## Alternatives considered

| Option | Why rejected |
| --- | --- |
| Keep `"Saved filters"` (`/notes/collections`) and `"Collections"` (`/notes/moodboards`) as co-equal competing sidebars indefinitely | Sustains permanent user confusion and naming inversion; consolidating into Collections (Manual + Smart Rules) while preserving `/notes/collections` for Chat folders and an interim lightweight preset menu avoids breaking existing users or Chat. |
| Replace blank new-note surface with a modal/placeholder empty state | Adds an extra click for quick capture; zero-click instant draft capture with progressive hiding of disabled secondary chrome keeps friction minimal while eliminating visual noise. |
| Always render Notes Studio on light `#fffdf8` paper in Dark Mode | Blinding in dark workspaces; defaulting to a `DESIGN.md` Dark-Paper palette with an explicit `"Print preview (Light paper)"` toggle serves both dark-room study and print inspection. |
| Immediately replace the uncontrolled `contentEditable` bridge with `@tiptap/react` | High regression risk against `ADR-031` lossless Markdown byte preservation and `NE03`/`NE06` contracts; hardening the existing bridge first (placeholder + wikilink combobox) delivers immediate UX parity safely. |
| Create a new top-level `/tasks` route | Adds global navigation clutter before non-note tasks exist; `/notes?view=tasks` surfaces canonical `note_tasks` cleanly inside `/notes` first. |
| Hard-delete SQLite/Postgres rows unconditionally regardless of Sync v2 retention fences | Violates `ADR-031`/`037`/`038`/`040`/`065` retention and tombstone safety contracts; Sync-aware purge must enforce explicit confirmation, honor Sync retention windows when Sync v2 is active, and communicate clearly when cloud/sync history is retained per policy. |

## Consequences

1. **Organization & Collections (`ADR-040`):** Collections (`moodboards`) become the primary curated + smart-rule grouping surface with explicit Add/Remove (`DELETE .../moodboards/{id}/notes/{note_id}`) and Smart Rule editing. Saved keyword filters (`/notes/collections`) remain as a lightweight filter preset menu in the interim (and remain untouched for Chat folders), with one-click migration into Smart Collections. `Inbox` (`captured` tag) becomes a scope filter orthogonal to `List` / `Timeline` / `Graph`.
2. **Calm Writing & Progressive Disclosure (`ADR-031`):** Blank drafts open ready to type while hiding disabled secondary actions (`Save & new`, `Create study pack`, `AI Assist`, `Generate title`, `Connections`, `Export`) until title or content is entered. `Outline`, `Connections`, `Tasks`, `Sources/Provenance`, and `Attachments` consolidate into a collapsible Right Inspector rail while keeping existing test IDs and accessibility contracts intact.
3. **Notes Studio Theming (`ADR-040`):** `NotesStudioView` defaults to a `DESIGN.md` Dark-Paper surface in Dark Mode (`#171a1f`, `#2b313b` rules, `#e7e9ee` ink) with an explicit `"Print preview (Light paper)"` toggle using isolated `#1f2328` ink on `#fffdf8`. Print CSS emits literal `@page { size: ... }` rules.
4. **Rich Editor Bridge (`ADR-031`):** Horizons 0–1 retain the uncontrolled `contentEditable` Rich bridge with CSS placeholder and `[[wikilink]]` autocomplete parity; any Horizon 2 `@tiptap/react` adoption remains gated on lossless Markdown roundtrip proofs.
5. **Sync-Aware Permanent Delete & Empty Trash (`ADR-031`, `ADR-037`, `ADR-038`, `ADR-040`, `ADR-065`):** Trash adds single-note `"Delete permanently"` and `"Empty Trash"` behind `confirmDanger`. When Sync v2 is inactive (local-only), trashed notes are permanently purged from the local DB; when Sync v2 retention is active, purge removes the trashed note from local Trash/UI (or records Sync-safe purge semantics) and explicitly informs the user when cloud/sync history is retained per sync policy.
6. **Tasks Scope (`ADR-039`):** `/notes?view=tasks` exposes `GET /api/v1/notes/tasks`, task metadata (`due_date`, `priority`, `estimate`), manual reconciliation, and projection drift review/resolution inside `/notes`.

## Follow-up

- `TASK-16052` tracks Horizons 0–2 implementation, backend purge endpoint, frontend/backend tests, typecheck, and Bandit verification.
- Governing ADRs preserved: [ADR-031](031-notes-capability-sync-domains.md), [ADR-037](037-canonical-notes-link-sync-and-derived-graph-projections.md), [ADR-038](038-canonical-notes-attachment-registry-and-blob-lifecycle.md), [ADR-039](039-canonical-notes-task-sync-and-derived-checklist-projections.md), [ADR-040](040-synchronized-moodboards-and-studio-authority.md), [ADR-065](065-independent-notes-knowledge-provenance.md).

## Amendment: permanent delete under Sync v2, and Trash retention (2026-12-10)

Owner decision 28 (Wave 10 of #3101, NL-06) replaces the Sync v2 half of consequence 5. Every permanent delete goes through one shared purge (`tldw_Server_API/app/core/Notes/trash_purge.py`): the single-note `"Delete permanently"`, `"Empty Trash"`, MCP `notes.delete` with `permanent=true`, and the Trash retention job. A permanent delete needs the note in Trash at the expected version; a live note is still refused with 409. It removes the note row and the rows that hang off it. When Sync v2 is active for the owner, it tells synced devices under the #3198 rule (D7 §5.4 with Q8):

- A note the Sync log already shows as deleted, because it went to Trash through the log, is purged and nothing more is published.
- A note Sync never saw is purged and published as an id-only tombstone. The payload holds only `deleted_at` and `reason` (`user_purged` or `retention_purged`), never the title or content. A device that kept a copy deletes it. A device that later pushes the id gets a conflict that blocks nothing.
- A note the log still holds live gets its tombstone recorded first, as the soft-delete route records one, and is then purged. The tombstone must build on the Sync state read after the Trash version was checked; if a device edited the note meanwhile, or another purge got there first, nothing is appended and the purge answers 409. A log head that was accepted but never applied is not a concurrent change: a tombstone an earlier purge appended, whose projection failed, is applied and the note purged at its revision; any other unapplied head makes the purge one Sync cannot publish (next point).
- When the dataset is blocked, or another dataset holds the note (Q9), the note is purged locally and nothing is published. A purge a user asks for never fails because of Sync. The retention job, which runs again later, instead leaves a note that needs a tombstone Sync cannot take yet (a blocked dataset, a Sync failure) in Trash for its next pass.

A purge does not rewrite Sync history: the log keeps the note's earlier revisions. Purge responses gain `sync_tombstone_published`, and Empty Trash reports `skipped_count` and `failed_count` for the notes it left in Trash (changed meanwhile, or whose delete failed) while it deletes the rest. `sync_retention_active` stays, marked deprecated, and clients no longer need to warn that cloud history is "retained per sync policy".

Notes stay in Trash for 30 days. The `notes_trash_purge_task` worker purges, owner by owner, every note in Trash whose `last_modified` (the time it went to Trash) is older than the window, through the same purge with reason `retention_purged`. Settings: `NOTES_TRASH_PURGE_ENABLED` (on by default, off in test mode), `NOTES_TRASH_RETENTION_DAYS` (default 30; 0 or less turns the job off), `NOTES_TRASH_PURGE_INTERVAL_SEC` (default 86400) and `NOTES_TRASH_PURGE_BATCH` (default 200).

Grace period after upgrade (owner decision, 2026-12-10): the server records when the worker first ran, in `Databases/notes_trash_retention.json`, and keeps that date when the job is turned off and on again. Nothing is purged until the window has passed since then, so notes already in Trash at the upgrade get the full window from the first run, and notes trashed later follow the normal rule.

`GET /api/v1/notes/trash` reports `trash_retention_days`. It is null exactly when `NOTES_TRASH_PURGE_ENABLED` is set to false or `NOTES_TRASH_RETENTION_DAYS` is 0 or less. Otherwise it is `NOTES_TRASH_RETENTION_DAYS`: the configured policy, with an unset `NOTES_TRASH_PURGE_ENABLED` counted as on. It does not say whether this process runs the worker (test mode turns the worker off unless the flag is set, and still reports the policy), and it does not count the grace period, during which a note can stay longer.
