# /notes UX review, round 2: did ADR-142 deliver?

**Date:** 2026-12-11
**Base:** `origin/dev` 61000a9261 (contains PR #4401 merge 7298ce5032; does **not** contain TASK-16052.1, which is still open as PR #4623)
**Branch:** `feat/notes-ux-round2`
**Holds the UI to:** [ADR-142](../ADR/142-notes-workspace-ia-calm-writing-and-lifecycle-boundaries.md) (incl. the 2026-12-10 amendment), ADR-031/037/038/039/040/065
**Issues file:** [`2026-12-11-notes-ux-review-round2.issues.json`](2026-12-11-notes-ux-review-round2.issues.json)

This is the first committed baseline for `/notes`. The 2026-12-05 audit and `IMPLEMENTATION_PLAN_notes_ux_remediation.md` were never committed, so "baseline" below means the numbers quoted in ADR-142's Context section and TASK-16052's acceptance criteria.

---

## 1. Scope and provenance

| Area | How it was inspected | Limits |
|---|---|---|
| Stack | FastAPI (Python 3.12 venv) on :8010 (lived-in) and :8011 (empty), single-user; Next.js dev on :8090 (8080 was held by another session); real Chromium via Playwright 1.65 scripts | Dev build. First page compile took 36.8 s, so load time is not a finding. |
| Data | Seeded **through the API only**: 600 notes, 81 tags (80 + `captured`), 12 Collections (2 Smart Rule), 3 legacy saved filters, 50 wikilink-dense notes with dangling links, 25 checklist notes (108 tasks, 20 with due/priority), 5 notes with attachments, 1 Studio document, a ~10k-word note, 10 trashed notes, long/CJK/RTL/emoji titles. A separate empty account on :8011. | All notes share one creation day, so Timeline grouping was not stress-tested. Sync v2 is inactive (local-only), so Sync-active copy was checked in code, not live. |
| Viewports and themes | 1440×900 Light + Dark (all surfaces); 1024×768 and 390×844 Light (canvas matrix, capture, find, lifecycle) | 1024/390 Dark was spot-checked only through the shared tokens. |
| Accessibility | `@axe-core/playwright` (wcag2a/aa, 21a/aa, 22aa) on default view, editor + inspector, Tasks, Trash, Graph, Collection, Studio, both themes. Keyboard-only pass of capture, find, link and lifecycle. | No screen-reader run. |
| Code | Full read of the new surfaces (`NotesInspectorRail`, `NotesTasksWorkspace`, `NotesAttachmentsPanel`, `NotesConflictDiffModal`, `NotesToolbar`, `NotesSectionHelpButton`, `notes-trash.ts`, Smart Rules editor) and NotesDock, with file:line citations below. | — |
| Not exercised live | Save-to-Notes from `/chat` (needs an LLM answer), `/reading` and Document Workspace page notes (need ingested media), Flashcards/Study Pack handoff, Graph AI suggestions, saved-filter → Smart Collection migration, tab-return (not on `dev`). | Findings for these are `[Verified in code]` or omitted. |

Evidence tags: `[Observed live]`, `[Verified in code]` (file:line under `apps/packages/ui/src/`), `[Backend-UI gap]`, `[Hypothesis]`. Screenshots, JSON measurements and drivers live in `ux-audit/notes-round2/` (gitignored).

---

## 2. Executive summary

ADR-142 paid down real debt. Dark-paper Studio works, the inline Undo / offline queue / conflict bar are honest and calm, the sidebar naming inversion is gone, and the empty draft hides most secondary chrome. But the remediation shipped one big PR's worth of new surface without the polish pass it needed. Two of its headline claims do not hold in the running app, and the Rich editor still corrupts notes.

**Top 5 findings**

1. **R2-WRI-01 (P0)**: editing any note in **Rich** mode rewrites its whole Markdown through a lossy converter. One keystroke inserted blank lines between table rows (the table breaks), inserted blank lines into a fenced code block and stripped trailing spaces inside it, turned a hard line break into a paragraph break, and re-indented a nested list. This predates #4401, but ADR-142 consequence 4 claims a lossless Rich bridge (ADR-031).
2. **R2-TSK-01 (P1)**: the `/notes?view=tasks` deep link never opens Tasks. The URL is stripped to `/notes` on first render, on both the empty and the lived-in account. It is an effect race in `NotesManagerPage.tsx:2994-3009`.
3. **R2-LNK-01 (P1)**: Rich-mode `[[` suggestions search only the ~20 notes on the current list page. `[[Long` offers only "+ Create note "Long"" while "Long-form manuscript…" exists, which invites duplicates. Markdown mode has the opposite gap: it never offers "+ Create note" for a missing title.
4. **R2-SAF-01/02 (P1)**: the permanent-delete and Empty Trash dialogs still promise "cloud backup history remains governed by your sync retention policy". The ADR-142 amendment removed that guarantee: synced devices now delete their copies. Separately, Trash never mentions the 30-day automatic purge, even though `GET /notes/trash` reports `trash_retention_days`.
5. **R2-WRI-02 (P1)**: the canvas is **still squeezed at 1024×768**. Split gives 220 px (28.6% of the viewport) against the ~200 px baseline; Edit gives 280 px, the `min-h` floor. The header wraps to 3 rows, "Keyboard shortcuts" takes a row of its own, Formatting + Assist take 2 more, and the Inspector opens by default on every note. On an ordinary note it shows "Note tasks 0 · Reconcile now" and a Sync jargon block.

---

## 3. ADR-142 claim scorecard (before Phase 2)

| # | Claim | Status | Evidence and measurement |
|---|---|---|---|
| 1 | 4-concept organization; naming inversion gone; Inbox orthogonal | **Partial** | Inversion gone: moodboards render as "Collection" and `/notes/collections` as "Saved filter" (`NotesSidebar.tsx:776,836`). The default sidebar still exposes **20 interactive controls** and about 10 organizing concepts at the top level (Notes/Trash, List, Timeline, Inbox, Collection, Graph, Tasks, Saved filter, Tags, Recent, Pinned), against a baseline of 9. **Inbox is still a mutually exclusive view:** picking Timeline turns Inbox off (`aria-pressed` read live). There are also four names for one concept: "Smart Collection", "smart rules", "Auto-matched", "Notebook". `[Observed live]` |
| 2a | Zero-click blank draft; secondary chrome hidden until content | **Partial** | `+`, Alt+N and `?new=1` all land focus in Title (0 extra clicks). A cold load shows the draft but focus stays on `<body>` (1 click). NotesDock needs 3 (open, "New note", click title). The first keystroke reveals Save & new, Generate title, Create study pack and the Assist row, so the canvas jumps 92 px at 1024 and 28 px at 1440 mid-typing. `[Observed live]` |
| 2b | Canvas no longer squeezed (baseline ~200 px @1024 Split, ~131 px @390) | **Partial: Not delivered at 1024** | See table 3a. 1024 Split = 220 px (28.6%), 1024 Edit = 280 px (36.5%, floor). 390 = 280 px (33.2%), improved. 1440 normal note: 399 px Edit (44.3%), 369 px Split. With the inspector, a 1440 note has 36 controls above the canvas (26 at 1024). `[Observed live]` |
| 2c | Collapsible Right Inspector, test IDs and a11y kept | **Partial** | Toggle has `aria-pressed` and keyboard works. The rail's own close button drops focus to `<body>`. Open/closed state is not remembered (`useState(true)`, `NotesEditorPane.tsx:598`): it reopens on reload and on every Graph/Tasks round trip. Tabs have no tabpanel/`aria-controls` (`NotesInspectorRail.tsx:89-103`). Below 1280 px it stacks under the editor. Empty sections still render: "Note tasks 0" with Reconcile, an empty Sources box (`NotesEditorPane.tsx:2355`). `[Observed live]` |
| 3 | Dark-Paper Studio, Light-Paper preview, literal `@page` | **Delivered** | Dark sheet `#1d2128` / ink `#e7e9ee` (≈13:1). Light preview `#fbfaf7` / `#1f2328`; the toggle flips to "Match app theme" with `aria-pressed=true`. `@page` exists in the Print / Save-as-PDF document (`export-utils.ts:334`). Minor: browser Ctrl+P on the page prints the sidebar and inspector (checked under `emulateMedia print`). `[Observed live]` |
| 4 | Rich placeholder + `[[wikilink]]` combobox parity, ADR-031 lossless | **Not delivered** | Placeholder works. Rich `[[` searches only the loaded page (`NotesEditorPane.tsx:634-650`). Markdown never offers "+ Create note" (`:739-740`). The list is pinned to the editor's bottom edge, not the caret: at 1440 it sat ~260 px below the caret line. **Lossless fails:** the byte-compare after a one-character Rich edit shows 6 hunks (table, code fence, hard break, nested list, final newline). `[Observed live]` |
| 5 | Permanent Delete / Empty Trash behind `confirmDanger`, Sync-aware copy | **Partial** | `confirmDanger` is used, Escape returns focus to the trigger, and the server message carries skipped/failed counts. The copy contradicts the 2026-12-10 amendment (`NotesManagerPage.tsx:1563,1584,1607,1628`). No retention notice: `trash_retention_days` is unused in the UI. `[Observed live]` `[Backend-UI gap]` |
| 6 | `/notes?view=tasks` with metadata, reconcile, drift review | **Partial** | The workspace works from the sidebar "Tasks" button and the inspector's "Open all tasks": filters, metadata badges, add form. **The deep link is broken.** A failed task fetch renders "No tasks match the current filters" (`NotesTasksWorkspace.tsx:73-76,498-513`). Every row shows "Reconcile". The empty-state copy contains literal backticks. `[Observed live]` `[Verified in code]` |
| + | Conflict Diff (409) | **Partial** | The bar is clear: "Your edits are still here: keep your version, use theirs, or copy your text." The diff is positional (`NotesConflictDiffModal.tsx:24-43`): one inserted line marked every later line as changed. Accept buttons stay enabled while the server copy loads or fails (`:122-145`). `[Observed live]` |
| + | Attachment Manager, calm when sync is inactive | **Partial** | No raw error code, but every note's inspector says "Canonical attachment registry requires Sync-backed attachment storage. Inline file uploads still work from the editor toolbar." (`NotesAttachmentsPanel.tsx:263`). `[Observed live]` |
| + | Graph upgrades | **Partial** | Dark theme renders correctly. With 600 notes, "All notes" is disabled (500 cap) and the default focus is the most recently edited note, often a single unlinked node. The toolbar wraps to 3 rows at 1440. `[Observed live]` |
| + | Tab-return preservation (16052.1) | **Not on `dev`** | Lives in open PR #4623; not retested here. |

### 3a. Writing-canvas measurements (editable region, visible px / % of viewport height)

| Viewport | Note | Edit · MD | Split · MD | Split · Rich | Preview |
|---|---|---|---|---|---|
| 1440×900 | blank draft, before / after first key | 496 (55.1%) / 468 (52.0%) | — | — | — |
| 1440×900 | normal note (tags + inspector) | 399 (44.3%) | 369 (41.0%) | 351 (39.0%) | 478 (53.1%) |
| 1024×768 | blank draft, before / after first key | 328 (42.7%) / 280 (36.5%) | — | — | — |
| 1024×768 | normal note | **280 (36.5%)** | **220 (28.6%)** | 320 (41.7%) | 408 (53.1%) |
| 390×844 | normal note (view toggles move into ⋯) | 280 (33.2%) | n/a | n/a | n/a |
| 390×844 | checklist note, Rich | 398 (47.2%) | n/a | n/a | n/a |

Controls above the canvas, normal note: 36 at 1440 (incl. inspector), 26 at 1024. Header rows: 2 at 1440, 3 at 1024. Formatting + Assist: 2 rows once a note has content.

---

## 4. Journeys

| # | Journey | 1440 (L/D) | 1024 | 390 | Keyboard-only | Friction |
|---|---|---|---|---|---|---|
| 1 | Quick capture | Cold: 1 click to type. `+`: 1 click. Alt+N: 1 chord. `?new=1`: 0. Empty state: same, plus a redundant "Create note" CTA beside an already-open draft. | same; 92 px jump on first key | Cold: 1 tap | Alt+N → Title focused ✓ | Chrome appears at the first character (R2-WRI-03). Dock: 3 clicks. |
| 2 | Find and reopen 1 of 600 | Search: 2 clicks + 10 keys. Tag: 1 click + ~12 keys → 17 notes with a filter summary. Collection: 4 clicks (view → select → card). | — | "Browse notes" (focus lands in search ✓) + type + tap = 2 taps | ArrowDown/Enter in the search box do nothing, though the hint says "use the arrow keys"; Tab is needed | R2-ORG-05 |
| 3 | Link `[[New idea]]` → create → backlink → Graph → back | Markdown: suggestions for existing titles ✓, **no create option**. Rich: create offered even when a match exists. Graph: 1 click; "Back to notes": 1 click. | — | — | Enter applies the suggestion. Escape with no list open ejects focus to the notes list. | R2-LNK-01/02/03, R2-WRI-06 |
| 4 | Organize (saved filter → Smart Collection, add/remove) | Not driven live. Organize is collapsed by default; "Convert to Smart Collection" at `NotesSidebar.tsx:906`. Card "Remove" is a 54×21 target. | — | — | — | R2-ORG-03/04, R2-VIS-01 |
| 5 | Tasks round trip | Inspector "Open all tasks" or sidebar "Tasks": 1 click. **Deep link fails.** "Edit" per row; due date is free text. | — | — | — | R2-TSK-01..04 |
| 6 | Study (Studio → print → flashcards) | Studio dark ✓, print preview ✓ (1 click). Four separate study entries (header "Create study pack"; overflow "Notes Studio", "Generate flashcards", "Generate quiz"). | — | — | — | R2-TSK-06 |
| 7 | Lifecycle | Delete: 2 clicks, no confirm, focus moves to inline Undo ✓. Undo: 1 click ✓. Trash: 1. Delete permanently: 2. Empty Trash: 2. | — | Delete via ⋯ (15-item menu) | Undo focus ✓, Escape returns focus to trigger ✓ | R2-SAF-01/02/05 |
| 8 | Resilience | Leave guard fires on a dirty draft ✓. Offline: "Saved on this device. It will sync when the server is reachable." plus "1 draft(s) pending sync"; synced on reconnect ✓. Two-tab conflict detected ✓. After leaving a dirty draft, `?note=<id>` opened the recovered draft ("Note 302daae4-…") instead of the requested note (2 repros). | — | — | — | R2-SAF-03/04, R2-WRI-07 |
| 9 | Cross-surface | NotesDock: "Open in Notes" with an unsaved dock edit → no guard; /notes shows the older saved body. Chat / reading / Document Workspace not driven. | — | Dock is desktop-only | — | R2-XS-01/02 |

---

## 5. Strengths worth protecting

1. **Honest save states.** "Saved on this device. It will sync when the server is reachable.", the queued-draft count, and automatic sync on reconnect. The conflict bar says what happened and what you can do, in plain words.
2. **Inline Undo for delete.** No modal; focus moves to Undo; restore reinstates the URL.
3. **Dark-Paper Studio** with a real light print preview and an `aria-pressed` toggle; ink contrast is ≈13:1.
4. **Addressable notes.** `?note=`, `?new=1` and Alt+N all land in the Title field; the leave guard protects dirty drafts.
5. **Calm blank draft on first paint.** The empty draft shows 19 controls and a 55% canvas at 1440 before typing.

---

## 6. Findings

Severity: P0 blocks a task or loses data · P1 major friction or WCAG 2.2 AA failure · P2 minor friction · P3 polish. Baseline: New / Regressed / Unchanged / Resolved against ADR-142 consequences and TASK-16052 ACs.

### Organization

**R2-ORG-01. Inbox is still a view, not a scope.** P2 · M · `[Observed live]` sidebar view buttons · Baseline: Unchanged (ADR-142 consequence 1).
Picking Timeline, Collection or Graph silently drops the Inbox filter, so "what's in my inbox on a timeline" can't be expressed. *Consistency and standards; PKM user.* **Fix:** move Inbox beside Notes/Trash as a scope toggle that persists across List/Timeline/Graph. decision: none.

**R2-ORG-02. The sidebar still offers ~10 organizing concepts and 20 controls by default; overlays occlude controls.** P2 · M · `[Observed live]` · Unchanged.
The "Views" grid gives 8 equal-weight toggles. At 1024–1440 the "More filters below" hint sits on top of the Graph/Tasks buttons and the Filters header, and the "20 / page" selector is clipped at the sidebar edge. In Trash, the irrelevant view buttons stay visible. *Aesthetic and minimalist design; Hick's law; first-time user.* **Fix:** group as Scope (Notes · Inbox · Trash) / View (List · Timeline · Graph) / Go to (Collections · Tasks); hide views in Trash; fix the overlay and pagination width. decision: owner (layout of the 4-concept model).

**R2-ORG-03. One concept, many names; "Collections" clashes with the app's reading-list Collections.** P2 · S · `[Verified in code]` `NotesCollectionControls.tsx:243-286`, `NotesSidebar.tsx:906,1355-1358`, `notes-manager-utils.ts:1551`, `routes/route-registry.tsx:406` · New.
Smart Collection / smart rules / Auto-matched / Notebook / preset all appear, and `/collections` is a different feature. *Match between system and real world.* **Fix:** one term ("Smart collection" and "Matches automatically"); rename notes Collections if the owner wants to keep `/collections`. decision: owner.

**R2-ORG-04. A failed Smart Rule save collapses the editor and discards the edits.** P2 · S · `[Verified in code]` `hooks/useNotesListManagement.tsx:969-976` swallows the error; `NotesCollectionControls.tsx:98-102` then runs `setRulesOpen(false)` · New.
*Error recovery; PKM user.* **Fix:** return success from the hook and keep the form open on failure. decision: none.

**R2-ORG-05. Arrow keys from the search box don't reach results, despite the hint.** P2 · S · `[Observed live]` · New.
*Keyboard user.* **Fix:** ArrowDown in search focuses the first result. decision: none.

### Writing

**R2-WRI-01. Rich edits corrupt Markdown (tables, code fences, hard breaks, nested lists).** **P0** · S (guard) / L (converter) · `[Observed live]` byte-compare (`ux-audit/notes-round2/specs/08-lossless.spec.ts`); `[Verified in code]` `notes-manager-utils.ts:1783-1802` re-serializes every block and joins with `\n\n`; `NotesManagerPage.tsx:2374-2384` runs it on every Rich input · Unchanged (pre-dates #4401; contradicts ADR-142 consequence 4 and ADR-031).
*Error prevention; trust; long-form writer, student.* **Fix (now):** only allow Rich editing when `wysiwygHtmlToMarkdown(markdownToWysiwygHtml(md))` reproduces the note; otherwise stay in Markdown and say why. **Fix (later):** make the converter round-trip tables, fences and breaks (ADR-142 Horizon 2 gate). decision: none (enforces ADR-031).

**R2-WRI-02. The canvas is still squeezed at 1024×768, and the header and toolbars wrap.** P1 · M · `[Observed live]` table 3a · Unchanged at 1024 (ADR-142 consequence 2).
"Keyboard shortcuts" takes a full row under the title (`NotesEditorPane.tsx:1124-1140`) even though `?` and the help modal exist. Assist wraps to its own row. The header wraps to 3 rows. *Aesthetic and minimalist design; long-form writer on a laptop.* **Fix:** drop the standalone shortcuts row (keep `?` and the ⋯ entry); fold Assist into one menu below 1280 px; keep the header to one row by moving "Create study pack" into ⋯ as on mobile. decision: none.

**R2-WRI-03. Secondary chrome appears on the first character and shifts the canvas mid-typing.** P2 · S · `[Observed live]` 92 px at 1024, 28 px at 1440 · New.
*Progressive disclosure done abruptly; quick-capture user.* **Fix:** reveal it after the first save or on blur, or reserve the space. decision: owner (ADR-142 says "until title or content is entered").

**R2-WRI-04. The Inspector opens on every note, forgets that you closed it, and shows empty or jargon sections.** P1 · S · `[Observed live]` · Regressed (new chrome from #4401).
It takes ~320 px at 1440 (editor 906 → 570 px). For an ordinary note it shows "Note tasks 0 · Reconcile now · Open all tasks", the attachment-registry jargon, and an empty Sources box. *Calm writing; recognition over recall.* **Fix:** remember open/closed; hide Reconcile when there are no tasks; hide the empty Sources box; plain-language attachments copy. decision: none.

**R2-WRI-05. "Editing: Manual" footer on every note, including blank drafts.** P3 · S · `[Observed live]` `hooks/useNotesEditorState.tsx:3333` · New.
Provenance jargon where there is no provenance. **Fix:** show the provenance footer only when the note has a source. decision: none.

**R2-WRI-06. Escape in the editor throws focus to the notes list.** P2 · S · `[Observed live]` · Unknown baseline.
*Keyboard user.* **Fix:** Escape in the editor only closes popups. decision: none.

**R2-WRI-07. Untitled saved notes show "Note <uuid>" as the heading; a dirty-draft recovery can hijack `?note=`.** P1 (raised from P2 in Phase 2: after a reload, `?new=1` opened the last note and appended typing to it, `out/p09.json` runs 2 and 4) · S/M · `[Observed live]` `NotesEditorHeader.tsx:142` · New.
**Fix:** show "Untitled note"; honour an explicit `?note=` over draft recovery. decision: none.

**R2-WRI-08. Mobile formatting toolbar overflows with no affordance; "Keyboard shortcuts" is shown on touch.** P3 · S · `[Observed live]` (code button at x=474 on a 390 viewport) · New.

### Safety and lifecycle

**R2-SAF-01. Purge and Empty Trash copy promises cloud history that no longer exists.** P1 · S · `[Verified in code]` `NotesManagerPage.tsx:1563,1584,1607,1628`; `[Observed live]` dialog text · Regressed by the 2026-12-10 amendment (the UI was not updated).
Under the amendment, purge publishes id-only tombstones and devices delete their copies. Telling users "cloud backup history remains" invites them to rely on a backup that won't exist. *Error prevention; trust.* **Fix:** "This permanently deletes the note. Synced devices remove their copies too. This can't be undone." decision: none.

**R2-SAF-02. Trash never says notes are purged after 30 days.** P1 · S · `[Backend-UI gap]` `GET /api/v1/notes/trash` → `trash_retention_days`; not referenced anywhere in `apps/packages/ui/src` · New.
"Deleted notes wait here" implies forever. *Visibility of system status.* **Fix:** "Notes in Trash are deleted permanently after N days." when the value is non-null. decision: none.

**R2-SAF-03. Conflict diff is positional; accept buttons are live while loading or failed.** P2 · S/M · `[Observed live]` `NotesConflictDiffModal.tsx:24-43,122-145` · New.
**Fix:** LCS line diff; disable accept until the server copy has loaded. decision: none.

**R2-SAF-04. Every Trash row carries a red "Delete permanently" at equal weight to Restore; Empty Trash doesn't say how many.** P3 · S · `[Observed live]` · New. decision: none.

**R2-SAF-05. Attachment delete has no undo toast** (recoverable only via the "Deleted" filter). P3 · S · `[Verified in code]` `NotesAttachmentsPanel.tsx:115,383-391` · New. decision: none.

### Linking and Graph

**R2-LNK-01. Rich `[[` suggestions only search the loaded page and offer "+ Create" for titles that exist.** P1 · S · `[Observed live]`; `[Verified in code]` `NotesEditorPane.tsx:637` (`pool = wikilinkCandidates.length > 0 ? wikilinkCandidates : wikilinkSuggestions`) · Regressed against the "parity" claim.
*Error prevention (duplicates); PKM user.* **Fix:** use the server-backed suggestions, as Markdown does. decision: none.

**R2-LNK-02. Markdown `[[` never offers "+ Create note".** P2 · S · `[Observed live]`; `NotesEditorPane.tsx:739-740` requires `suggestions.length > 0` · Partial delivery of the TASK-16052 AC. **Fix:** open the list when a create option exists. decision: none.

**R2-LNK-03. Suggestions are pinned to the editor's bottom edge, not the caret.** P2 · M · `[Observed live]` (list at y=664, caret line ~y=404) · Partial ("caret-anchored" AC). decision: none.

**R2-LNK-04. Graph at 600 notes opens on a single node; "All notes" capped at 500; toolbar wraps to 3 rows.** P2 · M · `[Observed live]` · New. **Fix:** default to the most-linked neighbourhood; collapse the toolbar. decision: none.

### Tasks and Studio

**R2-TSK-01. `/notes?view=tasks` deep link is stripped on load.** P1 · S · `[Observed live]` both accounts; `[Verified in code]` `NotesManagerPage.tsx:2994-3009`: the mount-time `onViewModeChange('list')` runs before the route-driven `setListViewMode('tasks')` lands, so the route hook removes `view=tasks` and the sync effect reverts to List · Regressed (consequence 6). decision: none.

**R2-TSK-02. A failed task fetch looks like "No tasks match the current filters".** P1 · S · `[Verified in code]` `NotesTasksWorkspace.tsx:73-76,498-513` (no error branch, `retry:false`) · New.
*Visibility of system status.* **Fix:** an error state with Retry. decision: none.

**R2-TSK-03. Task jargon: "Reconcile" on every row, "Projection drifts", raw `projection_status` and `reason_code`.** P2 · S/M · `[Observed live]`; `NotesTasksWorkspace.tsx:286,312,493,617,651-659,706-747` · New.
**Fix:** move Reconcile into row overflow as "Re-check note"; human labels for states; translate drift reasons. decision: none.

**R2-TSK-04. The Add-task form is a permanent 4-row block; due date is free text; the target-note picker lists only the current page.** P2 · S/M · `[Observed live]`; `NotesManagerPage.tsx:3320` · New. **Fix:** collapse behind "Add task"; `<input type="date">`; server note search. decision: none.

**R2-TSK-05. Empty-state copy shows literal backticks ("Add checkboxes (`- [ ]`)").** P3 · S · `[Verified in code]` `NotesTasksWorkspace.tsx:511` · New.

**R2-TSK-06. Four separate study entry points; browser print includes app chrome.** P3 · S · `[Observed live]` · Unchanged. decision: owner (study IA).

### Visual, accessibility and responsive

**R2-VIS-01. WCAG 2.2 AA failures from axe.** P1 · S · `[Observed live]` · New (new surfaces).
(a) Dark: Inspector "All" tab and attachments "Active" filter, white on `#5c8dff`, 3.13:1 (`NotesInspectorRail.tsx:97`, `NotesAttachmentsPanel.tsx:227`, also `NotesTasksWorkspace.tsx:362`: `bg-primary text-white`). (b) Light: Collection "Delete" danger button, 4.11:1. (c) Collection card "Remove" target 54×21 px (2.5.8). **Fix:** use the existing `primary-foreground` token, the AA-safe danger text token, and a ≥24 px target. decision: none.

**R2-VIS-02. Closing the Inspector with its own button drops focus to `<body>`.** P1 · S · `[Observed live]`; `NotesEditorPane.tsx:1937` · New. **Fix:** return focus to the header toggle. decision: none.

**R2-VIS-03. NotesDock uses undefined `text-warning`/`bg-warning`.** P2 · S · `[Verified in code]` `NotesDockPanel.tsx:1291,1305,1383`; the defined token is `warn` (`tailwind.config.js:22`) · New.
"Unsaved changes" gets no warning colour and the unsaved-tab dot is invisible. decision: none.

**R2-VIS-04. Dark-mode list checkboxes render as bright white squares.** P3 · S · `[Observed live]` · Unchanged.

**R2-VIS-05. `NotesToolbar.tsx` is dead code** (no importers; only a comment in `e2e/utils/page-objects/NotesPage.ts:5`). P3 · S · `[Verified in code]` · New. **Fix:** delete it.

### Cross-surface

**R2-XS-01. NotesDock "Open in Notes" bypasses the unsaved-changes guard.** P1 · S · `[Observed live]`; `NotesDockPanel.tsx:1039-1041` calls `setOpen(false); navigate(…)` while Close goes through `handleRequestClose` (`:387-396`) · New.
/notes opened the older saved body with no warning; the dock edit survives only in memory until a refresh. *Error prevention.* **Fix:** route through the same guard. decision: none.

**R2-XS-02. Dock and /notes disagree.** P2 · M · `[Verified in code]` · New.
Differences: 409 is a toast in the dock (`:705-711`) vs a diff bar in /notes. No wikilink autocomplete in the dock. "Keywords (comma-separated)" vs "Tags". "Note title..." vs "Title". The dock is not zero-click. "Untitled Note" vs "Untitled". Underscore locale keys (`option:notesSearch_taskIncompleteReconciliationWarning`, `:749,794,1307`) can never resolve. decision: none.

---

## 7. Ranked improvement plan

**Horizon 0 (quick wins, all `decision: none`, S):** R2-WRI-01 guard → R2-TSK-01 → R2-LNK-01/02 → R2-SAF-01/02 → R2-XS-01 + R2-VIS-03 → R2-TSK-02 → R2-VIS-01/02 → R2-WRI-04 → R2-WRI-02 (shortcuts row) → R2-ORG-04 → R2-WRI-05/07 → R2-TSK-05 → R2-VIS-05.

**Horizon 1 (structural):** R2-WRI-01 converter that round-trips tables, fences and breaks (unblocks Rich for those notes); R2-ORG-01 Inbox as scope; R2-ORG-02 sidebar regrouping; R2-LNK-03 caret-anchored suggestions; R2-SAF-03 LCS diff; R2-TSK-03/04 task language and form; R2-XS-02 dock parity (shared conflict and wikilink components); R2-LNK-04 graph default focus.

---

## 8. Owner decisions

1. **Name for curated note groups** (R2-ORG-03). *Recommended:* keep "Collections" in /notes, use "Smart collection / Matches automatically" everywhere, and rename the reading-list `/collections` page "Reading lists" (it is the newer, narrower feature).
2. **Sidebar grouping** (R2-ORG-02). *Recommended:* three labelled rows: Scope (Notes · Inbox · Trash), View (List · Timeline · Graph), Go to (Collections · Tasks); saved filters move into the tag filter's menu.
3. **When secondary chrome appears on a new draft** (R2-WRI-03). *Recommended:* after the first successful save, not the first character.
4. **Inspector default for new users** (R2-WRI-04). *Recommended:* closed by default; it opens automatically only when the note has tasks, links or files.
5. **Rich mode for notes with tables or code** (R2-WRI-01, Horizon 1). *Recommended:* keep the guard until the converter passes a round-trip corpus test; then lift it note type by note type.
6. **Study entry points** (R2-TSK-06). *Recommended:* one "Study ▾" menu (Studio, Flashcards, Quiz, Study pack).

---

## 9. Improvements shipped (Phase 2)

Branch `feat/notes-ux-round2`, PR #4728 against `dev` (auto-merge not armed). Slices 1–9 were the first pass. Slices 10–23 are the burn-down that followed, with the owner defaults approved on 2026-12-11. Slices 24–36 (2026-12-12) finish the backlog. Nine slices, in severity order, each with a Backlog task, a red-first Vitest test, and a live re-measure on the audit stack. All live checks ran on the Next dev build: backend :8010 single-user, lived-in corpus of about 600 notes.

### 9a. Per-slice results

| # | Finding | Task | Commit | Tests added | Before → after (live unless marked) |
|---|---|---|---|---|---|
| 1 | R2-WRI-01 (P0) | TASK-16403 | `7d1562b103`, `f71bac7709` | 10 unit tests (`richEditKeepsMarkdown`, including every built-in template), 1 page test, e2e | Before: a one-character Rich edit to the table note produced a 6-hunk byte diff. After: the note stays in Markdown with a toast, and the saved bytes are the original plus "Z". A plain note still opens in Rich and round-trips (`p08b`). So does a note with text directly under a heading (`p08c`). |
| 2 | R2-TSK-01 (P1) | TASK-16404 | `f0e3df53ad` | 1 route test, e2e | Before: `/notes?view=tasks` was rewritten to `/notes` and showed the list. After: the address holds and the Tasks workspace renders (`p04b`). |
| 3 | R2-LNK-01, R2-LNK-02 (P1) | TASK-16405 | `196c605afc` | 2 Vitest, e2e | Before: Rich `[[` searched only the loaded page, and Markdown never offered create. After: Rich `[[Long` finds "Long-form manuscript draft (10k words)", which is not on the loaded page, and Markdown offers `+ Create note "Zebra quantum xyz"` (`p06b`). |
| 4 | R2-WRI-10 (P1, new) | TASK-16188 | `c5f88cb364`, `f08c76939c` | 3 route tests, e2e | Before: text typed while `?new=1` was still pending got saved away, or focus jumped to the Title mid-sentence. After: the text stays in the body (`p09c`), and the e2e passed 3 of 3 with `--repeat-each=3`. A second "New note" while typing still starts a fresh note. |
| 5 | R2-SAF-01, R2-SAF-02 (P1) | TASK-16406 | `e2ac5e0319` | 3 Vitest, e2e | Before: the dialogs promised "cloud backup history remains governed by your sync retention policy", and nothing mentioned retention. After: "Synced devices remove their copies too. This can't be undone.", and Trash says "Notes in Trash are deleted permanently after 30 days." (`p07b`). |
| 6 | R2-XS-01 (P1), R2-VIS-03 (P2) | TASK-16407 | `63590fb5c8` | 1 dock test, e2e | Before: Open in Notes jumped to `/notes` with no modal and dropped the dock edit (`p07d`). After: the page stays on `/chat` and the Unsaved notes choice appears; Discard or Save then opens `/notes?note=…` (`p07c`). `text-warning` and `bg-warning` became `warn`. |
| 7 | R2-XS-03 (P1, new) | TASK-16408 | `761adec4af` | 1 dock test, 2 mocks moved to the real contract, e2e (shared with 6) | Before: a dock save of an existing note sent `PUT …?expected_version=1` and got 422 "header expected-version: Field required", so dock edits never reached the server. After: the PUT returns 200, the server holds the edit at v2, and `/notes` shows it (`p07c`, `p07d-check`). |
| 8 | R2-VIS-01, R2-VIS-02 (P1) | TASK-16192 | `eff1c7f7ca` | 2 guard tests, 2 Vitest, e2e | Axe before: light had collection color-contrast×1 and target-size×1. Dark had collection color-contrast×2, target-size×1, editor color-contrast×2 and tasks color-contrast×2. Closing the rail left focus on `BODY`. After: zero axe violations on default, editor, tasks, trash, graph, collection and studio, in both themes; focus returns to `notes-inspector-toggle` (`p03b`). |
| 9 | R2-TSK-02 (P1) | TASK-16193 | `9769ed3d4b` | 1 Vitest, e2e | Before (from code): a failed fetch rendered "No tasks match the current filters". After: with `GET /notes/tasks` blocked by a 503, both themes show the alert "Couldn't load tasks." with Retry and no empty state, and Retry recovers (`p04c`). |
| 10 | R2-WRI-07 (P1) | TASK-16194 | `f8f7f71b3a` | 2 page tests, 1 header test, e2e | Before: after leaving an unsaved draft, `?note=` and `?new=1` opened the recovered draft instead. After: the requested note opens and the address holds (`p07e`); `?new=1` typing is no longer lost (`p09d`). Untitled notes read "Untitled note". |
| 11 | R2-WRI-04 (P1) | TASK-16195 | `72ce093e45` (+ test follow-ups `35411c8556`, `ffd4f45529`) | 1 page test; 8 files and 1 e2e journey now open the Inspector first | Before: the Inspector opened on every note (editor 570 px wide at 1440). After: closed by default, editor 906 px; the choice persists; Reconcile shows only with tasks; plain attachments copy (`p02d`). |
| 12 | R2-WRI-02 (P1) | TASK-16196 | `da340f78c0`, `e445ba1acd` | 3 Vitest | Editor height at 1024 Edit: 280 → 327 px (36.5% → 42.6% of the viewport); Split 220 → 297; 1440 Edit 399 → 475. The shortcuts row became an icon, Assist became one menu, and the header fits one action row (`p02` → `p02k`). |
| 13 | R2-TSK-06 (P2, owner) | TASK-16201 | `07bda66d24` | 1 header test, 6 files updated, e2e page object | Before: four study entry points. After: one "Study" menu with Notes Studio, Generate flashcards, Generate quiz and Create study pack (`p10`). |
| 14 | R2-ORG-06 (P2) | TASK-16197 | `c0be51eded` | 1 page test (stage48 now mocks a verified owner) | Before: "No notes yet" at 300 ms on `/notes?view=tasks` with 0 list requests (`p11`). After: the list shows loading until the owner is verified (`p11b`). |
| 15 | R2-WRI-11 (P2) | TASK-16198 | `11cfa163bc` | 1 page test | Before: a title-only save showed "String should have at least 1 character". After: "Add some text to save this note.", no create request, and autosave waits (`p12`). |
| 16 | R2-LNK-05 (P2) | TASK-16199 | `567e12f0ca` | 1 page test | Before: + Create note left `[[Title` unclosed. After: the source saves `Plan: [[Title]]` in Markdown and Rich (`p13-markdown`, `p13-rich`). |
| 17 | R2-ORG-04 (P2) | TASK-16200 | `9b76fcf640` | 1 sidebar test | A stale-version Smart Rule save returns 409; the form now stays open with the edits kept (`p14`). |
| 18 | R2-ORG-05 (P2) | TASK-16200 | `dd6ecf3a9d` | 1 keyboard test | ArrowDown in search moves to the first result, and Enter opens it (`p15`). An IME keeps its arrows. |
| 19 | R2-SAF-03 (P2) | TASK-16200 | `84daf348b5` | 3 Vitest | A first-line server insert plus a local appended line now reads "2 differing line(s)", with rows aligned (`p16`); both choices stay disabled while the server copy loads (`p16b`, GET delayed 2.5 s). |
| 20 | R2-TSK-03 (P2) | TASK-16200 | `a3da200b59` | 1 Vitest | 66 task rows: Reconcile buttons 66 → 0, raw enums 0 (`p17`). Badge and review-panel wording is unit-tested only (no unsynced tasks in the corpus). |
| 21 | R2-WRI-03 (P2, owner) | TASK-16200 | `5369d81d44` | 1 class test updated | Before: the first keystroke shifted the editor 36 px at 1280 (`p18-before`). After: 0 px at 390, 1024, 1280 and 1440, before typing, after the first key and after saving (`p18-final`). |
| 22 | R2-ORG-03 (P2, owner) | TASK-16200 | `22ab215a45` | 1 sidebar test | The /collections heading changed from "Collections" to "Reading List". The Collection view says "Match notes automatically", with no "smart rule" (`p19-after`, `p19b`). |
| 23 | R2-ORG-02 (P2, owner, partial) | TASK-16200 | `81b3dc63ee` | 1 sidebar test | Scope / View / Go to groups. Trash went from 8 view buttons to 2. The pager and page-size select no longer overflow the sidebar at 1024–1440 (`p20-before` → `p20-after`). |
| 24 | R2-ORG-01 (P2) | TASK-16202 | `3040a66980` | 1 page test; 3 files updated | Inbox is a scope beside Notes and Trash. Inbox then Timeline: all 666 notes, filter dropped → 12 of 12, Inbox still pressed (`p21`). |
| 25 | R2-ORG-02 (P2, owner, rest) | TASK-16202 | `d17c068d67`, `ca845daf54` | 1 sidebar test; 2 files updated | "More filters below" covered Organize at 1024 and Organize + Filters at 1280 → covers nothing, and the list does not move (`p22`). "Organize" is now "Saved filters". The tag-menu move was declined (9d). |
| 26 | R2-LNK-03 (P2) | TASK-16203 | `698c7f31b0`, `e4409d00c7` | 2 Vitest | `[[` suggestions follow the caret. Markdown: 83 px below the line → directly under it. Rich: the list covered the typed line → sits above it (`p24`). |
| 27 | R2-LNK-04 (P2, partial) | TASK-16204 | `7f34f9d929` | 3 pytest (1 Postgres), 3 Vitest | Graph with no note open: 1 node, 0 links → 28 nodes, 39 links (`p25`), through a new read-only `GET /api/v1/notes/graph/hub`. Toolbar 233 → 165 px at 1024 and 181 → 113 px at 1440. One row at 1024 was not reached, and the 500-note cap is unchanged. |
| 28 | R2-TSK-04 (P2) | TASK-16205 | `c9168d7801` | 1 Vitest; 3 updated | 146 px form → 24 px "Add task" button; first task at y 364 → 242. The due date is a date field, and the note picker searches the whole library (`p26`). |
| 29 | R2-XS-02 (P2) | TASK-16206 | `a3203ce9b0`, `05671fde69`, `0240b2e469`, `bde7dfd598` | 5 dock tests; 3 updated | Dock on `/chat` (`p27`): an empty dock needed a click on New → type straight away; `[[` offered nothing → the same suggestions as /notes; a real 409 was a "Reload and try again" toast → the /notes alert and comparison, with both choices checked live. Labels match /notes. |
| 30 | R2-VIS-05 (P3) | TASK-16207 | `85df73cc31` | none (deletion) | `NotesToolbar.tsx` removed. |
| 31 | R2-TSK-05 (P3) | TASK-16207 | `270a1fb65a` | 1 updated | Unit only: "Start a line with - [ ] in any note, or use Add task." |
| 32 | R2-WRI-05 (P3) | TASK-16207 | `281a86bab3` | 4 assertions updated | "Editing: Manual" on a blank draft and a hand-written note → no footer (`p28`). |
| 33 | R2-SAF-04 (P3) | TASK-16207 | `6fb26fb2e4` | 1 page test | "Delete permanently" is a text button beside Restore. "Empty Trash" → "Empty Trash (43)", matching the server; the confirmation gives the count too (`p29`). |
| 34 | R2-SAF-05 (P3) | TASK-16207 | `31cc1ec997` | 1 Vitest | Unit only: deleting an attachment offers Undo. |
| 35 | R2-VIS-04 (P3) | TASK-16207 | `8db0716d3e` | 1 class test | Dark list checkboxes: white → surface colour. Light is unchanged (`p31`). |
| 36 | R2-WRI-08 (P3) | TASK-16207 | `6e345d251f` | 1 class test | 390 px touch: Code cut off → all 11 controls visible, toolbar 48 → 76 px. The shortcuts button is hidden on touch (`p32`). |
| 37 | R2-ORG-01/02 merged with NL-12 | TASK-16202 | merge of `dev` | 2 NL-12 sidebar test files updated; 1 new case | NL-12 (PR #4765) reached `dev` first and replaced the sidebar buttons with a Notes/Trash switch and a "View" select. Owner decision 2026-12-13: combine them. The switch is now Notes · Inbox · Trash, with Inbox's description as its accessible description. The View select lists List, Timeline, Collection, Graph and Tasks. Picking Collection or Tasks from the Inbox returns to Notes, because the Inbox filters only List, Timeline and Graph. The header reads "Inbox · List". The Scope / View / Go to button groups from slice 23 are gone. Unit tests only; not checked live. |

All paths above are relative to `ux-audit/notes-round2/out/` (gitignored). `e2e/ux-regression/notes-round2.spec.ts` now holds 9 tests, all passing against the audit stack.

### 9b. New findings in Phase 2

- **R2-WRI-10** (P1, fixed): see slice 4.
- **R2-XS-03** (P1, fixed): see slice 7. It was pre-existing on `dev`, and the dock tests mocked the same wrong query-string path, so they passed.
- **R2-WRI-07** raised to P1: see section 6.
- **R2-ORG-06** (P2): while the account is still being verified, the sidebar shows "NOTES 0 TOTAL" and "No notes yet / Getting started" to a user with 600+ notes.
- **R2-WRI-11** (P2): a note with a title and no body is rejected, and the UI shows the raw validation text "String should have at least 1 character".
- **R2-LNK-05** (P3): "+ Create note" leaves the typed `[[Title` unclosed in both modes.
- Two unnamed comboboxes in the Tasks create form. Phase 1's axe pass never reached Tasks, because R2-TSK-01 sent it back to the list. Fixed under slice 8.
- **Regression from slice 26, fixed in `e4409d00c7`:** measuring the caret crashed the Rich `[[` list where `getClientRects` is missing (jsdom). That slice's own test run had left out the Rich typing file; the wider run caught it.
- **Note ids in the dock:** the store types them as numbers, but the server sends UUID strings. The first version of "Use their version" converted the id and got `NaN`. Live output showed it, not the tests. Ids now pass through unchanged.

### 9c. ADR-142 claim scorecard after Phase 2

| # | Claim | Before | After | What changed / what remains |
|---|---|---|---|---|
| 1 | 4-concept organization | Partial | **Delivered** | A Notes · Inbox · Trash switch with a View select (NL-12, merged with R2-ORG-01/02 in slice 37), Inbox as a scope (R2-ORG-01), and one name per concept (R2-ORG-03). |
| 2a | Zero-click blank draft | Partial | Partial | Typing during a slow `?new=1` is no longer lost (R2-WRI-10). R2-WRI-07 is fixed. A cold load still leaves focus on `<body>`. |
| 2b | Canvas not squeezed | Not delivered at 1024 | Partial | R2-WRI-02: the Edit canvas at 1024 went from 36.5% to 42.6% of the viewport. |
| 2c | Collapsible Inspector, a11y kept | Partial | **Delivered** | Focus loss is fixed. Closed by default, it remembers the choice, and Reconcile shows only with tasks (R2-WRI-04). |
| 3 | Dark-Paper Studio | Delivered | Delivered | Axe-clean in both themes. |
| 4 | Rich and wikilink parity, ADR-031 lossless | Not delivered | **Partial** | Both modes now search the whole library and offer create. Lossless holds because Rich refuses notes it would rewrite, but those notes cannot use Rich until the Horizon 1 converter lands. Suggestions follow the caret in both modes (R2-LNK-03). |
| 5 | Permanent delete, Sync-aware copy | Partial | **Delivered** | Copy matches the 2026-12-10 amendment, and the retention period is shown. Purge defaults to on outside pytest, so default installs see it. |
| 6 | `/notes?view=tasks` | Partial | **Delivered** | Deep link, error state, plain wording, and a collapsed Add-task form that can target any note (R2-TSK-01 to 05). |
| + | NotesDock handoff (cross-surface) | Not scored | **Delivered** | Unsaved guard (R2-XS-01) and working saves (R2-XS-03). Conflicts, `[[` links, labels and type-to-start now match /notes (R2-XS-02). |
| + | Conflict diff, Attachments, Graph | Partial | Partial | The diff aligns lines (R2-SAF-03), attachment delete has Undo (R2-SAF-05, unit only), and Graph opens on a linked neighbourhood (R2-LNK-04). The graph's 500-note cap remains. |

### 9d. Owner decisions taken

On 2026-12-11 the owner approved the four recommended defaults:
- **Inspector closed by default** (R2-WRI-04): shipped.
- **One Study menu** (R2-TSK-06): shipped.
- **Sidebar regroup and naming** (R2-ORG-02/03): shipped, with two deviations:
  - The page was first named "Reading List", which every code default already used. On 2026-12-14 the owner chose "Reading Lists", and the page, nav and route labels now use it.
  - Saved filters stay out of the tag menu. They are already hidden in a collapsed section, so the move would save only that section's heading and help icon, and would mix tags with saved filters in one list (`p23`). The section is named "Saved filters" instead. The move can still be built if wanted.
- **Chrome after first save** (R2-WRI-03): not taken as written. Measurement showed the shift came only from the header wrapping at 1280. Revealing after the first save would have moved that shift to the save, and hidden Study, Generate title and the outline from drafts that cannot save yet. The breakpoint fix removed the shift at every measured width. The after-save reveal is still available if wanted.

- **Sidebar after NL-12** (2026-12-13): NL-12's switch and View select replace the Scope / View / Go to groups, and Inbox joins the switch as a scope (slice 37).
- **R2-WRI-06** (TASK-16208): the owner kept the AX-03 contract, so Escape in the editor still returns to the notes list. Closed with no code change.

Still open:
- Rich for tables and code (decision 5): unchanged.

### 9e. Remaining backlog, ranked

Every finding is shipped or closed except two, which are mitigated:

1. **R2-WRI-01**: a Rich converter that round-trips tables, code fences and hard breaks. Until then the guard keeps those notes in Markdown, so nothing is lost. Horizon 1; TASK-16452.
2. **R2-LNK-04**: the Graph opens on a linked neighbourhood, but its toolbar needs about 1,765 px against 564 px at 1024, so one row would mean dropping most labels. "All notes" is still capped at 500. TASK-16453.

Seen along the way, both older than this work:
- Graph ignores the sidebar's scope, tags and search.
- The graph's Tag select clips the bottom of "All tags".

Two tests outside the Notes gate were already failing on `origin/dev`, and this branch does not touch those paths:
- `CommandPalette.xp06`, "runs the command it highlights"
- `option-notes-route-identity`, whose source-string assertion predates the ADR-142 view props

### 9f. Known gaps in verification

- **A regression the slice gate missed.** The first version of the slice-1 guard compared bytes exactly. That refused Rich for every built-in template and any note with text directly under a heading, because the bridge only adds a blank line there. Slice 1's own gate ran two test files and missed it. The full gate at the end caught it (`stage38`, `stage40`), and `f71bac7709` fixes it by forgiving only that blank line and a single trailing space, outside code fences.
- **Gate cadence.** The required gate (`vitest run src/components/Notes src/components/Common/NotesDock --no-file-parallelism`) was not run after every slice: other sessions' pytest and vitest runs held the machine at load 13–21, and one full run took over 20 minutes for 8 of 189 files. Each slice ran its own files plus its neighbours. The full gate ran at the end: the first run found 2 failures (the guard regression above). After `f71bac7709` it passed: **190 files, 1648 tests, 0 failures** (1261 s). Typecheck: no new diagnostics against the 32-error baseline.
- **Already failing, recorded:**
  - The e2e NE-03 check that the editor is in the viewport after a TOC jump (`notes-wysiwyg.spec.ts`) fails at the merge-base with `origin/dev` too.
  - `src/components/Option/Collections` has 22 failures in 3 files (missing Router context; stale text). They fail the same with the committed locale.
  - Two of three tests in `notes-graph-suggestions.spec.ts` fail (End key focus on the Suggestions tab; "Stale" now also shows its reason code). They fail the same way with `dev`'s UI source.
- **Not run:**
  - The `notes-flashcards` e2e journey needs a live LLM provider.
  - TSK-06 print CSS was left out.
- **Final gate:** `vitest run src/components/Notes src/components/Common/NotesDock` passed 191 files / 1683 tests on the merge with `dev` (`91f84738f5`); later commits touch only an e2e fixture and docs. The round-2 e2e journeys pass 9/9. Lint, the shared-hooks ratchet, import cycles, strict tsc, the WebUI typecheck and the copy lint all exit 0. `bun run typecheck` inside `apps/packages/ui` reports 32 errors, all in test files and all older than this branch; CI runs the WebUI one.
- **Dev build only.** Live checks ran on the Next dev build, not a production build. At 390 px only the formatting toolbar was re-measured (R2-WRI-08).
- **Browsers.** Another process deleted the shared Chromium headless shell mid-session. The scratch specs used the cached chromium-1248 executable, and the repo e2e used a private `PLAYWRIGHT_BROWSERS_PATH`. Neither is CI.
- **Contrast scope.** jsdom cannot compute contrast, so the token choice is pinned by a source guard, and the real check is live axe on the seven surfaces listed in slice 8. Modals, the dock and mobile were not axe-scanned.
- **Global CSS.** The danger-button change is in `tailwind-shared.css`, so it applies app-wide. It raises contrast and was only measured on Notes surfaces.
- **Simulated states.**
  - The Rich wikilink Vitest sets the caret on a text node by hand; jsdom does not place it.
  - R2-TSK-02's "before" comes from reading the code; Phase 2 simulated the failure with a route block.
  - The R2-XS-03 e2e was not re-run against reverted code. The pre-fix scratch run showed the 422 and the modal staying open.
- **Backend environment.** On the merged tree, two runs of `test_notes_graph_edges.py` each lost one test, a different one, to the same sandbox EPERM on an unrelated source file. All 11 tests pass. The audit backend logged 232 "unable to open database file" errors (sandbox EPERM on file opens). One dock run hit a 500 from this; reruns passed.
- **Bandit.** Only R2-LNK-04 changed Python; Bandit finds nothing in the touched files.
- **Unit-tested only.** R2-SAF-05 (attachment Undo), because the audit server has no Sync file storage, and the R2-TSK-05 copy.
