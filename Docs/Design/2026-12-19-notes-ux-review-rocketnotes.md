# /notes UX review, round 3: what RocketNotes does that /notes doesn't

**Date:** 2026-12-19
**Base:** `origin/dev` f6f4aa681c7
**Reference:** [rocketnotes.app](https://rocketnotes.app/), the public homepage only
**Previous rounds:** [round 2](2026-12-11-notes-ux-review-round2.md) (ADR-142 claims; all findings shipped or mitigated). This round does not re-audit them.
**Backlog:** TASK-16980

RocketNotes calls itself "a study notebook built around your sources". Its pitch is "Notes that remember where every fact came from." That is close to what tldw's notes are meant to be. This review asks which of RocketNotes's patterns /notes should adopt, and where /notes is already ahead.

---

## 1. Scope and method

| Area | How | Limits |
|---|---|---|
| RocketNotes | Read the homepage text and screenshotted its UI mocks at 1440 and 390 px. | No account, so the app itself was not used. Everything about RocketNotes is what its homepage says or shows; nothing was measured. |
| tldw stack | FastAPI single-user on :8012 with a copy of the round-2 lived-in database (633 notes, tasks, links, tags). Next.js dev server on :8092. Chromium through Playwright 1.65. | Dev build. The machine's load average was 70–106 throughout, so speed is not a finding. |
| Viewports | 1440×900, 1024×768, 390×844, light theme. | Dark theme was not rechecked; round 2 covered it. No axe run this round. |
| Not driven live | Saving a passage from Document Workspace (no media is ingested in this database), and Knowledge QA "Save to notes" (needs an LLM). | The excerpt note in RN-SRC-01 was created through the API with the exact payload `TextSelectionPopover.tsx:224-234` sends, then opened in /notes. |

Evidence tags: `[Observed live]`, `[Verified in code]` (paths under `apps/packages/ui/src/` unless they start with `tldw_Server_API/`), `[Backend-UI gap]`. Screenshots, JSON measurements and the Playwright specs are in `ux-audit/notes-rocketnotes/` (gitignored). The RocketNotes screenshots are kept there too, under `reference/`, and are not committed.

---

## 2. Executive summary

tldw already has most of the machinery RocketNotes advertises: Knowledge QA keeps page-level citations, Document Workspace saves passages, Tasks gathers checklist items across notes, and flashcards remember which note they came from. /notes does not join these up, so it doesn't feel "built around your sources" the way RocketNotes looks.

**Top 5**

1. **RN-SRC-01 (P1): a saved quote can't take you back to its page.** Saving a PDF passage to Notes writes "— *Manual* (Page 142)" as plain text. Document Workspace has no page address to link to anyway: it reads only `?open=` / `?media_id=`. RocketNotes: "Every quote links back to its page."
2. **RN-MOB-01 (P1): on a phone, notes with tasks or links open the Inspector under the editor.** At 390×844 that leaves 128 px to write in (15% of the screen), against 280 px with it closed.
3. **RN-NAV-01 (P1): the note list gets about a quarter of the screen.** At 1440×900 the list's scroll area is 257 px tall and shows 6 notes; at 1024×768 it is 191 px (4–5 notes). Fifteen sidebar controls and a results bar sit above it.
4. **RN-WRI-01 (P2): no `/` menu.** RocketNotes's signature move ("Type / and build the note you need") does nothing in /notes. It's cheap to build here, because the caret-anchored `[[` list already exists.
5. **RN-ASK-01 (P2): "Chat about this note" leaves /notes and pastes the first 1,500 characters into /chat.** Longer notes get cut off and answers carry no citations. Knowledge QA can already answer from chosen notes with citations, but /notes has no way to open it with that scope.

---

## 3. Pattern by pattern

| RocketNotes pattern (homepage) | /notes on dev | Verdict |
|---|---|---|
| **Today** home: "3 things to do", recent note, sources | Opens on a blank "New note" draft; focus stays on `<body>` | Gap, owner decision (RN-HOME-01) |
| **`/` block menu**, "30+ blocks" (headings, checklists, flashcards, charts, callouts) | A 9-button formatting toolbar; typing `/` opens nothing (0 popups) | Gap (RN-WRI-01) |
| **Quote into note with its page number**; every quote links back | Each passage becomes a new note; the citation is plain text; the `media:12` tag shows to users | Gap (RN-SRC-01, -02) |
| Sources keep page numbers | Knowledge QA notes store `pageNumber` and `mediaId`, but the Inspector shows neither | Gap (RN-SRC-03) |
| **⌘K searches every page** | The palette finds note text: "power transfer unit" returned the excerpt note. It opens on Avatar settings and agent commands, though. | Parity in search; ordering gap (RN-CMD-01) |
| **Ask your sources**, answered only from them, with page citations | ⋯ → "Chat about this note" opens /chat with a pasted prompt | Gap (RN-ASK-01) |
| **To-dos**: every checklist in one numbered list, linked to its note, tick off in either place | `?view=tasks`: every task with its note, due date and priority. In Preview the checkboxes are disabled and `@due(…)` shows as raw text. | Mostly parity (RN-TSK-01) |
| Flashcards and quizzes from notes; "12 flashcards", "Quiz 92%" shown on the note | Study menu: Notes Studio, flashcards, quiz, study pack. Nothing on the note shows what was made from it. | Partial (RN-STU-01) |
| Calm page: serif title, body on white, no field chrome | Title, tags, toolbar and body each sit in a filled, bordered box; the title is 14 px, the same as body text | Gap (RN-VIS-01) |
| Markdown docs with a live share link | Markdown storage, export, Studio print. No public links (self-hosted). | Not adopted (section 6) |

---

## 4. Strengths worth protecting

1. **Linking.** `[[wikilinks]]` with whole-library suggestions, backlinks, and the Graph. RocketNotes's homepage shows none of these.
2. **Honest saving.** Autosave, an offline queue and a plain-language conflict bar (round 2).
3. **Tasks across notes** already matches RocketNotes's To-dos, and adds due dates, priority and filters (`r3-07-tasks.png`).
4. **⌘K finds text inside notes** (`r3-20-palette-query.png`).
5. **Open storage.** Notes are Markdown, with templates, export, Sync folder and import. RocketNotes gates PDF export and caps the free plan at 3 notes.
6. **Deeper provenance data.** A Knowledge QA note keeps the question, trust state, scope and each source's excerpt (`utils/knowledge-note-provenance.ts:5-45`). That's more than RocketNotes shows. The gap is in how it's displayed, not in what's stored.

---

## 5. Findings

Severity follows round 2: P0 blocks a task or loses data · P1 major friction · P2 minor friction · P3 polish. Effort: S ≤ 1 day, M a few days, L more.

### Sources and trust

**RN-SRC-01. A saved quote can't take you back to its page.** P1 · M · `[Observed live]` (payload replayed through the API) · `[Verified in code]`
`DocumentViewer/TextSelectionPopover.tsx:224-234` saves `> quote` plus `— *Title* (Page 142)` as text. In Preview the citation has no link (0 anchors, `r3-19-excerpt-preview.png`). There is nothing to link to anyway: `DocumentWorkspacePage.tsx:1461` reads only `open` and `media_id`, so no URL opens a document at a page. RocketNotes: "Every quote links back to its page, so you can always check your facts."
**Fix:** have Document Workspace read `page` (PDF) and `cfi` (EPUB) and scroll there. Write the citation as a Markdown link, e.g. `[Aircraft Operating Manual Vol 1, p. 142](/document-workspace?open=12&page=142)`, and check that Preview opens internal links in-app. decision: none.

**RN-SRC-02. Every passage becomes its own note, tagged with an internal id.** P2 · S · `[Observed live]` `[Verified in code]` same lines.
Ten quotes from one chapter make ten notes titled "Manual — Page N". Each carries the tags `document-excerpt` and `media:12`, and both show in the list row and the tag field ("media:12 (1)"). RocketNotes: "quote a sentence into any note."
**Fix:** "Save to Notes" still makes a new note by default. Next to it, **Add to existing note…** appends the passage to a note you pick. Once RN-SRC-01 puts the link back in the citation, the `media:` tag is no longer needed. decision: taken (section 8, item 2).

**RN-SRC-03. Knowledge QA source history hides page numbers and offers no way back.** P2 · S · `[Verified in code]`
`Notes/KnowledgeNoteHistory.tsx:110-127` renders each source's title, excerpt and URL with "Copy URL". `pageNumber` and `mediaId` are stored (`utils/knowledge-note-provenance.ts:8,15`) but never shown. "Selected media:" lists bare ids (`:67-79`). All of it sits in a collapsed "Original source history" inside the Inspector, which is closed by default.
**Fix:** show "p. 142", and add **Open source**, built from `mediaId` and `pageNumber` (the RN-SRC-01 route). Keep stored URLs copy-only, as the comment at `:10` requires: an internal route by id never fetches a stored URL. decision: none.

### Writing

**RN-WRI-01. No `/` menu.** P2 · M · `[Observed live]` (`/` at line start: 0 menus, `r3-05-slash.png`)
**Fix:** typing `/` at the start of a line opens a caret-anchored list. Reuse the `[[` suggestion list (`Notes/WikilinkSuggestionList.tsx`, caret placement from R2-LNK-03) rather than adding an editor framework. Version 1 inserts only Markdown that Preview already renders: headings 1–3, bulleted, numbered and checklist lists, quote, code block, table, divider, math block, link to note, attachment. Callouts wait for a renderer: Preview doesn't render `> [!note]`; only the list preview strips the marker (`utils/plain-text-preview.ts:38`). Every insert must round-trip through Rich mode (TASK-16452 converter). decision: none.

**RN-VIS-01. The editor reads as a form, not a page.** P2 · S/M · `[Observed live]` (computed styles, `out/r3-04-excerpt.json`)
On a white card (`#fff`), the body textarea is filled `rgb(240,237,231)` with a border. The title input is the same colour at 65% opacity, also bordered, at **14 px / 400**, the same as body text. Tags and the toolbar are boxed the same way. The title input asks for `bg-transparent` (`Notes/NotesEditorPane.tsx:1182`), but antd's input style wins. RocketNotes's note mock (`reference/rn-section-03.png`) has a large serif title and body text straight on the page.
**Fix:** a borderless title at heading size; a body with no fill and no border (keep a visible focus indicator); a quieter toolbar. Check contrast against the existing AA tokens. decision: none (ADR-142's calm-writing goal).

**RN-WRI-02. The title appears twice.** P3 · S · `[Observed live]`
The header `<h2>` (`Notes/NotesEditorHeader.tsx:507-513`) repeats the Title field right below it, truncated at 1440 ("Meeting note 042: context memory …"). Do it together with RN-VIS-01: once the field looks like the page title, the header keeps only status and actions. decision: none.

**RN-WRI-03. Save and Save & new lead the header, though autosave always runs.** P3 · S · `[Observed live]` `[Verified in code]` `Notes/hooks/useNotesEditorState.tsx:2852-2867`, `Notes/notes-save-machine.ts:157-167`
They take the first two header slots (`NotesEditorHeader.tsx:600,626`). RocketNotes shows no save button.
**Fix:** the save status gets the prominence. A compact Save button stays visible at every width and can always be clicked; ⌘S stays. Save & new moves into ⋯ (the sidebar `+` already starts a note). decision: taken (section 8, item 4).

**RN-WRI-04. Chrome that doesn't earn its place.** P3 · S · `[Observed live]`
- "Generate title" sits next to every saved note's title (`NotesEditorPane.tsx:1187-1210`). Show it only when the title is empty.
- Tag chips in a note show library-wide counts ("finance-draft (20)"). That number belongs in the tag filter, not the note.
- At 390 px the keyboard-shortcuts icon takes a row of its own under the title (`r3-09-default-390.png`, the rest of R2-WRI-08).

### Navigation and finding

**RN-NAV-01. The note list gets about a quarter of the screen.** P1 · M · `[Observed live]` (`out/r3-03-detail.json`)
| Viewport | Results scroll area | Notes visible | Sidebar controls above it |
|---|---|---|---|
| 1440×900 | 257 px (29%), starting at y=550 | 6 | 15 |
| 1024×768 | 191 px (25%), starting at y=484 | 4–5 | 15 |

Above the list, top to bottom: header and `+`, search, Sort, VIEWS (Notes · Inbox · Trash and View), a helper line ("Showing notes in pages for faster loading."), SAVED FILTERS, FILTERS (Search tips, tag filter), "More filters below", then a results bar (Import, Sync folder, Export). Every row also carries a checkbox. At 1024 the "20 / page" select is clipped at the sidebar edge (`r3-12-default-1024.png`). RocketNotes's sidebar is navigation only; notes get the room.
**Fix:** one "Filter & sort" row that opens a popover, with chips for active filters; Import, Sync folder and Export move into the sidebar header's ⋯; drop the helper line; show row checkboxes only in a selection mode. Target: at least 12 notes visible at 1440×900. decision: none (a layout change inside ADR-142's four-concept model).

**RN-CMD-01. ⌘K on /notes opens on Avatar settings and agent commands.** P2 · S · `[Observed live]` (`r3-06-palette.png`) · `[Verified in code]`
`Common/CommandPalette.tsx:752-766` always puts "Avatar settings" first, followed by Agent Mode, Workspace Terminal, Agent Turn Changes and Subagent Fleet. "New note" is seventh. The placeholder reads "Search commands, settings, and prompts…" (`:1029`), so nothing says it searches notes. It does: "power transfer unit" found the excerpt note.
**Fix:** order the defaults by route (on /notes: New note, recent notes, Tasks, Graph). Placeholder: "Search notes, chats and commands…". decision: none.

**RN-HOME-01. Nothing helps you pick up where you left off.** P2 · M · `[Observed live]`
A cold /notes load shows a blank draft with focus on `<body>`. RocketNotes opens on **Today**: what to do, the last note, your sources. ADR-142 deliberately makes the blank draft the landing state, so it has to stay one keystroke from typing.
**Fix:** while the draft is empty, show a quiet block inside the canvas: continue the last edited note, tasks due today or overdue (Tasks already has due dates), and the last saved passage. It disappears at the first keystroke, so capture stays zero-click. decision: taken (section 8, item 1).

### Ask and study

**RN-ASK-01. "Chat about this note" hands off a truncated paste.** P2 · S (hand-off) / M (in place) · `[Verified in code]`
`Notes/NotesManagerPage.tsx:3101-3108` navigates to `/chat` with `prompt = "Let's discuss …" + content.slice(0, 1500)`. Anything past 1,500 characters is dropped, the answer has no citations, and nothing comes back into the note. It's also hidden under ⋯ → AI. RocketNotes: "ask questions answered only from your sources."
Knowledge QA can already scope to notes (`include_note_ids`, `Option/KnowledgeQA/KnowledgeQAProvider.tsx:416`), cites what it used, and saves back with provenance. But `/knowledge` reads only `thread` and `share` from the URL (`Option/KnowledgeQA/index.tsx:114-122`), so nothing can open it with a scope.
**Fix:** an **Ask** panel inside /notes, as a tab in the Inspector. It answers from this note (or from all notes), cites what it used, and offers "Insert answer with citations". "Chat about this note" opens that panel instead of leaving /notes. decision: taken (section 8, item 3).

**RN-TSK-01. In Preview, checklist boxes can't be ticked, and task metadata shows raw.** P3 · S · `[Observed live]` (`r3-16-preview-checklist.png`; 3 boxes, all disabled)
The working toggle is behind the "Tasks 1/3" chip. `@due(2026-12-10) @priority(high)` is printed as text. RocketNotes: "Tick it off in either place."
**Fix:** wire Preview checkboxes to the existing `toggleTaskCheckboxStatus` (`Notes/NotesEditorPane.tsx:281`), and render `@due` and `@priority` as small badges in Preview only. Storage stays the same. decision: none.

**RN-STU-01. A note doesn't show what was made from it.** P3 · S + backend · `[Backend-UI gap]`
Flashcards generated from a note record it as their source: `NotesManagerPage.tsx:3129-3132` sends `sourceType: "note"`, which the backend stores as `source_ref_type` / `source_ref_id` (`tldw_Server_API/app/api/v1/schemas/flashcards.py:378-379`). But `GET /flashcards` can't filter by source (`tldw_Server_API/app/api/v1/endpoints/flashcards.py:1312-1327`), so /notes can't say "12 cards · 3 due". RocketNotes shows "12 flashcards" and "Quiz 92%" on the note.
**Fix:** add `source_ref_type` and `source_ref_id` filters to the list route, and show the count on the Study button, linking to Review. decision: none.

### Mobile

**RN-MOB-01. On a phone, the Inspector opens under the editor and squeezes it.** P1 · S · `[Observed live]` (`out/r3-03-390.json`, `r3-10-note-390.png`) · Regressed (a side effect of R2-WRI-04)
`Notes/NotesEditorPane.tsx:623-624` opens the Inspector whenever the note has tasks, manual links or backlinks and no choice is stored. Below 1280 px (`xl:flex-row`, `:1066`) it stacks under the editor. On a checklist note at 390×844, the textarea's visible part was **128 px (15.2%)**, against **280 px (33.2%)** with the Inspector closed. The auto-open was designed for a side panel.
**Fix:** auto-open only when the Inspector can sit beside the editor. Below that width, show a compact "3 tasks · 2 links" chip that opens it. decision: none.

---

## 6. What not to copy

- **A block data model.** Keep Markdown as the stored format (ADR-031). Export, Sync folder and the graph depend on it. The `/` menu inserts Markdown.
- **A Today page that replaces the blank draft.** ADR-142 chose zero-click capture. RN-HOME-01 adds resume cues inside the draft instead.
- **Messages scoring, plan limits, team workspaces, public live links.** They belong to a different product, or to a hosted service rather than a self-hosted one.

---

## 7. Ranked plan

**Horizon 0 (S):** RN-MOB-01 → RN-CMD-01 → RN-SRC-03 → RN-TSK-01 → RN-VIS-01 + RN-WRI-02 → RN-WRI-03 → RN-WRI-04.
**Horizon 1 (M):** RN-SRC-01 (page address + linked citation) → RN-SRC-02 → RN-NAV-01 → RN-HOME-01 → RN-WRI-01 → RN-STU-01 (backend filter, then the chip) → RN-ASK-01 (Ask panel).
**Decisions:** all four taken on 2026-12-19 (section 8). RN-WRI-03 moves into Horizon 0.
**Later:** ⌘K over media pages (RocketNotes searches every page of your sources), and callouts in Preview plus the `/` menu.

---

## 8. Owner decisions (taken 2026-12-19)

1. **Resume cues in the empty draft** (RN-HOME-01): **yes.** Keep them quiet, and gone at the first keystroke.
2. **Where "Save to Notes" puts a passage** (RN-SRC-02): **keep making a new note each time**, with an option to choose an existing note instead. This replaces the recommendation, which was to default to the last note.
3. **Asking about notes** (RN-ASK-01): **an Ask panel inside /notes.** This replaces the recommendation, which was to hand off to Knowledge QA first.
4. **Save button** (RN-WRI-03): **yes, with one condition:** Save must not be lost. A visible Save button stays at every width and can always be clicked. The save status gets the prominence, and Save & new moves into ⋯.

---

## 9. Known gaps in verification

- RocketNotes was judged only from its homepage text and UI mock images. Its claims (30+ blocks, page-linked quotes, cited answers) were not tested.
- Document Workspace was not driven live (no ingested media). RN-SRC-01's live evidence is the stored note, created through the API with the payload from `TextSelectionPopover.tsx:224-234`.
- Knowledge QA "Save to notes" and the study generators need an LLM; RN-SRC-03, RN-ASK-01 and RN-STU-01 come from reading the code.
- In one run the header "Search commands" button did not open the palette within 30 s of page load. A later run opened it after a 10 s wait. The machine was heavily loaded, so this is not filed.
- Light theme only, Chromium only, dev build only, no axe pass.
