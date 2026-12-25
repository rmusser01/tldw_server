# /notes UX review, round 4: how /notes compares with AFFiNE

**Date:** 2026-12-23; live run of /notes added 2026-12-24
**Base:** the armed round-3 PR #5954 (`feat/notes-rocketnotes-remediation`, 3b3951bd59f), because that is what /notes becomes when the queue lands it. Line numbers are from that branch.
**Reference:** [AFFiNE](https://github.com/toeverything/AFFiNE), used live in its web app (`app.affine.pro`) in a local demo workspace, not signed in.
**Previous rounds:** [round 2](2026-12-11-notes-ux-review-round2.md) and round 3 (`2026-12-19-notes-ux-review-rocketnotes.md`, which arrives with #5954). This round does not re-audit them.
**Backlog:** TASK-17860

The owner asked which further improvements, UX enhancements and redesign would let /notes compare favourably with AFFiNE, counting the PRs that already exist. This report answers in two parts: what is already claimed by a merged PR, an open PR or an open issue (section 3), and what is not covered yet (section 6).

The findings were written from the branch's code and the round-3 acceptance run of 2026-12-21, then checked on a running /notes on 2026-12-24. The live run confirmed every finding it could test. Two further reviews the same day corrected several statements and withdrew one finding (AF-NAV-03, Timeline's description), because #5896 already fixes it. Each finding says what it rests on.

---

## 1. Scope and method

| Area | How | Limits |
|---|---|---|
| AFFiNE | Used the web app at a 1024 px wide viewport: the docs list, the editor, the `/` and `@` menus, the selection toolbar, Journals, quick search and the right panel. Font sizes and widths were read from computed styles. | A local workspace with two sample docs. AI needs a sign-in and was not run; one statement about it, in section 5, comes from its public source. The whiteboard (Edgeless) was not used. The desktop app, which adds tabs and split view, was not used. |
| /notes code | Read at 3b3951bd59f. | — |
| /notes on screen, 2026-12-24 | Seven Playwright tests on the frontend at 3b3951bd59f: Chromium, light theme, 1440×900 and 390×844, a copy of the round-2 test database (636 to 641 notes during the run). Covers Edit, Preview, Split, Rich, the `/` menu, a text selection, the list, pins, templates, Assist and Timeline. | The backend ran from cad4e76a081, an earlier commit on the same branch; the Notes endpoints and schemas are the same at both. |
| /notes on screen, 2026-12-21 | Screenshots from the round-3 acceptance run: Chromium, light theme, 1440×900. | Taken before the list-density change 22e09d039cd of the same day, so its list measurements are superseded. Used here only for the width of the `/` menu with the Inspector closed. |
| Assist | The two functions behind Summarize and Expand outline, copied from the branch and run on a 350-character sample note; then the menu, the dialog, Apply and Undo, clicked in the live run on the same note. | — |
| Counting what exists | 47 Notes PRs merged to dev since 2026-12-01, 22 open Notes PRs, TASK-16986, and the open issues #3131, #3116, #3130, #3114 and #3132. #3109, #3110 and #3127 were checked by their item lists only. | The descriptions of the open PRs were read; most of their diffs were not. |

Evidence tags: `[Live 12-24]` and `[Live 12-21]` (seen in that day's run), `[Verified in code]` (paths under `apps/packages/ui/src/components/` unless they start with `tldw_Server_API/`), `[Ran the code]`, `[AFFiNE live]`. The cited screenshots and measurements, the output of the Assist functions, and the Playwright specs of the live run (`specs-r4/`) are in `ux-audit/notes-affine/` (gitignored). AFFiNE screenshots are third-party and were not kept.

---

## 2. Executive summary

AFFiNE is a block editor with a whiteboard attached. /notes is a Markdown notebook tied to sources. They should not converge: /notes is already ahead on links back to sources, tasks across notes, the graph, study tools and open Markdown storage.

AFFiNE is nicer to write in for three reasons, and none of them needs its data model:

1. **It shows a page, not a form.** White surface, large title, one quiet row of properties, text in a 752 px column. /notes puts the title, the tags and the toolbar in three filled boxes and lets text run the width of the pane.
2. **It has one editor.** You type and see the result. /notes has Markdown or Rich, times Edit, Split or Preview, and Preview is styled differently from the editor.
3. **Its list is a view of its own.** Full width, grouped by day, with a Display menu and a card view. The /notes list is a 380 px column that shows about 12 rows at a time.

Most of AFFiNE's well-known features are already planned in #3131 (single block editor, folders, version history, focus mode, a centred column). This round adds 14 findings that none of the issues or PR descriptions it read covers.

**Top 5**

1. **AF-AI-01 (P1): Assist is labelled AI but runs fixed text rules, and Apply replaces the whole note.** "Summarize" is the first three sentences. "Expand outline" is a template with "Key point / Supporting detail / Next action" under up to three of the note's own lines.
2. **AF-VIS-01 (P2): the page still reads as a form.** Three filled boxes sit above the text, which starts 319 px down a 900 px screen.
3. **AF-VIS-02 (P2): Preview is a different page from the editor.** 14 px text in a filled, bordered box, against 16 px on white.
4. **AF-WRI-01 and AF-WRI-02 (P2): the `/` menu is a plain list and nothing appears on selected text.** AFFiNE's two menus are why it needs no fixed toolbar.
5. **AF-WRI-05 (P2): no daily note.** AFFiNE's Journals are one click; /notes has no dated note at all.

---

## 3. What is already claimed

Shipped or in the merge queue, so not raised here: round 2's remediation (#4728 and #5479, merged), round 3's (#5954, armed: the `/` menu, Ask with citations, ⌘K that leads with New note, the larger title, resume cues), and #5824 (armed: Rich mode keeps tables and code).

Planned but not built is listed below and not filed again. Where a plan's premise looks wrong, the last column says so.

| AFFiNE has | Claimed by | State on 2026-12-23 |
|---|---|---|
| One live editor with Markdown shortcuts and a `/` menu that includes Table | #3131 S5; ADR-142 keeps TipTap for Horizon 2 | No PR. See decision 1 in section 9. |
| Centred text column, focus mode, outline beside the text, remembered pane widths | #3131 N20; #3114 NO-03 (column); #5912, #5913 (outline) | Outline PRs open. Column and focus mode have no PR. At 1440 the text column is about 890 px wide and grows with the window `[Live 12-24]`; AFFiNE caps it at 752 px. |
| Folders with drag and drop | #3131 N18; #3116 NL-10 | No PR. The server already has folders with a parent (`tldw_Server_API/app/api/v1/endpoints/notes.py:3409`, `schemas/notes_schemas.py:296`); /notes shows none. |
| Favourites that follow you between devices | #3116 NL-10 ("pins are per-device") | No PR. The server has `/{note_id}/pin` and `pinned_first` (`notes.py:8331`, `:3125`); the page keeps pins in a client setting (`Notes/hooks/useNotesEditorState.tsx:462`, `:2822`) and only reorders the loaded page (`Notes/NotesManagerPage.tsx:558`). Starring a note sent no request `[Live 12-24]`. |
| Version history | #3131 N15 | No PR. The issue says "the server already versions notes", but `notes.py` has no route that serves earlier text. With Sync v2 active, the Sync log keeps a note's earlier revisions (ADR-142's amendment). The work needs a route first, and an answer for users without Sync. |
| Unlinked mentions, click-to-create links, backlinks with context | #3131 N19 | Click-to-create has shipped (NE-02). Unlinked mentions and backlink snippets have no PR. |
| Row menu | #3131 Q8; #5911 (copy wikilink) | Partly in an open PR. |
| A list that scales | #3131 N16; #5909, #5896 | PRs open. #5896 also corrects Timeline's description, which says "by the day" while the view groups by month. Timeline groups only the 20 notes on the current page `[Live 12-24]` (`r4-probe-timeline.json`), so a month can split across pages; N16's true totals cover that. |
| Compact or comfortable rows | #3132 S6; #3116 NL-04; #3114 NO-03 | #5893 is open, with a list-density trial that is off by default. |
| Cards that use the main pane | #3116 NL-10, for the Collection view | No PR. AF-NAV-02 extends it to all notes. |
| A graph that scales | #3131 N29; #5897, #5899, #5901, #5903, #5907 | PRs open. |
| Search syntax and saved smart views | #3131 N17 | No PR. |
| Notes in YAML, JSON or JSONL | #3226 (draft; ADR-287) | Adds a Language select above the toolbar on every note, and a Monaco source editor for those formats. If it lands, AF-VIS-01 has another row to deal with and AF-VIS-03 a third switch, and decisions 1 and 3 have to allow for notes that are not Markdown. |
| Phone layout | #3114 NO-03; #3131 N20 (one "Aa" button for the toolbar) | No PR. At 390×844 the first line of text is 438 px down, 52% of the screen (`r4-phone.json`) `[Live 12-24]`. TASK-16986 (UAT F3) covers only the case with the Ask panel open. |
| First-run checklist | #3130 Q11 | No PR. AFFiNE seeds a "Getting Started" doc whose checklist teaches the editor by use; that fits Q11. |

---

## 4. Pattern by pattern

| AFFiNE `[AFFiNE live]` | /notes on the #5954 branch | Verdict |
|---|---|---|
| **Page:** white surface; "Add icon"; large bold title; an "Info" row (Tags, Created, Updated, more); body 16 px / 24 px Inter in a 752 px column | Title, tags and toolbar in filled boxes; no created date in the editor; text spans the pane | Gap (AF-VIS-01); column claimed by N20 |
| **One editing surface** | Markdown `<textarea>` or a `contentEditable` Rich mode, plus Edit / Split / Preview | Gap (AF-VIS-02, AF-VIS-03); the editor itself is claimed by S5 |
| **`/` menu:** about 50 entries in 11 groups (Basic, AI, List, Align, Style, Page, Content & Media, Edgeless Element, Date, Database, Actions), each with an icon and a hint, plus a preview on hover | 10 entries, text only, Markdown mode only | Gap (AF-WRI-01) |
| **Toolbar on selected text:** Ask AI, text type, align, bold, code, equation, italic, link, strike, underline, highlight, turn into a linked doc | Nothing appears; only the fixed toolbar | Gap (AF-WRI-02) |
| **`@` menu:** link a doc, insert today or a picked date, create a new doc | `[[` suggests notes and can create one | Parity for links; no dates (AF-WRI-05) |
| **Journals:** a week strip, one page per day, "Create Daily Journal" | None | Gap (AF-WRI-05) |
| **Templates:** a sidebar entry; any doc can be a template | Four fixed templates under ⋯ > From Template | Gap (AF-WRI-06) |
| **All docs:** full width; list, grid and masonry views; rows grouped "Today · 1"; a Display menu (grouping, ordering, which properties show) | 380 px column, 20 per page, flat | Gap (AF-NAV-01, AF-NAV-02); scale, density and a main-pane Collection are claimed |
| **Sidebar:** Search, All docs, Journals, AI; Favorites; Organize (folders); Tags; Collections; Trash, Import, Template | Search, Notes / Inbox / Trash, a View menu, a Filter & sort panel, Recent notes | Folders and synced favourites claimed (N18, NL-10) |
| **Links:** backlinks in a "Bi-Directional Links" section at the foot of the doc | Backlinks in the Inspector, which opens by itself on a wide screen when the note has links; a link cannot be previewed | Partial gap (AF-LNK-01) |
| **Quick search:** "Search docs or paste link", recent docs first | ⌘K finds note text | Parity |
| **AI:** chat panel; actions on a selection (fix spelling, fix grammar, continue writing, summarize) | Ask panel with citations (round 3); Assist menu | Ask not compared, because AFFiNE's AI was not run; Assist is a gap (AF-AI-01) |
| **Whiteboard**, database blocks (table, kanban, calendar), sharing | None; Tasks is a flat list | Not adopted (section 7), except AF-TSK-01 |
| **History:** "View history version" in the doc menu | None | Claimed (N15) |

---

## 5. Strengths worth protecting

1. **Sources.** Quotes link back to their page, Knowledge QA notes keep provenance, and Ask answers cite what they used (round 3). AFFiNE's AI can also cite docs, files and web pages (seen in its source, not run). A link from a quote back to its PDF or EPUB page was not seen there.
2. **Markdown you own.** Notes are Markdown, with export, import and Sync folder. AFFiNE stores blocks and exports on request.
3. **Tasks across notes**, with due dates and priority.
4. **Linking:** `[[wikilinks]]` with suggestions, backlinks and the graph.
5. **Honest saving:** autosave, an offline queue and a plain-language conflict bar.
6. **Study tools:** flashcards, quizzes and Notes Studio from a note.

Nothing in section 6 should cost any of these. In particular, every change to writing must keep Markdown as the stored format (ADR-031).

---

## 6. Findings

Severity follows rounds 2 and 3: P0 blocks a task or loses data · P1 major friction · P2 minor friction · P3 polish. Effort: S ≤ 1 day, M a few days, L more.

### Trust

**AF-AI-01. Assist is labelled AI but runs fixed text rules, and Apply replaces the whole note.** P1 · M · `[Live 12-24]` `[Verified in code]` `[Ran the code]` (`r4-10b-summarize-confirm-1440.png`, `r4-assist.json`)
The toolbar's Assist menu offers Summarize, Expand outline and Suggest tags (`Notes/NotesEditorPane.tsx:664-666`). Its region is named "Note formatting and AI assist" (`:1603`) and its undo button "Undo AI change" (`:1593`). After Apply the footer reads "Latest AI assist" (`Notes/hooks/useNotesEditorState.tsx:3415`), and Undo confirms with "Reverted AI change." (`:2795`).
- Summarize returns the note's first three sentences (`Notes/notes-manager-utils.ts:2226-2238`). On the sample it returned 166 characters, and its first bullet kept the heading mark: `- # Gear retraction review First sentence about the hydraulic pumps.`
- Expand outline takes up to three of the note's own lines as headings and puts "Key point / Supporting detail / Next action" under each (`:2240-2259`). On the sample, a whole paragraph became one heading, and the question under "Open questions" was dropped.
- Neither calls a model; the text is built in the browser (`Notes/hooks/useNotesEditorState.tsx:2710-2713`). In the live run, no request went to the server between choosing Summarize and the replaced note.
- A dialog shows the text under "Apply generated summary?" (`:2723-2731`). Apply replaces the whole note with it (`:2750`). "Undo AI change" is offered for 30 seconds (`:2749`). In the live run Undo brought the text back, minus its final newline, because it restores a trimmed copy (`:2681`). Left alone, autosave had stored the outline over the note on the server within about 20 seconds, and there is no version history to go back to.

The dialog does show the text before it is applied, but it never says that the text will replace the note, and it runs the bullets together into one paragraph. A long note still becomes three sentences or a 13-line template, under an AI label, in a product that has real models connected. AFFiNE lists its AI actions on the selection (they were not run).
**Fix:** send both actions to a model through the server, as Generate title already can (`useNotesEditorState.tsx:2571-2598` picks between heuristic and LLM strategies). Work on the selection when there is one. Show the result with **Insert below**, **Replace selection** and **Discard**; never replace a whole note by default. Until that ships, drop the AI wording and rename the two actions for what they do. decision: section 9, item 2.

### Look

**AF-VIS-01. The page still reads as a form.** P2 · S/M · `[Live 12-24]` (`r4-01-edit-1440.png`, `r4-desktop.json`)
Round 3 (RN-VIS-01) enlarged the title and took the fill off the body. Three filled boxes remain above the text: the title band (46 px), the tags field (32 px) and the toolbar (52 px), 154 px from top to bottom. With the header row they push the first line of text to 319 px on a 900 px screen. Below the text, a format hint (which #5895 turns into a help button) and a word count add two more lines. The note's created date is shown nowhere in the editor `[Verified in code]` (no `created_at` in `Notes/NotesEditorPane.tsx`, `NotesEditorHeader.tsx` or `NotesInspectorRail.tsx`).
AFFiNE: the title sits on the page, with one "Info" row under it for tags and dates.
**Fix:** no fill behind the title, the tags or the toolbar. One quiet row under the title: tags, then created and edited dates, then the word count (which leaves the footer). Keep a visible focus ring. decision: none (ADR-142's calm-writing goal).

**AF-VIS-02. Preview is a different page from the editor.** P2 · S · `[Live 12-24]` `[Verified in code]` (`r4-02-preview-1440.png`, `r4-03-split-1440.png`)
The editor is 16 px / 28 px on the white card (`Notes/NotesEditorPane.tsx:1888`). Preview is `prose-sm` (14 px) in a filled, bordered, padded box (`:980`, `:985-987`), with no cap on line length (`Common/MarkdownPreview.tsx:43`). Switching from Edit to Preview changes the text size and the background at once, so Preview reads as an export rather than as the note. A `#` heading in Preview is 31.5 px, larger than the note's own 24 px title. In Split at 1440 with the Inspector open, each side is 272 px wide, about 35 characters a line.
**Fix:** render Preview on the same surface, at the same size and in the same column as the editor. In Split, the divider alone separates the two. decision: none.

**AF-VIS-03. Two mode switches before you write.** P2 · S · `[Live 12-24]` `[Verified in code]`
Markdown / Rich is in the toolbar; Edit / Split / Preview is in the header (`r4-01-edit-1440.png`). Rich also refuses a note it cannot save back faithfully (`Notes/NotesManagerPage.tsx:2757`), so which states exist depends on the note. On this branch that means any note with a table, a code fence or a hard line break; #5824 narrows it. The reason is given in a toast that is gone within six seconds, and the switch simply stays on Markdown (`r4-probe-rich.json`). When Rich does open, it is a third look for the same note, with about 100 px from a heading to the paragraph under it, and nearly as much to the list after that (`r4-31-rich-plain-1440.png`). AFFiNE asks for no choice at all. The single editor is claimed by #3131 S5; this finding is the interim.
**Fix:** one switch, **Write · Read**. Write stays the Markdown editor for now; Rich and Split move into ⋯, and the last choice is remembered. Making Rich the default waits for decision 1 and for a `/` menu in Rich (AF-WRI-01). If #3226 lands, its Language select belongs in ⋯ too. decision: section 9, item 3.

### Writing

**AF-WRI-01. The `/` menu is a plain list as wide as the editor.** P2 · S/M · `[Live 12-24]` `[Live 12-21]` `[Verified in code]` (`r4-04-slash-1440.png`, `final-05-slash-menu-1440.png`)
Round 3 added it with ten commands (`Notes/slash-commands.ts:4-15`). It opens as a text-only list as wide as the text, about 870 px at 1440 and 530 px with the Inspector open, with no icons, groups or hints. It is 224 px high, which cuts off the tenth command. It works only when `/` starts a line (`:23`) and only in Markdown mode, because it is bound to the textarea's key handler (`Notes/NotesManagerPage.tsx:2821-2828`); in Rich, typing `/` just types a slash. AFFiNE's menu is a compact card at the caret with icons, group headings, a one-line hint per entry and a preview on hover.
**Fix:** a caret-anchored card about 280 px wide, with an icon and a hint per command and group headings. Add table, math block and attachment, which RN-WRI-01 listed for version 1 and which did not ship; then callout and today's date. Add the commands only tldw can offer: quote from a source, task with a due date, flashcard from this line, insert a template. Make it work in Rich mode. decision: none.

**AF-WRI-02. Nothing appears on selected text.** P2 · M · `[Live 12-24]` `[Verified in code]` (`r4-05-selection-1440.png`)
Selecting text opens no toolbar, menu or popover. The fixed toolbar and Notes Studio do act on a selection (`Notes/NotesManagerPage.tsx:2171`, `:2957`), but only once you go to them. AFFiNE shows a floating toolbar on the selection, which is why its page needs no fixed one.
**Fix:** a small floating toolbar on a selection: bold, italic, code, link, heading, list, and "Ask about this" (the round-3 Ask panel, scoped to the selection; #3127 S4 plans a similar "Ask about selection" that sends it to the chat composer). Once it exists, hide the fixed toolbar by default behind a toggle; that returns a row to the text (AF-VIS-01). The Markdown / Rich switch, Attach and Assist live in that toolbar and need another home first. decision: section 9, item 6, for hiding the toolbar; none for the floating one.

**AF-WRI-03. Typing comforts are missing.** P3 · S each · `[Verified in code]`
Enter continues a list (`Notes/hooks/useNotesWikilinks.tsx:414`). Missing:
- Tab and Shift+Tab do not indent a list item; Tab is handled only while a suggestion list is open (`useNotesWikilinks.tsx:441`).
- Pasting a URL over selected text does not make a link, and pasting web content keeps no formatting. Markdown paste handles images only (`Notes/NotesManagerPage.tsx:2730`); Rich paste inserts plain text (`:2839`). `turndown` is already a dependency.
- Image files cannot be dropped onto the editor; paste works (no drop handler in `NotesManagerPage.tsx` or `NotesEditorPane.tsx`).

**Fix:** add the three. decision: none.

**AF-WRI-04. Preview does not render blocks people expect.** P2 · S/M · `[Live 12-24]` `[Verified in code]` (`r4-35-preview-blocks-1440.png`)
The Notes preview renders GitHub Markdown and math and nothing more (`Common/Markdown.tsx:59`, `:81`). So a `mermaid` fence is shown as code, `> [!note]` as an italic quote that starts with "[!note]", `==text==` as typed, and `<details>` as its raw tags. The shared renderer can draw Mermaid diagrams, but the option is off by default (`Common/Markdown.tsx:226`) and the Notes preview does not turn it on (`Common/MarkdownPreview.tsx:36-44`). Round 3 deferred callouts to "Later" without a task.
**Fix:** turn Mermaid on for the Notes preview. Render `> [!note]` callouts, and add Callout to the `/` menu once it renders. Treat `==highlight==` and `<details>` as optional. decision: none.

**AF-WRI-05. There is no daily note.** P2 · M · `[Verified in code]`
Nothing in `Notes/` creates or finds a note by date. AFFiNE's Journals open on today with a week strip, and `@` inserts today or a picked date.
**Fix:** a **Today** action in the sidebar header and the command palette. It opens the note titled with today's date, or creates it from a template with the tag `journal`. No backend change: the title and the tag are the convention. Add "Today's date" to the `/` menu. A week strip to move between days can follow. decision: section 9, item 4.

**AF-WRI-06. Templates are four fixed ones, in the ⋯ menu.** P3 · S/M · `[Live 12-24]` `[Verified in code]` (`r4-probe-blocks.json`)
Meeting Notes, Research Brief, Literature Review and Experiment Log are hard-coded (`Notes/notes-manager-utils.ts:1321-1382`) and offered under ⋯ > From Template (`Notes/NotesEditorHeader.tsx:276-286`). A user cannot save one.
**Fix:** any note tagged `template` is a template; "Save as template" adds the tag. Offer templates in the blank draft, next to the round-3 resume cues, and in the `/` menu. decision: none.

### Finding and organising

**AF-NAV-01. The list is flat and its titles are cut.** P2 · M · `[Live 12-24]` `[Verified in code]` (`r4-01-edit-1440.png`, `r4-desktop.json`)
At 1440×900 the list is a column 380 px wide with about 12 full rows, 20 to a page ("Showing 1-20 of 636"). Titles get 151 to 182 px, about 22 characters; 13 of the 20 on the first page were cut. Rows are not grouped by day, and nothing controls which fields show. AFFiNE groups rows under "Today", "Yesterday" and so on, and its Display menu sets grouping, ordering and visible properties.
Two related gaps are already claimed (section 3): row density, and remembering the width and open state of the panes. Today, collapsing the list is forgotten on reload (`Notes/NotesManagerPage.tsx:333`).
**Fix:** day headers in List (Today, Yesterday, Earlier this week, then months). A Display menu with toggles for the preview line, tags and date; the claimed density switch belongs there too. Two-line titles. Give each tag a stable colour from the design tokens so rows can be scanned. decision: none.

**AF-NAV-02. There is no full-width way to browse all notes.** P3 · M/L · `[Live 12-24]` `[Verified in code]`
Browsing several hundred notes happens in the 380 px column beside an editor that is not being used. The Collection view has cards, but they sit one to a row in the same column (`Notes/NotesSidebar.tsx:1354`). #3116 NL-10 already asks for Collection in the main pane; this finding extends that to every note.
**Fix:** a Library view that uses the whole content area: cards with a title, a few lines of preview, tags and date, or the list at full width. Build it together with NL-10's Collection. Opening a note returns to the two-pane layout. The blank draft stays the landing state (ADR-142). decision: section 9, item 5.

**AF-LNK-01. A linked note cannot be looked at without leaving the note.** P3 · S/M · `[Verified in code]`, brackets `[Live 12-24]`
Clicking a wikilink in Preview replaces the open note (`Notes/NotesManagerPage.tsx:2943`), and nothing previews a linked note on hover (no hover handler or popover in `Notes/NotesEditorPane.tsx`). The link text keeps its `[[ ]]` brackets in Preview. Backlinks are in the Inspector. It opens by itself when the note has links, but only at 1280 px and wider, and only until the user has closed it once (`NotesEditorPane.tsx:637-651`). After that, nothing on the page says the note is linked from elsewhere. AFFiNE ends every doc with its backlinks.
**Fix:** a hover card on a wikilink with the note's title and first lines (the Graph already has a note preview to reuse, `Notes/NotesGraphNotePreview.tsx`). In the property row from AF-VIS-01, a count ("3 backlinks") that opens the Inspector's Links tab at any width. Drop the brackets from the link text in Preview. decision: none.

**AF-TSK-01. Tasks is one flat list.** P3 · M · `[Verified in code]`
`Notes/NotesTasksWorkspace.tsx` lists tasks with a status filter and a link filter (`:47-48`). Nothing in `Notes/` uses a board. AFFiNE shows the same kind of data as a board. The app already has a `/kanban` page.
**Fix:** a board for Tasks grouped by due date (Overdue, Today, This week, Later, No date), reusing the `/kanban` board if it fits. decision: none.

---

## 7. What not to copy

- **The block data model.** Markdown stays the stored format (ADR-031). Export, Sync folder and the graph depend on it.
- **The whiteboard.** It is AFFiNE's signature and a product of its own. Diagrams in Preview (AF-WRI-04) and Notes Studio cover the need inside a note.
- **Database blocks.** `/data-tables` and `/kanban` already exist as pages. Only the Tasks board (AF-TSK-01) is worth bringing into /notes.
- **Sharing, publishing and workspaces.** They belong to a hosted, multi-user product.
- **A page that replaces the blank draft.** ADR-142 chose zero-click capture; the Library view (AF-NAV-02) is a view you go to, not the landing state.

---

## 8. Ranked plan

**Horizon 0 (S, mostly no decision needed):** AF-AI-01 wording (drop the AI label today) → AF-VIS-02 → AF-VIS-01 → AF-WRI-04 (Mermaid switch) → AF-WRI-03 → AF-VIS-03 once decision 3 is taken.
**Horizon 1 (M):** AF-AI-01 (model-backed, on the selection) once decision 2 is taken → AF-WRI-01 → AF-WRI-02 → AF-WRI-05 once decision 4 is taken → AF-NAV-01 → AF-LNK-01 → AF-WRI-06.
**Horizon 2 (M/L):** AF-NAV-02 once decision 5 is taken → AF-TSK-01 → callouts in Preview and the `/` menu.
**Claimed work worth pulling forward** (section 3): the centred column from N20, which is a small change with a large effect on how the page looks; server-side pins from NL-10, where the backend is already done.

---

## 9. Decisions for the owner

1. **The editor (#3131 S5, ADR-142 consequence 4).** This is the main gap with AFFiNE and it is already planned, so this round does not file it. It needs a decision before work starts, and an ADR. #3226 would add a third editor (Monaco) for YAML, JSON and JSONL notes, so settle the two together:
   - **TipTap in the Rich slot (recommended).** The TipTap 3 core is already installed (`apps/packages/ui/package.json`, used by the Writing Playground). It would replace the `contentEditable` and `document.execCommand` bridge (`Notes/NotesManagerPage.tsx:2196-2200`) and keep the existing rule that a note Rich cannot round-trip opens in Markdown (`:2757`). Tables, block handles, the `/` menu and a Markdown converter need more packages or our own code. ADR-142 requires lossless round-trip proofs before any adoption, so that proof, run on the lived-in notes, is the first step.
   - **CodeMirror with live preview.** The Markdown text stays the document, so there is no round-trip risk. It is a new dependency and gives no block handles.
   - **Keep both modes and polish around them.** Cheapest. It will not feel like AFFiNE.
2. **Assist (AF-AI-01).** Wire Summarize and Expand outline to a model, or remove them until they are. Recommended: wire them, and drop the AI wording in the meantime.
3. **One mode switch (AF-VIS-03).** May Rich and Split move under ⋯, with today's Markdown editor as Write? Recommended: yes. This does not change the default editor; that is part of decision 1. If #3226 lands, the same question covers its Language select.
4. **Daily note (AF-WRI-05).** Yes or no, and the title convention. Recommended: yes, titled with the ISO date and tagged `journal`.
5. **Library view (AF-NAV-02).** A full-width browse view changes the two-pane layout while browsing. Recommended: yes, as a view, never as the landing state.
6. **The fixed toolbar (AF-WRI-02).** Hide it by default once a toolbar appears on selected text? Recommended: yes, behind a toggle, after the mode switch, Attach and Assist have another home.

---

## 10. Known gaps in verification

- **The live run came a day after the findings.** The first attempt on 2026-12-23 failed: the review machine was overloaded and the frontend dev build did not complete. The run on 2026-12-24 completed, seven of seven tests. The specs (`r4.spec.ts` and `r4-probe.spec.ts`) record measurements and assert nothing, so a pass means only that the run finished; the findings were checked by reading those records and the screenshots.
- These rest on code alone: the typing comforts (AF-WRI-03), the missing daily note (AF-WRI-05), the hover preview and backlinks (AF-LNK-01, except the brackets), the Tasks view (AF-TSK-01), and the collapsed list being forgotten on reload (part of AF-NAV-01). Most are absences, which code shows better than a screenshot does.
- The Collection view was not opened in the live run; what AF-NAV-02 says about it comes from code.
- The run used a development build and test data with machine-made titles. The number of titles cut in the list depends on that data.
- AFFiNE was used in a local demo workspace with two sample docs, at one viewport width. Its AI, whiteboard, desktop tabs and split view were not used.
- #5824 (Rich round-trip for tables and code) is not in the branch that was read. It changes which notes Rich can open, not how the page looks.
- The descriptions of the open Notes PRs were read, but most of their diffs were not. One of them may still cover part of a finding here; check before starting one.
- Dark theme, 1024 px wide, other browsers, axe and screen readers were not part of this round.
