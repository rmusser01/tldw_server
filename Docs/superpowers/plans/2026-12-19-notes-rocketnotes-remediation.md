# /notes RocketNotes Remediation Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Fix the 14 RN-* findings of the round-3 /notes review: a calmer editor, excerpts that link back to their page, a note list with room, resume cues, a slash menu, an Ask panel and a flashcard count, as decided by the owner on 2026-12-19.

**Architecture:** Frontend changes in the shared UI package, plus one additive backend filter (flashcards by source). Reuse what exists: `WikilinkSuggestionList` for the slash menu, `MenuButton` for sidebar actions, `searchNotesByTitle` for the note picker, `buildRagSearchRequest` + `tldwClient.ragSearch` for Ask, the `["notes-global-tasks", …]` query for due tasks, `buildMediaPermalinkSearch` for media links. One new Document Workspace store field (`pendingJump`) carries a page or CFI deep link past document load and saved reading progress. Markdown stays the stored format.

**Tech Stack:** Next.js 16 + React, antd 6.2.1, Tailwind, React Query, Vitest + jsdom + Testing Library, Playwright 1.65.1 (live checks); FastAPI + SQLite/PostgreSQL + pytest (flashcards filter).

**Spec:** `Docs/Design/2026-12-19-notes-ux-review-rocketnotes.md` (findings RN-*, section 8 owner decisions).

## Global Constraints

- Owner decisions, verbatim (2026-12-19): resume cues in the empty draft: "yes". Save to Notes: "keep making a new note each time, option to select an existing one". Ask: "ask panel inside /notes". Save button: "yes, but it shouldn't be lost, so a user can always click 'Save'".
- ADR-142: a blank draft opens ready to type with focus in the body; zero clicks to capture. Blank drafts keep hiding `Save & new`, `Create study pack`, `AI Assist`, `Generate title`, `Connections` and `Export`. Keep existing test ids and accessibility contracts.
- ADR-031: Markdown is the stored format. Nothing in this plan writes Markdown through the Rich (contentEditable) editor except the existing attachment-insert path; the slash menu is Markdown mode only.
- The Inspector sits beside the body only at ≥1280 px (`xl:flex-row`, `NotesEditorPane.tsx:1066`). Below that it stacks under the editor.
- List density target: at least 12 notes fully visible at 1440×900 with the filter panel closed.
- Copy: sentence case, no emoji, the exact strings given in each task. New strings go through `t('<namespace>:<key>', { defaultValue })`, like their neighbours. When you change an existing key's default text, also change it in `assets/locale/en/<ns>.json` and `public/_locales/en/<ns>.json`.
- Backlog first (AGENTS.md): before a stage's first edit, create its task: `PYTHONPATH=tools/backlog-py/src /Users/macbook-dev/Documents/GitHub/tldw_server2/.venv/bin/python -m backlog_py --cwd . task create "<title>" ...`. Never use the Node `backlog` CLI. End every commit subject with `(TASK-<id>)`. ADR required: no. The resume block keeps ADR-142's zero-click draft, the Ask tab extends the Inspector that ADR-142 defines, and the API and URL changes are additive.
- Commands:
  - Vitest, from `apps/packages/ui`: `node_modules/.bin/vitest run <files> --no-file-parallelism`. Check that the reported file count matches what you passed.
  - pytest, from the repo root: `.venv/bin/python -m pytest <path> -v`. System `python3` is 3.14 and too new.
  - Type check: `NODE_OPTIONS=--max-old-space-size=12288 npx tsc --noEmit -p .` in `apps/packages/ui`. It must add no errors in touched files.
  - If `bun install` was needed, `git restore apps/bun.lock apps/packages/ui/node_modules` before committing.
- Viewport in tests: call `setTestViewportWidth(n)` from `test-utils/viewportWidth.ts` at describe level. jsdom defaults to 1024.
- Never commit `ux-audit/` or the RocketNotes reference screenshots.

## Review Focus

1. **A deep-linked page losing to saved reading progress or to the document's own load.** Opening `?open=12&page=142` must land on page 142 even when the server has page 5 saved. Test: Task 7, step 1(c).
2. **A Preview checkbox flipping the wrong line.** This can happen when a wikilink, LaTeX, or a fenced block containing `- [ ]` sits above the task. Only the clicked task's own line may change. Test: Task 3, step 1(b).
3. **Adding an excerpt to a note that changed since it was read.** A version conflict must never drop the newer text. Test: Task 8, step 1(a).
4. **Characters that break the citation.** Document titles with `[ ] * _` and EPUB CFIs with `( ) ! ,` must still give a working link that decodes back to the same location. Test: Task 7, step 1(a–b).
5. **Save unreachable after the header change.** On a clean, saved note, Save must stay visible at every width and stay clickable. Test: Task 5, step 1.

## Delivery

- Work in a fresh worktree from current `origin/dev` (superpowers:using-git-worktrees), not the review worktree, which is behind `dev`.
  - Commit 0 is the review report, this plan, and TASK-16920 marked Done.
  - Then one commit per task.
  - One PR against `dev`, per the owner's standing preference for one PR over many.
- These open PRs touch the same files. Let each land first or rebase after it, and never push to them:
  - #5912, #5895, #5896, #5824 and #5893 are armed. They touch NotesEditorPane, NotesManagerPage, NotesMarkdownHelp, NotesSidebar, NotesViewControls, the graph files, notes-manager-utils and CommandPalette.
  - #5909 and #5911 touch NotesListPanel and wikilinks.
  - #5913 touches NotesManagerPage and notes-manager-utils.
  - #5844 touches `endpoints/flashcards.py`.
  - The graph PRs are #5897–#5907.
  - Before each stage, run `gh pr list --state open --json number,files` and look for overlap.
- The PR body needs Runtime Verification Evidence (Task 16) and a **human-written** Change summary (AGENTS.md). Ask the owner for the summary. Do not arm the PR until they have written it.

## File map

Paths start at `apps/packages/ui/src/` unless they begin with `tldw_Server_API/` or `Docs/`.

| File | Change |
|---|---|
| `components/Notes/NotesEditorPane.tsx` | Inspector default (T1), Preview task toggle (T3), title/tag/shortcut chrome (T4), writing surface (T6), resume block slot (T12), slash list (T13), Ask tab (T14) |
| `components/Notes/NotesEditorHeader.tsx` | Save & new into ⋯ (T5), sr-only heading (T6), Ask item (T14), flashcard count (T15) |
| `components/Notes/NotesManagerPage.tsx` | In-app Preview links (T7), recent notes prop (T12), key-handler composition (T13), Ask wiring (T14) |
| `components/Notes/NotesSidebar.tsx`, `NotesListPanel.tsx`, `NotesViewControls.tsx` | Sidebar density (T10–T11) |
| `components/Notes/task-markdown.ts` | `formatTaskTokensForPreview` (T3) |
| `components/Common/Markdown.tsx`, `MarkdownPreview.tsx`; new `components/Common/rehype-task-source-lines.ts` | Opt-in interactive task checkboxes (T3) |
| `components/Common/CommandPalette.tsx` | Route-aware first command, placeholder (T2) |
| `routes/route-paths.ts` | `buildDocumentWorkspacePath` (T7) |
| `store/document-workspace.ts`, `components/DocumentWorkspace/types.ts`, `DocumentWorkspacePage.tsx`, `hooks/document-workspace/useReadingProgress.ts` | Page/CFI deep link (T7) |
| new `components/DocumentWorkspace/DocumentViewer/excerpt-markdown.ts`, new `AddToNoteModal.tsx`, `TextSelectionPopover.tsx` | Linked citation, add to existing note (T7–T8) |
| `services/notes-workspace.ts` | `appendToNote` (T8) |
| `components/Notes/KnowledgeNoteHistory.tsx` | Page and Open source (T9) |
| new `components/Notes/NotesResumeBlock.tsx` | Resume cues (T12) |
| new `components/Notes/slash-commands.ts`, new `components/Notes/hooks/useNotesSlashMenu.tsx`, `WikilinkSuggestionList.tsx` | Slash menu (T13) |
| new `components/Option/KnowledgeQA/rag-response.ts`, new `services/notes-ask.ts`, new `components/Notes/NotesAskPanel.tsx`, `NotesInspectorRail.tsx` | Ask tab (T14) |
| `tldw_Server_API/app/core/DB_Management/chacha/flashcard_store.py`, `tldw_Server_API/app/api/v1/endpoints/flashcards.py`, `services/flashcards.ts` | Source filter (T15) |

---

## Stage 1: Calm editor chrome

Backlog title: "Calm the /notes editor chrome (RocketNotes round 3, stage 1)".

### Task 1: The Inspector auto-opens only beside the body (RN-MOB-01)

**Files:**
- Modify: `components/Notes/NotesEditorPane.tsx:615-632`
- Modify, only if it fails: `components/Notes/__tests__/notes-backlink.xp14-raw-ids.test.tsx`. Its `vi.mock("@/hooks/useMediaQuery")` lacks `importOriginal`; the other 10 mocks already spread the original.
- Test: `components/Notes/__tests__/NotesManagerPage.stage28.note-address.test.tsx` (next to the R2-WRI-04 case at :584)

**Interfaces:**
- Consumes: `useMediaQuery(query: string): boolean` from `@/hooks/useMediaQuery`.
- Produces: nothing new.

- [ ] **Step 1: Write the failing tests.** In two describe blocks (1440 and 1024), seed the note with one open task. Use the request mock stage28 already has, on the path `listNoteTasks` in `services/notes-tasks.ts` calls.

```ts
describe("Inspector auto-open at 1440 (RN-MOB-01)", () => {
  setTestViewportWidth(1440)
  it("opens beside the body for a note with tasks", async () => {
    renderNotesRoute(["/notes?note=11"])
    expect(await screen.findByTestId("notes-inspector-rail")).toBeInTheDocument()
  })
})
describe("Inspector auto-open at 1024 (RN-MOB-01)", () => {
  setTestViewportWidth(1024)
  it("stays closed for a note with tasks until the user opens it", async () => {
    renderNotesRoute(["/notes?note=11"])
    await waitFor(() => expect(editor()).toHaveValue("Alpha body"))
    expect(screen.queryByTestId("notes-inspector-rail")).not.toBeInTheDocument()
    fireEvent.click(screen.getByRole("button", { name: "Toggle note inspector" }))
    expect(await screen.findByTestId("notes-inspector-rail")).toBeInTheDocument()
  })
})
```

- [ ] **Step 2: Run** `node_modules/.bin/vitest run src/components/Notes/__tests__/NotesManagerPage.stage28.note-address.test.tsx --no-file-parallelism`. Expected: the 1024 case FAILS, because the rail opens.
- [ ] **Step 3: Implement.** Add `const inspectorBesideBody = useMediaQuery('(min-width: 1280px)')`. The default becomes `inspectorChoice ?? (inspectorBesideBody && (noteTasks.length > 0 || noteRelations.manualLinks.length > 0 || noteRelations.backlinks.length > 0))`. A stored choice still wins at any width.
- [ ] **Step 4: Run** stage28, `NotesManagerPage.stage23.responsive-layout.test.tsx` and `notes-backlink.xp14-raw-ids.test.tsx`. Expected: PASS. If a test relied on auto-open at jsdom's 1024, give it `setTestViewportWidth(1440)`.
- [ ] **Step 5: Commit** `Open the notes Inspector automatically only where it sits beside the body (TASK-<id>)`.

### Task 2: ⌘K on /notes leads with New note (RN-CMD-01)

**Files:**
- Modify: `components/Common/CommandPalette.tsx:751-769` (the `allCommands` order) and `:1029` (placeholder)
- Modify: the `commandPalette.placeholder` key in `assets/locale/en/common.json` and `public/_locales/en/common.json`
- Test: `components/Common/__tests__/CommandPalette.route-targets.test.tsx`

**Interfaces:** none new. Use `const NOTES_ROUTE_LEAD_IDS = ["action-new-note"]` at module scope.

- [ ] **Step 1: Write the failing tests.** Add a local `renderPaletteAt(path)`. It renders `<MemoryRouter initialEntries={[path]}><CommandPalette /></MemoryRouter>` and dispatches `tldw:open-command-palette`, as `CommandPalette.xp06.content-search.test.tsx:179-186` does.

```ts
it("lists New note first on /notes", async () => {
  renderPaletteAt("/notes")
  const options = within(await screen.findByRole("dialog")).getAllByRole("option")
  expect(options[0]).toHaveAttribute("data-command-id", "action-new-note")
})
it("keeps the current first command elsewhere", async () => {
  renderPaletteAt("/chat")
  const options = within(await screen.findByRole("dialog")).getAllByRole("option")
  expect(options[0]).toHaveAttribute("data-command-id", "buddy-persona-management")
})
it("says it searches notes and chats", async () => {
  renderPaletteAt("/notes")
  expect(await screen.findByPlaceholderText("Search notes, chats and commands…")).toBeInTheDocument()
})
```

- [ ] **Step 2: Run** the file. Expected: the first and third tests FAIL.
- [ ] **Step 3: Implement.** When `location.pathname.startsWith("/notes")`, stable-partition `allCommands` so that ids in `NOTES_ROUTE_LEAD_IDS` come first; other routes are unchanged. Change the placeholder's default text and both en locale values to `Search notes, chats and commands…`.
- [ ] **Step 4: Run** the file plus `CommandPalette.xp06.content-search.test.tsx`. Expected: PASS.
- [ ] **Step 5: Commit** `Lead the command palette with New note on /notes and name what it searches (TASK-<id>)`.

Skipped: recent notes, Tasks and Graph entries in the palette. Typing already finds notes; add them if people ask.

### Task 3: Tick tasks in Preview, show task tokens as text (RN-TSK-01)

**Files:**
- Create: `components/Common/rehype-task-source-lines.ts`
- Modify: `components/Common/Markdown.tsx` (`MarkdownContent` at :213, `ReactMarkdown` at :461, `MARKDOWN_COMPONENTS` at :586) and `components/Common/MarkdownPreview.tsx`
- Modify: `components/Notes/task-markdown.ts`, and `components/Notes/NotesEditorPane.tsx:878-933` (preview surface)
- Test: `components/Common/__tests__/MarkdownPreview.test.tsx`, `components/Notes/__tests__/task-markdown.test.ts`, `components/Notes/__tests__/NotesManagerPage.stage7.wikilinks.test.tsx` (it already switches to Preview)

**Interfaces:**
- Produces:
  - `MarkdownPreviewProps.onTaskToggle?: (sourceLine: number, checked: boolean) => void`, threaded to `MarkdownContent` through `MarkdownRenderContext`.
  - `rehypeTaskSourceLines()`: a rehype plugin. For each `li.task-list-item` it sets `dataSourceLine = li.position.start.line` on its checkbox `input`.
  - `formatTaskTokensForPreview(markdown: string): string` in `task-markdown.ts`.
- Consumes: `parseChecklistItems`, `getNextTaskStatus` (`task-markdown.ts`), `buildTaskLineMap` (`TaskChecklistPreview.tsx:41`), and the pane's two toggle props at `NotesEditorPane.tsx:280-281`.

- [ ] **Step 1: Write the failing tests.**
  (a) `MarkdownPreview.test.tsx`:

```ts
it("keeps task checkboxes disabled without onTaskToggle", () => {
  render(<MarkdownPreview content={"- [ ] a"} />)
  expect(screen.getByRole("checkbox")).toBeDisabled()
})
it("reports the source line when onTaskToggle is given", () => {
  const onTaskToggle = vi.fn()
  render(<MarkdownPreview content={"x\n\n- [ ] a\n- [x] b"} onTaskToggle={onTaskToggle} />)
  fireEvent.click(screen.getAllByRole("checkbox")[1])
  expect(onTaskToggle).toHaveBeenCalledWith(4, false)
})
```

  (b) `stage7.wikilinks` (Review Focus 2). The note content is shown below. In Preview, click the second checkbox. Expect the editor value's line 9 to become `- [x] second` and every other line to be unchanged.

    "See [[Alpha]]\n\n```md\n- [ ] not a task\n```\n\n$x$\n- [ ] first\n- [ ] second"

  (c) `task-markdown.test.ts`:

```ts
expect(formatTaskTokensForPreview("- [ ] Ship @due(2026-12-20) @priority(high) @estimate(2h)\nMail @due(2026-12-20)\n```\n- [ ] x @due(2026-01-01)\n```"))
  .toBe("- [ ] Ship *due 2026-12-20* *high priority* *estimate 2h*\nMail @due(2026-12-20)\n```\n- [ ] x @due(2026-01-01)\n```")
```

- [ ] **Step 2: Run** the three files. Expected: FAIL (the checkbox is disabled; the function is undefined).
- [ ] **Step 3: Implement.**
  - Add `rehypeTaskSourceLines` to the rehype list only when `onTaskToggle` is set, so chat output stays byte-identical.
  - Add an `input` override to `MARKDOWN_COMPONENTS`. When the context has `onTaskToggle` and the input has `data-source-line`, render an enabled checkbox whose `onChange` calls `onTaskToggle(line, event.target.checked)`. Otherwise render the input unchanged.
  - In the pane, pass `onTaskToggle` to the preview. The handler finds `item = parseChecklistItems(content).find(i => i.lineNumber === line)` and returns if there is none. It builds the same payload that `TaskChecklistPreview.tsx:73-90` builds, and routes it the same way: `isDirty || !task` → local toggle, else the status toggle.
  - `formatTaskTokensForPreview` rewrites `@due(X)` → `*due X*`, `@priority(X)` → `*X priority*` and `@estimate(X)` → `*estimate X*`. It does this only on lines `parseChecklistItems` reports, skipping lines inside ``` or ~~~ fences, and never changes the line count. Apply it to `previewContent` in `renderMarkdownPreviewSurface`.
- [ ] **Step 4: Run** the three files, plus `components/Common/__tests__` and `TaskChecklistPreview`'s tests. Expected: PASS, and existing snapshots unchanged.
- [ ] **Step 5: Commit** `Let notes Preview tick tasks on their own line and show task tokens as text (TASK-<id>)`.

### Task 4: Quieter title, tag and shortcut chrome (RN-WRI-04)

**Files:**
- Modify: `components/Notes/NotesEditorPane.tsx:1187` (Generate title row), `:1254-1285` (tag field), `:1233-1251` (shortcuts button)
- Test: `__tests__/NotesManagerPage.stage10.ai-title.test.tsx`, `__tests__/NotesManagerPage.stage15.keyword-counts.test.tsx`, `__tests__/NotesManagerPage.stage20.accessibility-shortcuts.test.tsx:244`

**Interfaces:** none new.

- [ ] **Step 1: Write the failing tests.**
  - stage10: after typing a title, `expect(screen.queryByTestId("notes-generate-title-button")).toBeNull()`. After clearing it, the button is back.
  - stage15: with the stats fixture `research: 12`, the chip inside `notes-keywords-editor` has text exactly `research`, and the open dropdown still shows `research (12)`.
  - stage20: `expect(shortcutsButton).toHaveClass("max-sm:!hidden")`.
- [ ] **Step 2: Run** the three files. Expected: FAIL.
- [ ] **Step 3: Implement.**
  - The row renders when `!hideBlankDraftChrome && title.trim().length === 0`.
  - The tag field's options get `label: keyword` and an `optionRender` that calls `renderKeywordLabelWithFrequency(keyword, { includeCount: true, testIdPrefix: 'notes-keyword-editor-option-label' })`. The chips then show plain tags, and only the dropdown shows counts.
  - Add `max-sm:!hidden` to the shortcuts button. The global `?` key still opens the help.
- [ ] **Step 4: Run** the three files plus `stage10.ai-content-assist`. Expected: PASS. If a stage10 case clicks Generate after a title exists, clear the title first in that test.
- [ ] **Step 5: Commit** `Show Generate title only for untitled notes and drop library counts from tag chips (TASK-<id>)`.

Accepted trade-off: to regenerate a title, clear it first.

### Task 5: Save stays, Save & new moves into ⋯ (RN-WRI-03)

**Files:**
- Modify: `components/Notes/NotesEditorHeader.tsx`:
  - Delete the inline Save & new button at :606-631.
  - In the menu item at :231-239, drop `className: 'min-[1440px]:!hidden'` and the stale "Below 1280 px" comment.
  - Keep `NotesSaveStatus` (:519-526) before Save (:588-603).
- Modify these tests, which click `notes-save-and-new-button`. Each switches to opening ⋯ and then `findByRole("menuitem", { name: "Save & new" })`; copy the menu-opening helper from `NotesEditorHeader.stage2.touch-layout.test.tsx:250`.
  - `NotesManagerPage.canonical-save.test.tsx`
  - `NotesEditorHeader.label-in-name.test.tsx`
  - `NotesManagerPage.stage41.offline-drafting-sync.test.tsx`
  - `NotesManagerPage.stage47.save-state-recovery.test.tsx`
  - `NotesManagerPage.stage1.editor-reliability.test.tsx`
  - `NotesEditorHeader.stage2.touch-layout.test.tsx`
  - `NotesManagerPage.save-state-machine.test.tsx`
- Test: `__tests__/NotesEditorHeader.stage2.touch-layout.test.tsx`

**Interfaces:** none new. Save keeps `disabled={!canSave || isSaving}`, which is already true on a clean saved note. ⌘S is unchanged.

- [ ] **Step 1: Write the failing tests** (Review Focus 5).

```ts
it("offers Save & new only in the ⋯ menu", async () => {
  renderHeader({ selectedId: "n1", isDirty: false })
  expect(screen.queryByTestId("notes-save-and-new-button")).toBeNull()
  await openOverflowMenu()
  expect(await screen.findByRole("menuitem", { name: "Save & new" })).not.toHaveClass("min-[1440px]:!hidden")
})
it("keeps Save visible and clickable on a clean saved note", () => {
  const onSave = vi.fn()
  renderHeader({ selectedId: "n1", isDirty: false, canSave: true, onSave })
  const save = screen.getByRole("button", { name: "Save" })
  expect(save).toBeEnabled()
  expect(save.className).not.toMatch(/(^|\s)(max-|min-)[^\s]*:!?hidden/)
  fireEvent.click(save)
  expect(onSave).toHaveBeenCalled()
})
```

- [ ] **Step 2: Run** the touch-layout file. Expected: the first test FAILS.
- [ ] **Step 3: Implement** the header changes listed under Files.
- [ ] **Step 4: Run** the eight files listed. Expected: PASS.
- [ ] **Step 5: Commit** `Keep Save in the notes header at every width and move Save & new into the menu (TASK-<id>)`.

### Task 6: The writing surface reads as a page (RN-VIS-01, RN-WRI-02)

**Files:**
- Modify: `components/Notes/NotesEditorPane.tsx`:
  - :1182, the title `Input`.
  - :1652, the canvas wrapper.
  - :1724, :1765, :1882, :1922, the four editor surfaces.
- Modify: `components/Notes/NotesEditorHeader.tsx:507-513` (the heading)
- Test: `__tests__/NotesManagerPage.stage19.accessibility-skip-links.test.tsx` (heading at :187-193 must still pass), `__tests__/NotesEditorHeader.label-in-name.test.tsx`

**Interfaces:** none new. Define `const WRITING_FOCUS_CLASS = 'border-l-2 border-transparent pl-3 transition-colors focus-within:border-focus motion-reduce:transition-none'` once in the pane.

- [ ] **Step 1: Write the failing tests.**
  - The header heading `getByRole("heading", { level: 2, name: "New note" })` has class `sr-only`.
  - The title input `getByLabelText("Note title")` has class `ant-input-borderless`.
- [ ] **Step 2: Run** both files. Expected: FAIL.
- [ ] **Step 3: Implement.**
  - Title: `variant="borderless"` with classes `!px-0 text-2xl font-semibold leading-tight`. Drop `bg-transparent hover:bg-surface2 focus:bg-surface2 transition-colors`.
  - The four editor surfaces: replace `rounded-lg border border-border bg-surface2 … focus:ring-2 focus:ring-focus` with `border-0 bg-transparent px-0 text-base leading-7 focus:outline-none`.
  - Put `WRITING_FOCUS_CLASS` on the title row container and on the canvas wrapper. Keyboard focus then shows a left accent bar, with no box.
  - The header `Typography.Title` gets `sr-only`. Keep the level and text.
- [ ] **Step 4: Run** both files plus `NotesManagerPage.wysiwyg-typing.test.tsx` and `WikilinkSuggestionList.caret-anchor.test.tsx`. The caret mirror reads computed styles. Expected: PASS.
- [ ] **Step 5: Commit** `Make the notes title a borderless heading and unbox the writing surface (TASK-<id>)`.

---

## Stage 2: Sources you can return to

Backlog title: "Link note excerpts back to their source page (RocketNotes round 3, stage 2)".

### Task 7: Excerpts link to their page (RN-SRC-01)

**Files:**
- Modify: `routes/route-paths.ts` (next to `DOCUMENT_WORKSPACE_PATH`, :16)
- Modify: `components/DocumentWorkspace/types.ts` (by `setCurrentPage` :272) and `store/document-workspace.ts` (by :338)
- Modify: `components/DocumentWorkspace/DocumentWorkspacePage.tsx:1460-1486`
- Modify: `hooks/document-workspace/useReadingProgress.ts`, the restore effect starting after the guard at about :101-108
- Create: `components/DocumentWorkspace/DocumentViewer/excerpt-markdown.ts`
- Modify: `components/DocumentWorkspace/DocumentViewer/TextSelectionPopover.tsx:218-246`
- Modify: `components/Notes/NotesManagerPage.tsx:2895-2911` (`handlePreviewLinkClick`)
- Test:
  - new `routes/__tests__/route-paths.document-workspace.test.ts`
  - new `components/DocumentWorkspace/DocumentViewer/__tests__/excerpt-markdown.test.ts`
  - `hooks/document-workspace/__tests__/useReadingProgress.test.tsx`
  - `components/DocumentWorkspace/__tests__/DocumentWorkspacePageAlerts.design-system.test.tsx` (pattern at :196)
  - `components/Notes/__tests__/NotesManagerPage.stage7.wikilinks.test.tsx`

**Interfaces:**
- Produces:
  - `buildDocumentWorkspacePath(target: { mediaId: number | string; page?: number | null; cfi?: string | null }): string`. It uses `URLSearchParams`. It adds `page` only for a positive integer and `cfi` only when the string starts with `epubcfi(`.
  - `type DocumentJump = { documentId: number; page?: number; cfi?: string }`, plus store `pendingJump: DocumentJump | null` and `setPendingJump(jump: DocumentJump | null): void`.
  - `buildExcerptMarkdown(input: { text: string; docTitle: string; locLabel: string; href: string }): string`. Every line of `text` is quoted. The citation is `— [*<escaped title>* (<locLabel>)](<href>)`. Escape `\ [ ] * _` in the title and in `locLabel` (EPUB chapter names), and turn newlines into spaces.
- Consumes: `setCurrentPage`, `setCurrentCfi`, and the `epub-navigate-cfi` window event (`EpubViewer/index.tsx:503-518`).

- [ ] **Step 1: Write the failing tests.**
  (a) Path builder:

```ts
expect(buildDocumentWorkspacePath({ mediaId: 12, page: 142 })).toBe("/document-workspace?open=12&page=142")
expect(buildDocumentWorkspacePath({ mediaId: 12, page: 0 })).toBe("/document-workspace?open=12")
const cfi = "epubcfi(/6/4!/4/2,/1:0,/3:5)"
const href = buildDocumentWorkspacePath({ mediaId: 7, cfi })
expect(href).not.toMatch(/[()]/)
expect(new URLSearchParams(href.split("?")[1]).get("cfi")).toBe(cfi)
```

  (b) Excerpt Markdown (Review Focus 4). Render it through the real preview:

```ts
const href = "/document-workspace?open=12&page=3"
const md = buildExcerptMarkdown({ text: "one\ntwo", docTitle: "Notes [draft] *v2*", locLabel: "Page 3", href })
expect(md.startsWith("> one\n> two\n\n— [")).toBe(true)
render(<MarkdownPreview content={md} />)
expect(screen.getByRole("link", { name: /Notes \[draft\] \*v2\* \(Page 3\)/ })).toHaveAttribute("href", href)
```

  (c) `useReadingProgress` (Review Focus 1). Set the store to `{ activeDocumentId: 42, pendingJump: { documentId: 42, page: 142 } }` and mock saved progress `current_page: 5`. Assert that `currentPage` is `142` after the query settles, and that `pendingJump` is `null`.
  (d) Workspace page. With `searchParams = "open=42&page=7"`, the store gets `pendingJump {documentId: 42, page: 7}`, and the next `setSearchParams` call has no `page`.
  (e) stage7. A note with `[Source](/document-workspace?open=12&page=3)`: in Preview, a plain click navigates in-app to `/document-workspace?open=12&page=3`, checked with the test's location probe. With `metaKey` held, the click is not intercepted (`defaultPrevented === false`).
- [ ] **Step 2: Run** the five files. Expected: FAIL.
- [ ] **Step 3: Implement.**
  - **Page.** Read `page` and `cfi` beside `open`. Dedupe on `open|page|cfi` instead of `open`. Call `setPendingJump` before `openDocumentById` or `setActiveDocument`. Then remove `page` and `cfi` from the URL (`replace: true`).
  - **`useReadingProgress`.** After the existing guard, and before any `query.isError` or `response` check, handle a `pendingJump` for this `mediaId`:
    - apply `setCurrentPage(page)`;
    - or apply `setCurrentCfi(cfi)` and dispatch `epub-navigate-cfi` with `{ cfi, documentId }`;
    - add the progress key to `applied`;
    - clear the jump and return.
    - Add `pendingJump` to the effect's dependencies with a store selector.
  - **Popover.** Build the href with `buildDocumentWorkspacePath({ mediaId: documentId, page: epubCfi ? null : pdfPage ?? live.currentPage, cfi: epubCfi })`. Create the note body with `buildExcerptMarkdown`. Title and keywords are unchanged.
  - **Preview.** When an anchor's href starts with `/` but not `//`, and the click is a plain primary-button click, call `preventDefault()` and `navigate(href)`. This also makes the links work under the extension's HashRouter.
- [ ] **Step 4: Run** the five files plus `components/DocumentWorkspace` and `hooks/document-workspace`. Expected: PASS.
- [ ] **Step 5: Commit** `Link note excerpts to their page and open them in the Document Workspace there (TASK-<id>)`.

Existing excerpt notes keep their plain-text citation; there is no migration.

### Task 8: Add an excerpt to an existing note (RN-SRC-02)

**Files:**
- Modify: `services/notes-workspace.ts` (beside `searchNotesByTitle`, :77)
- Create: `components/DocumentWorkspace/DocumentViewer/AddToNoteModal.tsx`
- Modify: `components/DocumentWorkspace/DocumentViewer/TextSelectionPopover.tsx` (a menu item after `save-to-notes`, :351)
- Test: new `services/__tests__/notes-workspace.append.test.ts`; `components/DocumentWorkspace/DocumentViewer/__tests__/TextSelectionPopover.test.tsx` (its Dropdown mock renders items as buttons; see :182-183)

**Interfaces:**
- Produces:
  - `appendToNote(noteId: string, markdown: string): Promise<{ id: string; title: string }>`. It GETs `/api/v1/notes/{id}`, then PUTs `{ content }` with header `expected-version: toNoteVersion(note)`. Content is `existing.trimEnd() + "\n\n" + markdown`, or just `markdown` when the note is empty. On a 409 conflict it re-reads once and retries once; a second conflict throws. Detect the conflict the way `useNotesEditorState.tsx:2069-2090` does.
  - `AddToNoteModal` props: `{ open: boolean; markdown: string; onClose: () => void; onAdded: (note: { id: string; title: string }) => void }`.
- Consumes: `buildExcerptMarkdown` (Task 7), `searchNotesByTitle(query, 20)`, `toNoteVersion` (`components/Notes/notes-manager-utils.ts:158`).

- [ ] **Step 1: Write the failing tests.**
  (a) `appendToNote` (Review Focus 3):
  - The GET returns `{ id: "n1", title: "Reading", content: "Old", version: 3 }`. The PUT body is `{ content: "Old\n\n> q" }` with `expected-version: "3"`.
  - Conflict case: the first PUT rejects with 409, and the second GET returns `content: "Newer", version: 4`. The second PUT body is `"Newer\n\n> q"` with `"4"`.
  - Two conflicts reject.
  (b) Popover:
  - Click "Ask AI", then "Add excerpt to existing note…". A dialog named "Add excerpt to a note" opens.
  - Pick "Reading" from the mocked search and click "Add". `appendToNote` is called with `("n1", <markdown containing "/document-workspace?open=">)`.
  - "Save excerpt to Notes" still calls `createNote`. The default stays a new note.
- [ ] **Step 2: Run** both files. Expected: FAIL.
- [ ] **Step 3: Implement.** The modal is an antd `Modal` holding a `Select showSearch` debounced at 250 ms. Copy the pattern in `NotesTasksWorkspace.tsx:480-499`. "Add" is disabled until a note is picked. An error shows inline and the modal stays open.
  Copy:
  - Menu item: `Add excerpt to existing note…`
  - Modal title: `Add excerpt to a note`
  - Select placeholder: `Search notes by title`
  - Button: `Add`
  - Toast: `Added to {{title}}`
- [ ] **Step 4: Run** both files plus `TextSelectionPopover.keyboard.test.tsx`. Expected: PASS.
- [ ] **Step 5: Commit** `Let a document excerpt be added to an existing note as well as a new one (TASK-<id>)`.

### Task 9: Source history shows the page and opens it (RN-SRC-03)

**Files:**
- Modify: `components/Notes/KnowledgeNoteHistory.tsx:10` (comment) and `:110-127`
- Test: `components/Notes/__tests__/KnowledgeNoteHistory.test.tsx`. Its no-link assertion changes on purpose. Also `components/Option/ResearchWorkspace/__tests__/QuickNotesSection.save-ownership.test.tsx`: wrap it in `MemoryRouter` if it renders without a router.

**Interfaces:** consumes `buildDocumentWorkspacePath` (Task 7) and `buildMediaPermalinkSearch` (`components/Review/mediaPermalink.ts:14`).

- [ ] **Step 1: Write the failing tests.**
  - A source `{ title: "Paper", mediaId: 12, pageNumber: 4, url: "https://example.com/x" }` shows `p. 4`. It has exactly one link, "Open source", with href `/document-workspace?open=12&page=4`.
  - A source with `mediaId` and no page links to `/media?id=12`.
  - A source with only a `url` has no link.
- [ ] **Step 2: Run** the file. Expected: FAIL.
- [ ] **Step 3: Implement.**
  - Append ` · p. N` to the title line when `pageNumber` is set.
  - Render a react-router `<Link>` labelled "Open source" when `mediaId` is a positive integer. External URLs stay copy-only.
  - Update the :10 comment to say that.
- [ ] **Step 4: Run** both files. Expected: PASS.
- [ ] **Step 5: Commit** `Show the page of each knowledge source and open it in the app (TASK-<id>)`.

---

## Stage 3: Room to find, cues to resume

Backlog title: "Give the /notes list room and add resume cues (RocketNotes round 3, stage 3)".

### Task 10: Sidebar actions menu, quiet checkboxes, a footer that fits (RN-NAV-01, part 1)

**Files:**
- Modify: `components/Notes/NotesSidebar.tsx` (the header row at :531-599, and the props passed down at :1471-1518)
- Modify: `components/Notes/NotesListPanel.tsx`:
  - Delete Import, Sync folder and Export at :361-466. The select-all checkbox and its label stay.
  - Row checkboxes at :681-698 and :913-929.
  - Pagination at :1008-1018.
- Test:
  - `__tests__/NotesListPanel.sources-sync.test.tsx`, `__tests__/NotesManagerPage.sources-sync-entry.test.tsx`, `__tests__/NotesManagerPage.nl15.trash-polish.test.tsx`: open "Notes actions" first.
  - `__tests__/NotesManagerPage.stage14.sorting-pagination.test.tsx`
  - `__tests__/NotesManagerPage.nl05.bulk.test.tsx`: must pass unchanged.

**Interfaces:** NotesSidebar now renders Import, Sync folder and Export itself, from the props it already receives. NotesListPanel drops those props.

- [ ] **Step 1: Write the failing tests.**
  - Clicking `getByRole("button", { name: "Notes actions" })` shows the menu items "Import notes…", "Sync folder…" and "Export all as Markdown", "… CSV" and "… JSON". The results bar has no Import button.
  - In Trash, there is no "Notes actions" button.
  - The page-size `Select` with test id `notes-page-size-select` changes the page size. The `<Pagination>` has no size changer.
- [ ] **Step 2: Run** the listed files. Expected: FAIL.
- [ ] **Step 3: Implement.**
  - Build the header ⋯ with `MenuButton` (`@/components/a11y/MenuButton`, as Export uses now), with `aria-label` "Notes actions". Keep the same disabled reasons as `NotesListPanel.tsx:255-296`.
  - Row checkboxes: `opacity-0 group-hover:opacity-100 group-focus-within:opacity-100 [@media(hover:none)]:opacity-100`, forced to `opacity-100` while any note is selected. The row gets `group`.
  - Pagination: `showSizeChanger={false}`. Add a "Notes per page" `Select` (20/50/100, `notes-page-size-select`) wired to the page-size handler NotesSidebar already passes down. Task 11 moves it into the filter panel.
- [ ] **Step 4: Run** the files. Expected: PASS.
- [ ] **Step 5: Commit** `Move notes import, sync and export into a sidebar menu and fit the list footer (TASK-<id>)`.

Deviation from the report: the report proposed showing row checkboxes only in a selection mode; this task shows them on hover, focus or selection instead. Row checkboxes are `tabIndex={-1}` today, so a mode toggle would add a step without helping keyboard users. Select-all stays the keyboard entry point.

### Task 11: One Filter & sort panel (RN-NAV-01, part 2)

**Files:**
- Modify: `components/Notes/NotesSidebar.tsx`:
  - The search `Input` (:606-648) gains a toggle.
  - Move into the panel: Sort (:650-670), Saved filters (:732-865), Filters (:871-1035) and the page-size Select (Task 10).
  - Unwrap VIEWS (:698-866), so `NotesViewControls` renders without a section header.
  - Delete the hint (:706-716).
  - Recent (:1038-1064) gets wrapped in a section.
- Modify: `components/Notes/NotesViewControls.tsx`, so the mode switch (:121-126) and the View select (:168-185) sit on one row.
- Test: run `src/components/Notes` and fix failures by opening the panel. Never delete assertions, except those about the removed hint. Likely files:
  - `stage14.sorting-pagination`, `nl04.search-above-views`, `nl07.best-match-sort`, `stage11.search-filtering`, `stage15.keyword-counts`, `stage24.keyword-picker-prioritization`
  - `NotesSidebar.a11y-toggles`, `stage12.recent-notes`
  - `stage17.scalability-hint`, `stage35.export-preflight`: wait on another element instead of the hint.
  - files using `notes-section-view-organize`

**Interfaces:**
- Produces:
  - A toggle with test id `notes-filter-sort-toggle`, accessible name "Filter and sort", `aria-expanded` and `aria-controls="notes-filter-sort-panel"`. It shows a badge with `activeFilterCount` when that is above 0.
  - The panel `#notes-filter-sort-panel` uses `hidden` while closed. Children stay mounted, so test-id queries keep working.
  - Open state lives in localStorage key `notes-filter-sort-open`, default closed.
  - `notes-active-filter-summary` moves outside the panel, so active filters stay visible.
  - Recent becomes `CollapsibleSection storageKey="recent" defaultOpen={false}`. The list keeps `data-testid="notes-recent-section"`.

- [ ] **Step 1: Write the failing tests.**
  - In NotesSidebar tests: the toggle starts `aria-expanded="false"` and `notes-sort-select` is not visible.
  - Clicking the toggle shows the sort select and stores `"true"`.
  - With one tag filter active, the badge reads `1` and `notes-active-filter-summary` is visible while the panel is closed.
  - The text "Showing notes in pages for faster loading." no longer appears.
- [ ] **Step 2: Run** the NotesSidebar tests. Expected: FAIL.
- [ ] **Step 3: Implement** the moves listed under Files. The "More filters below" button and `useHasContentBelow` stay; they only show on overflow.
- [ ] **Step 4: Run** `node_modules/.bin/vitest run src/components/Notes --no-file-parallelism`. Expected: PASS.
- [ ] **Step 5: Measure live.**
  - Setup: the dev server at 1440×900, a library of at least 40 notes, the panel closed, Recent collapsed.
  - Count `[data-testid^="notes-open-button-"]` rows fully inside the `notes-results-scroll` rectangle. Expected: at least 12.
  - At 1024×768, nothing is clipped at the sidebar's right edge.
  - If the count is short, trim vertical padding in the header and search rows, then re-measure.
- [ ] **Step 6: Commit** `Fold notes sort and filters into one panel so the list gets the room (TASK-<id>)`.

### Task 12: Resume cues in the blank draft (RN-HOME-01)

**Files:**
- Create: `components/Notes/NotesResumeBlock.tsx`
- Modify: `components/Notes/NotesEditorPane.tsx`:
  - Add a `recentNotes` prop next to `handleSelectNote` (:311).
  - Render the block inside the edit-mode textarea wrapper (:1919-1959).
- Modify: `components/Notes/NotesManagerPage.tsx`: pass `recentNotes={ed.recentNotes}` (:3463) and an `onOpenTasks` that uses the same view-change handler as the sidebar's View select, with `'tasks'`.
- Test: new `components/Notes/__tests__/NotesResumeBlock.test.tsx`; `__tests__/NotesManagerPage.first-run-layout.test.tsx`

**Interfaces:**
- Produces:
  - `summarizeDueTasks(tasks: NoteTask[], today: string): { overdue: number; dueToday: number }`. Only open tasks count, compared on `metadata.due_date.slice(0, 10)`. `today` is the local `YYYY-MM-DD`.
  - `NotesResumeBlock` props: `{ lastNote: NotesRecentOpenedEntry | null; dueCounts: { overdue: number; dueToday: number }; onOpenNote: (id: string) => void; onOpenTasks: () => void }`. It returns `null` when there is nothing to show.
- Consumes: `listTasks`. Use query key `["notes-global-tasks", "open", "all", 100]` with exactly the `queryFn` of `NotesTasksWorkspace.tsx:110-121` for those values, so the cache is shared. Add `enabled: isBlankUnsavedDraft && isOnline` and `staleTime: 60_000`.

- [ ] **Step 1: Write the failing tests.**
  - `summarizeDueTasks`, for 2026-12-19, given tasks due 12-18 (open), 12-19 (open), 12-19 (done) and 12-20: returns `{ overdue: 1, dueToday: 1 }`.
  - Block: it renders `Continue “Alpha”`, and clicking it calls `onOpenNote("a1")`. `1 overdue · 1 due today` sits next to an `Open tasks` button. It renders nothing when there is no note and no due tasks.
  - first-run-layout:
    - With a recent note seeded, the blank draft shows the block.
    - `document.activeElement` is still the body textarea.
    - After `fireEvent.change(editor(), { target: { value: "a" } })` the block is gone.
- [ ] **Step 2: Run** both files. Expected: FAIL.
- [ ] **Step 3: Implement.** Render the block only when `isBlankUnsavedDraft` is true and the mode is edit. Position it absolutely below the placeholder line with `pointer-events-none`; its buttons get `pointer-events-auto`. It has no autofocus and comes after the textarea in tab order. Use quiet `text-sm text-text-muted` styling.
- [ ] **Step 4: Run** both files plus `NotesUxRemediation.adr142.test.tsx`. Expected: PASS.
- [ ] **Step 5: Commit** `Offer resume cues in a blank notes draft without taking focus (TASK-<id>)`.

Deferred: the "last saved passage" cue. `tldwClient.listNotes` has no keyword filter. Add the cue by reusing the sidebar's tag-filter query for `document-excerpt` if the owner wants it.

---

## Stage 4: Slash menu

Backlog title: "Add a slash menu to the Markdown note editor (RocketNotes round 3, stage 4)".

### Task 13: Slash menu in Markdown mode (RN-WRI-01)

**Files:**
- Create: `components/Notes/slash-commands.ts` and `components/Notes/hooks/useNotesSlashMenu.tsx`
- Modify: `components/Notes/WikilinkSuggestionList.tsx`. Add an optional `ariaLabel?: string`; the default stays "Wikilink suggestions".
- Modify: `components/Notes/NotesEditorPane.tsx` (the list beside the Markdown textareas at :1765 and :1922) and `components/Notes/NotesManagerPage.tsx:2805`
- Test: new `components/Notes/__tests__/slash-commands.test.ts`, new `components/Notes/__tests__/NotesManagerPage.slash-menu.test.tsx` (caret setup as in `stage7.wikilinks`)

**Interfaces:**
- Produces:
  - `type SlashCommand = { id: string; label: string; insert: string; caretBack?: number }`
  - `SLASH_COMMANDS`, as `id: label → insert`:
    - `h1`: Heading 1 → `# `
    - `h2`: Heading 2 → `## `
    - `h3`: Heading 3 → `### `
    - `bullet`: Bulleted list → `- `
    - `numbered`: Numbered list → `1. `
    - `todo`: Checklist → `- [ ] `
    - `quote`: Quote → `> `
    - `code`: Code block → "```\n\n```" with `caretBack: 4`
    - `divider`: Divider → `---\n`
    - `link`: Link to note → `[[`
  - `getActiveSlashQuery(content: string, cursor: number): { start: number; end: number; query: string } | null`. The `/` must be the first non-space character on the caret's line. The query runs from after the `/` to the caret, matches `/^[a-z0-9]{0,20}$/i`, and otherwise returns null.
  - `filterSlashCommands(query: string): SlashCommand[]`. A case-insensitive prefix match on any word of the label or on the id; an empty query returns all.
  - `applySlashCommand(content: string, active: { start: number; end: number }, command: SlashCommand): { content: string; cursor: number }`
  - `useNotesSlashMenu(args: { content: string; cursorIndex: number | null; enabled: boolean; applyEdit: (next: { content: string; cursor: number }) => void })` returns `{ open, items, selectionIndex, listboxId, handleKeyDown(e): boolean, apply(cmd) }`.
  - The hook's keys follow `useNotesWikilinks.tsx:410-459`: arrows wrap, Enter or Tab applies, and Escape dismisses, keyed `${start}:${query}`.
- Consumes: `applyEdit` is the tail of `applyWikilinkSuggestion` (`useNotesWikilinks.tsx:384-408`): `setContentDirty`, then `setEditorCursorIndex`, then `setSelectionRange` in rAF. The list is rendered as `WikilinkSuggestionList` with `{ id, title: label }` candidates, `displayCounts={new Map()}`, no `onCreateNote`, and `ariaLabel="Insert block"`.

- [ ] **Step 1: Write the failing tests.** Take `h2` and `code` from `SLASH_COMMANDS` by id.

```ts
expect(getActiveSlashQuery("Intro\n/he", 9)).toEqual({ start: 6, end: 9, query: "he" })
expect(getActiveSlashQuery("and/or", 6)).toBeNull()
expect(getActiveSlashQuery("/usr/bin", 8)).toBeNull()
expect(getActiveSlashQuery("/two words", 10)).toBeNull()
expect(filterSlashCommands("he").map((c) => c.id)).toEqual(["h1", "h2", "h3"])
expect(applySlashCommand("Intro\n/he", { start: 6, end: 9 }, h2)).toEqual({ content: "Intro\n## ", cursor: 9 })
expect(applySlashCommand("/co", { start: 0, end: 3 }, code)).toEqual({ content: "```\n\n```", cursor: 4 })
```

  Page test:
  - Type `/che`. The listbox "Insert block" shows "Checklist". Enter makes the value `- [ ] `.
  - Type `/che` and press Escape. Then `fireEvent.keyDown(editor(), { key: "Enter" })` returns `true` (not prevented) and the value is still `/che`, so Enter is not hijacked after a dismiss. jsdom never inserts the newline itself.
  - "Link to note" opens the wikilink listbox.
  - In Rich mode, `/` opens nothing.
- [ ] **Step 2: Run** both files. Expected: FAIL.
- [ ] **Step 3: Implement.** Compose at :2805: `useNotesFormattingKeyDown((e) => { if (!slash.handleKeyDown(e)) wl.handleEditorKeyDown(e) }, applyMarkdownToolbarAction)`. Set `enabled` to false in Rich mode.
- [ ] **Step 4: Run** both files plus `stage7.wikilinks`, `wikilinks.ux-contract` and `WikilinkSuggestionList.caret-anchor`. Expected: PASS.
- [ ] **Step 5: Commit** `Add a slash menu for Markdown blocks in the notes editor (TASK-<id>)`.

Skipped: Rich mode, and blocks Preview does not render, such as callouts. Rich-mode slash commands need the ADR-031 round-trip guard first.

---

## Stage 5: Ask inside /notes, flashcards from a note

Backlog title: "Ask notes from the Inspector and show note flashcards (RocketNotes round 3, stage 5)".

### Task 14: Ask tab in the Inspector (RN-ASK-01)

**Files:**
- Create: `components/Option/KnowledgeQA/rag-response.ts`. Move `extractRagResponse` (`KnowledgeQAProvider.tsx:808-851`) and `parseCitations` (:520-535) into it unchanged, and import them back into the provider.
- Create: `services/notes-ask.ts` and `components/Notes/NotesAskPanel.tsx`
- Modify: `components/Notes/NotesInspectorRail.tsx`: the tab type at :6, the tabs at :45-52, `showSection` at :58-59.
- Modify: `components/Notes/NotesEditorPane.tsx`: tab state at :649, the rail at :1996-2010.
- Modify: `components/Notes/NotesEditorHeader.tsx:322`: the `chat-about-note` item becomes "Ask about this note".
- Modify: `components/Notes/NotesManagerPage.tsx:3101-3108`: keep `handleChatAboutNote` for the panel's "Open in Chat".
- Test: new `services/__tests__/notes-ask.test.ts`, new `components/Notes/__tests__/NotesAskPanel.test.tsx`, `__tests__/NotesUxRemediation.adr142.test.tsx` (tabs at :211-218), and KnowledgeQA's existing tests (they must pass unchanged)

**Interfaces:**
- Produces:
  - `type NotesAskScope = { kind: "note"; noteId: string } | { kind: "all" }`
  - `type NotesAskSource = { index: number; noteId: string | null; title: string; excerpt: string }`
  - `askNotes(question: string, scope: NotesAskScope, options?: { signal?: AbortSignal }): Promise<{ answer: string; sources: NotesAskSource[] }>`:
    - It builds the request with `buildRagSearchRequest({ ...DEFAULT_RAG_SETTINGS, query: question, sources: ["notes"], include_note_ids: scope.kind === "note" ? [scope.noteId] : undefined, enable_generation: true, enable_citations: true })` and sends it with `tldwClient.ragSearch(question, { ...options, timeoutMs, signal })`.
    - `noteId` and `title` come from `results[index - 1].metadata.note_id` / `.title`.
    - An empty answer throws `Error("No answer came back")`.
    - Drop the answer if the account changed mid-request; mirror the owner check in `useNotesWikilinks.tsx` near :340-360.
  - `formatAskInsert(question: string, answer: string, sources: NotesAskSource[], currentNoteId: string): string`. It returns `**Q:** <question>\n\n<answer>`, followed by `\n\nSources: [1] [[id:<noteId>]], …`. It skips the current note and null ids, and omits the Sources line when no sources remain.
  - `NotesAskPanel` props: `{ noteId: string; isOnline: boolean; onInsert: (markdown: string) => void; onOpenInChat: () => void }`
  - `NotesInspectorTab` gains `'ask'`. Ask is visible when `selectedId != null`, and shown only when its tab is active, never in "All".
- Consumes: `buildRagSearchRequest` and `DEFAULT_RAG_SETTINGS` (`services/rag/unified-rag.ts`), `buildNotePath` (`routes/hooks/useNotesRouteAddress.ts:77`). Insertion uses the attachment-insert helper (`NotesManagerPage.tsx` near :2505-2530), which handles both editors.

- [ ] **Step 1: Write the failing tests.**
  - `notes-ask`, request:
    - The note scope sends `sources: ["notes"]`, `include_note_ids: ["n1"]` and `enable_generation: true`.
    - The all scope sends no `include_note_ids`.
  - `notes-ask`, response: for `{ generated_answer: "Ferns need shade [1].", documents: [{ id: "c1", content: "…", metadata: { note_id: "n2", title: "Ferns" } }] }`, the result is `{ answer: "Ferns need shade [1].", sources: [{ index: 1, noteId: "n2", title: "Ferns", excerpt: "…" }] }`. A rejected search rejects.
  - `formatAskInsert("Light?", "Ferns need shade [1].", sources, "n1")` returns `"**Q:** Light?\n\nFerns need shade [1].\n\nSources: [1] [[id:n2]]"`.
  - Panel:
    - Asking shows the answer and a "Ferns" link to `/notes?note=n2`.
    - "Insert answer" calls `onInsert` with the string above.
    - A failure shows `Couldn't get an answer: <message>` with Retry, and the question stays in the box.
    - Offline, Ask is disabled with `Asking needs a connection.`
  - adr142: on a saved note the tab strip has "Ask". ⋯ → "Ask about this note" opens the Inspector on the Ask tab.
- [ ] **Step 2: Run** the three files. Expected: FAIL.
- [ ] **Step 3: Implement.**
  - The panel holds:
    - a "This note" / "All notes" segmented control, defaulting to This note;
    - a labelled textarea, "Ask about your notes";
    - an Ask button;
    - the answer, rendered with `MarkdownPreview`;
    - source links;
    - "Insert answer";
    - "Open in Chat".
  - Abort the in-flight request on note switch and on unmount.
- [ ] **Step 4: Run** the three files plus `components/Option/KnowledgeQA`. Expected: PASS.
- [ ] **Step 5: Commit** `Ask notes from an Inspector tab inside /notes and insert cited answers (TASK-<id>)`.

### Task 15: Flashcards made from a note (RN-STU-01)

**Files:**
- Modify: `tldw_Server_API/app/core/DB_Management/chacha/flashcard_store.py`: `_flashcard_select` (:1600-1695), `list_flashcards` (:1697) and `count_flashcards` (:1759). `iter_flashcard_export_pages` passes positional arguments (:1728-1730), so the new parameters must be keyword-only at the end.
- Modify: `tldw_Server_API/app/api/v1/endpoints/flashcards.py:1312-1343`. Pass the filters to both the list and the count.
- Modify: `apps/packages/ui/src/services/flashcards.ts:944` and `components/Notes/NotesEditorHeader.tsx` (the `flashcards` Study item, :169)
- Test: `tldw_Server_API/tests/Flashcards/test_flashcards_endpoint_integration.py` (use the client fixture the `deck_id` tests near :1226 use); new `components/Notes/__tests__/NotesEditorHeader.flashcard-count.test.tsx`

**Interfaces:**
- Produces:
  - Keyword-only `source_ref_type: str | None = None, source_ref_id: str | None = None` on all three store functions. They add `f.source_ref_type = ?` and `f.source_ref_id = ?`.
  - Endpoint query params: `source_ref_type: Optional[Literal["media", "message", "note", "manual"]] = Query(None)` and `source_ref_id: Optional[str] = Query(None, min_length=1, max_length=200)`.
  - `listFlashcards` params gain `source_ref_type?: "media" | "message" | "note" | "manual"` and `source_ref_id?: string`.
- Consumes: the list response `{ items, count, total }`.

- [ ] **Step 1: Write the failing tests.**

```python
def test_list_flashcards_filters_by_source_ref(client):
    # create one card with source_ref_type="note", source_ref_id="n-1", and one manual card
    resp = client.get("/api/v1/flashcards", params={"source_ref_type": "note", "source_ref_id": "n-1"})
    assert resp.status_code == 200
    body = resp.json()
    assert [c["source_ref_id"] for c in body["items"]] == ["n-1"]
    assert body["total"] == 1

def test_list_flashcards_rejects_unknown_source_ref_type(client):
    assert client.get("/api/v1/flashcards", params={"source_ref_type": "video"}).status_code == 422
```

  UI test: opening Study on note `n1` calls `listFlashcards({ source_ref_type: "note", source_ref_id: "n1", limit: 1 })`. The item reads `Generate flashcards` plus `12 made from this note` when `total` is 12, and has no suffix at 0. Nothing is requested before the menu opens.
- [ ] **Step 2: Run** `.venv/bin/python -m pytest tldw_Server_API/tests/Flashcards/test_flashcards_endpoint_integration.py -k source_ref -v` and the UI file. Expected: FAIL.
- [ ] **Step 3: Implement.** The header uses `useQuery` with key `["notes-note-flashcard-count", selectedId]` and `enabled: studyMenuOpen && selectedId != null`, set from the Study dropdown's `onOpenChange`. The count is a muted suffix in the item label.
- [ ] **Step 4: Run** the two files, plus `tldw_Server_API/tests/Flashcards` and `tldw_Server_API/tests/DB_Management/test_chacha_postgres_fts.py`. The Postgres fixture skips when Postgres is unavailable. Expected: PASS.
- [ ] **Step 5: Commit** `Filter flashcards by source and show how many came from a note (TASK-<id>)`.

Skipped: a filtered Flashcards view. `/flashcards` reads no URL parameters; add one when the review queue needs it.

---

## Task 16: Verify the branch and prepare the PR

- [ ] **Step 1: Suites.** Run `node_modules/.bin/vitest run src/components/Notes src/components/Common src/components/DocumentWorkspace src/components/Option/KnowledgeQA src/hooks/document-workspace src/services src/routes --no-file-parallelism`, then the type check, `pre-commit run --files <changed files>` and `.venv/bin/python Helper_Scripts/ci/run_local_ci.py`. Expected: all green, no new tsc errors in touched files.
- [ ] **Step 2: Live check.** Use Playwright against the lived-in database, at 1440×900, 1024×768 and 390×844. Cover failure paths and typing during waits, and check what the server stored.
  - The Task 11 row count.
  - The Inspector is closed at 390 on a checklist note.
  - Save is visible at all three widths.
  - **Excerpts:**
    - A PDF excerpt link opens the workspace at its page with saved progress present.
    - An EPUB excerpt opens at its CFI.
    - Add to existing note survives an edit made in another tab (409).
  - Ask works with a configured provider; with the provider stopped, it shows the error.
  - Slash menu, resume block and palette order.
  - A Preview page link in the built extension (HashRouter).
- [ ] **Step 3: PR.**
  - Push only after the owner says so.
  - The body lists the RN-* findings fixed, the evidence from steps 1–2 and the deferrals above, plus a Change summary section left for the owner to write.
  - Do not arm until they have written it. Then arm with `gh pr merge <n> --auto --merge`, and report "armed" as not merged yet.
