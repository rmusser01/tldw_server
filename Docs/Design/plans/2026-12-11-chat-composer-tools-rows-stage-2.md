# Chat composer Tools, Stage 2: Instructions sheet and Insert saved prompt

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** One "Instructions for this chat" sheet replaces every /chat control that writes the system prompt, and inserting a saved prompt into the message moves to the paperclip menu and `/prompt`.

**Architecture:** Two pure functions in a new `instructions-state.ts` decide what the sheet shows (`describeInstructions`) and what Save writes (`resolveInstructionsSave`). They follow the send logic in `hooks/chat-modes/normalChatMode.ts:687-727`, unchanged. A new `InstructionsSheet.tsx` (antd `Modal`) is mounted by `PlaygroundForm` and opened by a new window event. The sheet writes only through the store setters PlaygroundForm already wraps. "Insert saved prompt" reuses `PromptSelect`, with an opt-in message-only mode that opens above the paperclip, so its guarded server-prompt path is not copied. Every shared component keeps today's behaviour when the new props are absent, so the extension side panel is untouched.

**Tech Stack:** React 18, antd 5, zustand stores, react-query, i18next, Vitest + Testing Library, Playwright (e2e locators only).

**Spec:** `Docs/Design/2026-12-11-chat-composer-tools-rows-design.md` (sections "Instructions sheet (mockup 2)", "Moved out of the panel (mockup 3)", "Resolved during the builder review" 3-4, "Stages" 2). Mockups: `Docs/Design/assets/chat-composer-tools-rows/2-instructions.png`, `3-moved-out.png`.

**Branch:** `feat/chat-composer-tools-instructions`, cut from `feat/chat-composer-tools-rows` (PR #4636). Its PR targets `dev` and lands after #4636.

## Global Constraints

- Copy goes through the i18next catalog (`apps/packages/ui/src/assets/locale/en/*.json`, nested keys) **and** the extension catalog (`apps/packages/ui/src/public/_locales/en/*.json`, flat `section_key: {message}` keys), and `node scripts/check-chat-notes-copy.mjs origin/dev` (run from `apps/packages/ui`) exits 0.
- CC-08 (`components/Option/Playground/__tests__/composer-one-name-one-home.test.tsx`) gets a case for each home this stage moves, in the task that moves it.
- The extension side panel must keep working unchanged. `PromptSelect`, `CurrentChatModelSettings`/`ConversationTab` and `QuickPromptInsertionReview` are shared, so every new prop is optional, and omitting it gives today's behaviour.
- No backend changes.
- Anti-goals from the spec: losing typed instructions, saved prompts or settings while moving controls, and two controls for one setting.
- Tests: `bunx vitest run <file>` from `apps/packages/ui`. ESLint from `apps/`: `tldw-frontend/node_modules/.bin/eslint --quiet --config tldw-frontend/eslint.config.mjs --suppressions-location tldw-frontend/eslint-suppressions.packages-ui.json <absolute files>`.
- Commits end with `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`. Never `--no-verify`. The PR is opened, not armed.

## Calls made for this stage (beyond the spec)

1. **No character-chat note.** The spec says the sheet notes "Sent after Ada's character prompt", but the code does otherwise:
   - In saved character chats, the server replaces the character's prompt with the request's system messages (`chat_service.py:3545-3560`).
   - In other chats with a character, the instructions are sent before the character overlay.

   Stage 3, which owns the character, words this note.
2. **The default prompt is shown as "Also sent first", not in the box.** With no library prompt, the default (`systemPromptForNonRagOption`) and the typed text are both sent, default first. If the default sat in the editable box, saving would send it twice.
3. **The formatting guide line says "set in Tools" until Stage 4** moves that toggle to Settings. Stage 4 changes the line to "change in Settings".
4. **An empty box on Save means no instructions.** It also stops using a library prompt, which is the only way to deselect one in the sheet.
5. **Insert saved prompt inserts the prompt's message text, or its main text when it has none.** This is the same rule as the Prompts page's "Use in chat" message choice. It never touches the instructions.
6. **The cockpit's "Prompt" item becomes "Instructions", and "Select a prompt" becomes "Edit instructions".** Both open the sheet. This is a copy fix, so the cockpit does not contradict the panel.
7. **The mockup's "NEW" badge is skipped.**
8. **Save writes the same stores as today**: the in-memory, per-model `systemPrompt` and `systemPromptTemplateId`, and the persisted `selectedSystemPrompt`. Tying instructions to the chat is Stage 4's lifetimes work. The sheet's title already says "for this chat", and Stage 4 makes that exact.
9. **My library lists the system prompts saved on this device** (`is_system`). Server-only prompts are not listed yet. They stay usable as instructions through the Prompts page's "Use in chat" › system, and as message text through Insert saved prompt. Listing them here needs PromptSelect's guarded fetch-and-copy path, which is a follow-up, not this stage.

## Review Focus

1. **A selected library prompt that no longer exists** (deleted, or another account's id). Sending already falls back to the default, so the sheet must not say "Library · …". It must show what is actually sent, and Save must not fail. Tests: Task 1 "treats a missing library prompt as not selected", and Task 4 "opens on a dangling library id without crashing".
2. **Cancel after "Use", typing, Revert or Improve.** Nothing may be written. Tests: Task 2 "Cancel writes nothing after Use and edits" and Task 3 "Cancel after Improve writes nothing".
3. **Stopping a library prompt.** Emptying the box and saving must clear it, otherwise the library prompt keeps being sent. Tests: Task 1 "an empty box clears everything" and Task 4 "Save with an empty box stops the library prompt".
4. **`/prompt` with text, and inserting into a non-empty draft.** The search must be pre-filled, the Overwrite / Append review must still appear, and the instructions must not change. Test: Task 6 "/prompt inserts through the review and keeps instructions".
5. **The side panel's picker stays as it is.** PromptSelect without `variant` still lists System prompts and offers "Edit system prompt". Test: Task 5 "default variant keeps the instruction groups and actions".

---

### Task 1: What the sheet shows and what Save writes

**Files:**
- Create: `apps/packages/ui/src/components/Option/Playground/instructions-state.ts`
- Test: `apps/packages/ui/src/components/Option/Playground/__tests__/instructions-state.test.ts`

**Interfaces:**
- Produces:
  ```ts
  export type InstructionsSourceKind = "template" | "library" | "typed" | "default" | "none"
  export type InstructionsPromptRef = { id: string; title: string; content: string }
  export type DescribeInstructionsInput = {
    typedText: string | null | undefined            // useStoreChatModelSettings.systemPrompt
    templateId: string | null | undefined           // .systemPromptTemplateId
    template: InstructionsPromptRef | null          // getPromptTemplateById(templateId), content = template.content
    library: InstructionsPromptRef | null           // the selected library prompt if it resolves, content = system_prompt ?? content
    defaultText: string | null | undefined          // systemPromptForNonRagOption()
  }
  export type InstructionsSummary = {
    kind: InstructionsSourceKind
    title: string | null        // template/library title, else null
    edited: boolean             // typed text differs (trimmed) from the template/library text
    text: string                // what the box shows = the instructions this chat sends (default excluded)
    revertText: string | null   // template/library text when edited, else null
    defaultSentFirst: boolean   // default is non-empty, no library resolves, and kind is not "default"
  }
  export function describeInstructions(input: DescribeInstructionsInput): InstructionsSummary
  export type InstructionsDraft = { text: string; templateId: string | null; libraryId: string | null }
  export type InstructionsWrite = { selectedSystemPrompt: string | null; systemPrompt: string; systemPromptTemplateId: string | null }
  export function resolveInstructionsSave(draft: InstructionsDraft, library: InstructionsPromptRef | null): InstructionsWrite
  ```

Rules for `describeInstructions`. They are checked in order, and they mirror `normalChatMode.ts:687-727`:
1. If there is typed text and a template, the result is `template`, and it is `edited` when the trimmed texts differ.
2. Otherwise, typed text with a library prompt gives `library` with `edited: true`.
3. Otherwise, typed text gives `typed`.
4. With no typed text, a library prompt gives `library`, and `text` is the library text.
5. Otherwise, a non-empty default gives `default` with `text: ""`.
6. Otherwise the result is `none`.

Rules for `resolveInstructionsSave`:
1. A blank `text` gives `{null, "", null}`.
2. A library prompt with unchanged text gives `{libraryId, "", null}`.
3. A library prompt with changed text gives `{libraryId, text, null}`.
4. A template gives `{null, text, templateId}`, whether or not the text was edited.
5. Otherwise the result is `{null, text, null}`.

- [ ] **Step 1: Write the failing tests**

```ts
const research = { id: "research", title: "Research assistant", content: "Cite sources." }
const brief = { id: "p1", title: "Research brief", content: "Be brief." }

it("names an unedited template", () => {
  expect(describeInstructions({ typedText: "Cite sources.", templateId: "research", template: research, library: null, defaultText: "" }))
    .toEqual({ kind: "template", title: "Research assistant", edited: false, text: "Cite sources.", revertText: null, defaultSentFirst: false })
})
it("marks an edited template and offers its text back", () => {
  const s = describeInstructions({ typedText: "Cite sources. Be terse.", templateId: "research", template: research, library: null, defaultText: "" })
  expect(s).toMatchObject({ kind: "template", edited: true, revertText: "Cite sources." })
})
it("shows a library prompt's own text when nothing is typed", () => {
  expect(describeInstructions({ typedText: "", templateId: null, template: null, library: brief, defaultText: "Default." }))
    .toEqual({ kind: "library", title: "Research brief", edited: false, text: "Be brief.", revertText: null, defaultSentFirst: false })
})
it("treats typed text over a library prompt as an edit of it", () => {
  expect(describeInstructions({ typedText: "Be very brief.", templateId: null, template: null, library: brief, defaultText: "" }))
    .toMatchObject({ kind: "library", edited: true, text: "Be very brief.", revertText: "Be brief." })
})
it("says the default is sent first under typed text", () => {
  expect(describeInstructions({ typedText: "Answer in French.", templateId: null, template: null, library: null, defaultText: "Default." }))
    .toMatchObject({ kind: "typed", defaultSentFirst: true })
})
it("names the default when nothing else is set", () => {
  expect(describeInstructions({ typedText: "", templateId: null, template: null, library: null, defaultText: "Default." }))
    .toMatchObject({ kind: "default", text: "", defaultSentFirst: false })
})
it("treats a missing library prompt as not selected", () => {
  expect(describeInstructions({ typedText: "", templateId: null, template: null, library: null, defaultText: "" }).kind).toBe("none")
})
it("an empty box clears everything", () => {
  expect(resolveInstructionsSave({ text: "  ", templateId: "research", libraryId: "p1" }, brief))
    .toEqual({ selectedSystemPrompt: null, systemPrompt: "", systemPromptTemplateId: null })
})
it("keeps an unedited library prompt as a selection", () => {
  expect(resolveInstructionsSave({ text: "Be brief.", templateId: null, libraryId: "p1" }, brief))
    .toEqual({ selectedSystemPrompt: "p1", systemPrompt: "", systemPromptTemplateId: null })
})
it("saves an edited library prompt as typed text over the selection", () => {
  expect(resolveInstructionsSave({ text: "Be very brief.", templateId: null, libraryId: "p1" }, brief))
    .toEqual({ selectedSystemPrompt: "p1", systemPrompt: "Be very brief.", systemPromptTemplateId: null })
})
it("keeps the template id on an edited template", () => {
  expect(resolveInstructionsSave({ text: "Cite sources. Be terse.", templateId: "research", libraryId: null }, null))
    .toEqual({ selectedSystemPrompt: null, systemPrompt: "Cite sources. Be terse.", systemPromptTemplateId: "research" })
})
```

- [ ] **Step 2: Run** `bunx vitest run src/components/Option/Playground/__tests__/instructions-state.test.ts`. Expected: FAIL, because the module does not exist.
- [ ] **Step 3: Implement** both functions in `instructions-state.ts`, following the rules above. They must be pure, with no imports from stores.
- [ ] **Step 4: Run** the same command. Expected: PASS (11 tests).
- [ ] **Step 5: Commit** `feat(chat): decide what the Instructions sheet shows and saves`.

### Task 2: The Instructions sheet

**Files:**
- Create: `apps/packages/ui/src/components/Option/Playground/InstructionsSheet.tsx`
- Modify: `apps/packages/ui/src/assets/locale/en/playground.json` and `apps/packages/ui/src/public/_locales/en/playground.json` (new `instructions` section / `instructions_*` keys)
- Test: `apps/packages/ui/src/components/Option/Playground/__tests__/InstructionsSheet.test.tsx`

**Interfaces:**
- Consumes: Task 1's `describeInstructions`, `resolveInstructionsSave`, `InstructionsDraft`, `InstructionsWrite`, `InstructionsPromptRef`. `PROMPT_TEMPLATES` and `getPromptTemplateById` from `SystemPromptTemplates.tsx`. `Prompt` from `db/dexie/types` and `matchesLocalPromptSearch` from `components/Common/prompt-select-library`.
- Produces:
  ```ts
  export type InstructionsSheetProps = {
    open: boolean
    onClose: () => void
    current: { typedText: string; templateId: string | null; libraryId: string | null }
    libraryPrompts: Prompt[]          // local, owned, is_system === true
    defaultText: string
    formattingGuideOn: boolean
    onSave: (write: InstructionsWrite) => void
    renderImprove?: (draft: { text: string; setText: (next: string) => void }) => React.ReactNode   // Task 3
  }
  export const InstructionsSheet: React.FC<InstructionsSheetProps>
  ```

Behaviour:
- **Draft.** When the sheet opens, it builds an `InstructionsDraft` from `current`. The box starts with `describeInstructions(...).text`. Nothing is written until Save, which calls `onSave(resolveInstructionsSave(draft, library))` and then `onClose()`. Cancel and the × only close.
- **Header and source line.** The title is "Instructions for this chat". Under it is a badge "In use", then one of:
  - "Template · {title}"
  - "Library · {title}"
  - "Typed"
  - "Default"
  - "None"

  "(edited)" follows when edited. A link "Revert to template" or "Revert to library prompt" appears when `revertText` is set, and it puts `revertText` in the box. The line is recomputed from the draft, so it updates as the user types.
- **Below the box.**
  - "Also sent first: your default instructions" when `defaultSentFirst`.
  - "Also sent: Markdown formatting guide · set in Tools" when `formattingGuideOn`.
- **Tabs.** "Templates · {n}" lists `PROMPT_TEMPLATES` and "My library · {n}" lists `libraryPrompts`. One search box, "Search instructions", filters both tabs:
  - templates by title, description and tags
  - library prompts with `matchesLocalPromptSearch`

  `{n}` is the filtered count.
- **Rows.** Each row shows the title, a one-line description (library rows show the first line of their text) and an always-visible button:
  - "Use" sets the draft to `{text, templateId, libraryId}` for that row. A library row's text is `system_prompt ?? content`.
  - The row matching the draft's `templateId` or `libraryId` shows "In use", disabled.
- **Empty library.** "No saved instructions yet. Save a system prompt on the Prompts page."
- **Footer.** `renderImprove?.(...)` sits on the left; Cancel and Save sit on the right.

- [ ] **Step 1: Write the failing tests.** Render with `current = { typedText: "Cite sources.", templateId: "<a real PROMPT_TEMPLATES id>", libraryId: null }` and assert each behaviour:
  - `"shows the template in use and its text"`: the source line reads `Template · <title>` and the textbox value is `"Cite sources."`.
  - `"marks edits and reverts to the template"`: typing extra text shows `(edited)`. Clicking "Revert to template" restores the template content.
  - `"uses a library prompt and saves it as a selection"`: switch to "My library" and click "Use" on `{ id: "p1", title: "Research brief", content: "Be brief.", is_system: true }`. Save, and expect `onSave` called with `{ selectedSystemPrompt: "p1", systemPrompt: "", systemPromptTemplateId: null }`.
  - `"Cancel writes nothing after Use and edits"`: Use, type, Cancel. `onSave` is not called and `onClose` is called.
  - `"searches both tabs"`: with the library prompt `{ id: "z1", title: "Zebra notes", content: "Stripes.", is_system: true }`, typing `"zebra"` makes the tab labels read `Templates · 0` and `My library · 1`.
  - `"keeps Use visible and marks the one in use"`: every row has a visible "Use" or "In use" button, with no hover needed.
  - `"says what else is sent"`: with `defaultText: "D"` and `formattingGuideOn: true` (and typed text), both "Also sent" lines are present.
- [ ] **Step 2: Run** `bunx vitest run src/components/Option/Playground/__tests__/InstructionsSheet.test.tsx`. Expected: FAIL, because the module does not exist.
- [ ] **Step 3: Implement** `InstructionsSheet`. Use antd `Modal`, as `SystemPromptTemplatesModal` does, with the copy above under `playground:instructions.*`. Add the keys to both catalogs.
- [ ] **Step 4: Run** the test file. Expected: PASS. Also run `node scripts/check-chat-notes-copy.mjs origin/dev`. Expected: exit 0.
- [ ] **Step 5: Commit** `feat(chat): Instructions sheet with templates, library, search and revert`.

### Task 3: Improve instructions inside the sheet

**Files:**
- Create: `apps/packages/ui/src/components/Option/Playground/InstructionsImprove.tsx`
- Test: `apps/packages/ui/src/components/Option/Playground/__tests__/InstructionsImprove.test.tsx`

**Interfaces:**
- Consumes: `usePromptAssist`, `PromptTargetAdapter` (`components/Common/PromptAssist/usePromptAssist.ts`), `PromptAssistMenu`, `PromptAssistPanel`, and `captureSystemPromptOverrideSnapshot`/`restoreSystemPromptOverrideSnapshot` from `components/Common/system-prompt-utils`. Task 2's `renderImprove` slot.
- Produces:
  ```ts
  export type InstructionsImproveProps = {
    text: string
    setText: (next: string) => void
    contextKey: string                                    // `${promptAssistContextKey}:instructions`
    readActiveRoute: () => PromptImproveModelSelection
    limits: PromptImprovementLimits | null
  }
  export const InstructionsImprove: React.FC<InstructionsImproveProps>
  ```

Mirror PromptSelect's "Edit system prompt" assist wiring (`PromptSelect.tsx:312-357` for the adapter and hook, `:1304-1316` for the menu, `:1377-1387` for the panel), with these differences:
- The adapter is `target: "system"`.
- It reads `text`, and `apply` and `restoreUndo` call `setText`, so a candidate lands in the sheet's draft, not in the store.
- `surfaceOpen` is true while the sheet is mounted.
- The button is labelled "Improve instructions".

- [ ] **Step 1: Write the failing tests**, with the prompt-improvement service mocked as in `PromptAssist/__tests__/usePromptAssist.test.*`:
  - `"applies an improved candidate to the sheet's text"`: Improve, then accept. `setText` is called with the candidate text.
  - `"Cancel after Improve writes nothing"`: render `InstructionsSheet` with `renderImprove={(d) => <InstructionsImprove {...d} …/>}`, improve, accept, then Cancel. `onSave` is not called.
- [ ] **Step 2: Run** `bunx vitest run src/components/Option/Playground/__tests__/InstructionsImprove.test.tsx`. Expected: FAIL, because the module does not exist.
- [ ] **Step 3: Implement** `InstructionsImprove`.
- [ ] **Step 4: Run** the test file plus `src/components/Common/PromptAssist`. Expected: PASS.
- [ ] **Step 5: Commit** `feat(chat): Improve instructions inside the Instructions sheet`.

### Task 4: The sheet replaces the System prompts window on /chat

**Files:**
- Create: `apps/packages/ui/src/utils/instructions-events.ts`
- Modify:
  - `components/Option/Playground/PlaygroundForm.tsx`: mount the sheet, add an `OPEN_INSTRUCTIONS_EVENT` listener next to the `OPEN_ACTOR_SETTINGS_EVENT` effect, add the save writer, and pass `onOpenInstructions` (replacing `rolePlayActions.onOpenSystemPrompts`; see :7375-7377)
  - `components/Option/Playground/ComposerToolbar.tsx`: the button at :795-804 becomes "Instructions" with `data-testid="composer-instructions-button"` and calls `onOpenInstructions`; delete `systemPromptsOpen` (:281) and the `SystemPromptTemplatesModal` instance (:527-536)
  - `components/Option/Playground/Playground.tsx`: cockpit item :3340-3352 and rail button :3966-3976
  - `components/Option/Playground/playground-cockpit-actions.ts`: :104-110
  - both `playground.json` catalogs (`cockpit.prompt` becomes "Instructions", `cockpit.selectPrompt` becomes "Edit instructions", and a new `composer.instructions`)
- Tests:
  - `__tests__/PlaygroundForm.role-play-starter.integration.test.tsx` (add cases)
  - `ComposerToolbar.customize.test.tsx:216-229`
  - `ComposerToolbar.role-play-mobile.test.tsx:183`
  - `ComposerToolbar.test.tsx` (System prompts modal mock :72-73)
  - CC-08
  - e2e `apps/tldw-frontend/e2e/smoke/composer-calm.spec.ts:114`
  - e2e `apps/tldw-frontend/e2e/workflows/chat-cockpit.real-server.spec.ts:2002-2004, :2191-2192, :2211, :2481-2482`

**Interfaces:**
- Consumes: Tasks 1-3.
- Produces:
  - `export const OPEN_INSTRUCTIONS_EVENT = "tldw:open-instructions"`
  - `export function dispatchOpenInstructions(detail?: { source?: string }): void`
  - ComposerToolbar prop `onOpenInstructions: () => void`

PlaygroundForm feeds the sheet as follows:
- `current` comes from `useStoreChatModelSettings` (`systemPrompt`, `systemPromptTemplateId`) and `selectedSystemPrompt`.
- `libraryPrompts` is the data from `usePromptInventory("playgroundStartupPromptLibrary")` (:837), filtered to owned `is_system` prompts.
- `library` resolves the selected id against that list. A missing id gives `null`.
- `defaultText` comes from `useQuery(["instructionsDefault"], systemPromptForNonRagOption, { enabled: open })`.
- `formattingGuideOn` comes from `useStorage(PLAYGROUND_APPEND_FORMATTING_GUIDE_PROMPT_STORAGE_KEY, false)`.

The save writer applies an `InstructionsWrite` in this order:
1. `setSelectedSystemPromptForComposer(write.selectedSystemPrompt ?? undefined)`
2. `setSystemPrompt(write.systemPrompt)`
3. `updateChatModelSettings({ systemPromptTemplateId: write.systemPromptTemplateId ?? undefined })`

The order matters because the composer setter clears the typed text and the template id.

- [ ] **Step 1: Write the failing tests** in the role-play-starter integration file. Mock `InstructionsSheet` only if the real one is too heavy; prefer the real one.
  - `"opens Instructions from Tools and saves a template"`: click `composer-instructions-button`, Use a template, Save. The store holds `systemPrompt` = the template content, `systemPromptTemplateId` = its id, and `selectedSystemPrompt` = null.
  - `"Save with an empty box stops the library prompt"`: start with `selectedSystemPrompt: "p1"`, clear the box, Save. Expect `selectedSystemPrompt` null and `systemPrompt` "".
  - `"opens on a dangling library id without crashing"`: `selectedSystemPrompt: "missing"`. The sheet opens and the source line reads "None".
  - `"opens Instructions from the window event"`: `dispatchOpenInstructions()` opens the sheet.
  - CC-08 gets the new case `"keeps the system prompt in one Instructions home"`: Tools has a button named "Instructions", and no button named "System prompts".
- [ ] **Step 2: Run** the role-play-starter file and CC-08. Expected: the new cases FAIL.
- [ ] **Step 3: Implement** the wiring:
  - Cockpit: change `openPromptSelector` in `playground-cockpit-actions.ts` to `dispatchOpenInstructions({ source: "playground-cockpit" })` and rename it `openInstructions`. Update the copy.
  - Update the ComposerToolbar tests that clicked "System prompts" so they click "Instructions".
  - Update the e2e locators: "System prompts" becomes "Instructions". Cockpit flows that expected the placeholder "Search prompts..." now expect the dialog "Instructions for this chat", and `:2211` expects "Instructions".
- [ ] **Step 4: Run** `bunx vitest run src/components/Option/Playground/__tests__/PlaygroundForm.role-play-starter.integration.test.tsx src/components/Option/Playground/__tests__/composer-one-name-one-home.test.tsx src/components/Option/Playground/__tests__/ComposerToolbar src/components/Option/Playground/__tests__/Playground.cockpit-controls.test.tsx`. Expected: PASS, apart from the 13 pre-existing cockpit-controls failures recorded in Stage 1.
- [ ] **Step 5: Commit** `feat(chat): Instructions sheet replaces the System prompts window`.

### Task 5: PromptSelect gets an opt-in message-only mode

**Files:**
- Modify: `apps/packages/ui/src/components/Common/PromptSelect.tsx`: Props (:69-84), menu groups (:992-1084), `applyServerPrompt` (:554-650), the Dropdown trigger (:1209-1282)
- Test: `apps/packages/ui/src/components/Common/__tests__/PromptSelect.message-variant.test.tsx`

**Interfaces:**
- Produces two new optional Props:
  ```ts
  variant?: "all" | "message"   // default "all" = today's behaviour
  anchor?: React.ReactElement   // when set: the Dropdown wraps <span className="inline-flex">{anchor}</span>,
                                // trigger={[]} (opened only by OPEN_PROMPT_SELECT_EVENT), and the book IconButton is not rendered
  ```

In `variant="message"` mode, the menu changes as follows:
- It lists every saved prompt: Favorites, then all local prompts under "Saved prompts" (`promptSelect.savedPrompts`), then server-only prompts.
- It drops the "System prompts" group and the edit and clear instruction actions.
- `activeKey` is unset.

Choosing a prompt in this mode calls only `setSelectedQuickPrompt`:
- For a local prompt, with `user_prompt?.trim() ? user_prompt : (system_prompt ?? content)`.
- For a server prompt:
  - `application.kind === "system"` gives `application.userContent ?? <its system text>`, with no `upsertServerLibraryPromptCopy` and no `setSelectedSystemPrompt`.
  - Otherwise it gives `application.content`.

All existing revision and ownership guards stay.

- [ ] **Step 1: Write the failing tests:**
  - `"message variant lists every saved prompt and no instruction actions"`: no "System prompts" group and no "Edit system prompt". A local system prompt appears under "Saved prompts".
  - `"message variant inserts a system prompt's text as the message and never selects it"`: `setSelectedQuickPrompt` is called with its text and `setSelectedSystemPrompt` is not called.
  - `"message variant inserts a server system prompt without copying it into the library"`: `upsertServerLibraryPromptCopy` is not called.
  - `"anchor mode renders the anchor, no book button, and opens on the event"`: `queryByTestId("chat-prompt-select")` is null, and `dispatchOpenPromptSelect({ search: "brief" })` opens it with the search filled.
  - `"default variant keeps the instruction groups and actions"`: the "System prompts" group and "Edit system prompt" are present. This is the side panel's guard.
- [ ] **Step 2: Run** `bunx vitest run src/components/Common/__tests__/PromptSelect.message-variant.test.tsx`. Expected: the first four FAIL and the fifth PASSES.
- [ ] **Step 3: Implement** the two props. Keep every existing branch for `variant !== "message"` byte-for-byte where possible.
- [ ] **Step 4: Run** `bunx vitest run src/components/Common/__tests__/PromptSelect src/components/Sidepanel`. Expected: PASS, with any failures identical to the base commit.
- [ ] **Step 5: Commit** `feat(prompts): message-only PromptSelect mode for inserting saved prompts`.

### Task 6: Insert saved prompt in the paperclip menu and `/prompt`; the Prompt picker leaves Tools

**Files:**
- Modify:
  - `components/Option/Playground/PlaygroundSendControl.tsx`: `PlaygroundAttachmentButton` gets the prop `onInsertSavedPrompt?: () => void` and the menu item "Insert saved prompt…" with the hint "/prompt", after "Attach document" and before the divider (:56-92)
  - `PlaygroundForm.tsx`: wrap `attachmentButton` (:6036-6047) in `<PromptSelect variant="message" anchor={attachmentButton} …/>`, and pass `onInsertSavedPrompt`, which closes the attach menu and calls `dispatchOpenPromptSelect({ source: "attachment-menu", returnFocusSelector: "#textarea-message" })`
  - `ComposerToolbar.tsx`: delete `promptSelectControl` (:436-475, rendered :793) and the `OPEN_PROMPT_SELECT_EVENT` listener (:266-278)
  - `hooks/playground/useSlashCommands.ts:218-237`: the label becomes "Insert saved prompt" (`composer.slashPrompt`); the action is unchanged
  - `tutorials/definitions/playground.ts`: any step that targets `chat-prompt-select` on /chat now targets `composer-instructions-button`
  - both catalogs
- Tests:
  - `ComposerToolbar.test.tsx` (:422, :477, :495, :551)
  - `ComposerToolbar.customize.test.tsx` (:535-571)
  - `Playground.slash-commands.integration.test.tsx` (:210, :223, :257)
  - `tutorials/__tests__/p1-target-contracts.test.ts:143`
  - CC-08
  - e2e `composer-calm.spec.ts:114`, `chat-cockpit.real-server.spec.ts:927-931`, `prompt-improvement.spec.ts:446-460`, `single-text-recipes.spec.ts:426-470`

**Interfaces:**
- Consumes: Task 5's `variant` and `anchor`; Task 4's `composer-instructions-button`.

- [ ] **Step 1: Write the failing tests:**
  - In `Playground.slash-commands.integration.test.tsx`, `"/prompt inserts through the review and keeps instructions"`: start with `selectedSystemPrompt: "p1"` and the draft "Hello". Run `/prompt brief` and pick "Research brief". The Overwrite / Append review appears; choose Append. The draft is "Hello\n\nBe brief." and `selectedSystemPrompt` is still "p1".
  - In the PlaygroundSendControl tests (create `__tests__/PlaygroundSendControl.insert-prompt.test.tsx` if none fits), `"offers Insert saved prompt in the attach menu"`: open the "More attachments" menu and click "Insert saved prompt…". `onInsertSavedPrompt` is called.
  - CC-08 gets `"inserts saved prompts from the attach menu, not from Tools"`: the attach menu has "Insert saved prompt…", and the Tools region contains no `chat-prompt-select`.
- [ ] **Step 2: Run** those three files. Expected: the new cases FAIL.
- [ ] **Step 3: Implement** the wiring.
  - Rewrite the ComposerToolbar tests that asserted PromptSelect props or event-reveal: the picker is no longer in Tools, so the event-reveal cases are deleted.
  - Update the e2e locators: the core-controls check expects the Instructions button instead of `chat-prompt-select`.
  - `prompt-improvement` and `single-text-recipes` reach Improve through Instructions › Improve instructions.
- [ ] **Step 4: Run** `bunx vitest run src/components/Option/Playground src/hooks/playground src/tutorials src/components/Common/__tests__/PromptSelect`. Expected: PASS, apart from the pre-existing failures named in Stage 1.
- [ ] **Step 5: Commit** `feat(chat): Insert saved prompt moves to the attach menu and /prompt`.

### Task 7: Chat settings links to Instructions on /chat

**Files:**
- Modify:
  - `components/Common/Settings/tabs/ConversationTab.tsx:856-906`: new optional prop `onOpenInstructions?: () => void`; when set, the "Model default system prompt" field is replaced by the text "This chat's instructions are set in Instructions." and a button "Edit in Instructions"
  - `components/Common/Settings/CurrentChatModelSettings.tsx`: pass the prop through
  - `PlaygroundForm.tsx`: on the instance /chat opens from "Chat settings", pass `() => { setOpenModelSettings(false); dispatchOpenInstructions({ source: "chat-settings" }) }`. Check whether `Layouts/Layout.tsx`'s instance is the one /chat shows; pass it there instead if so.
- Test: `components/Common/__tests__/ConversationTab.instructions-link.test.tsx`

- [ ] **Step 1: Write the failing tests:**
  - `"links to Instructions instead of a second prompt box when asked"`: with `onOpenInstructions`, there is no textbox labelled "Model default system prompt", and clicking "Edit in Instructions" calls the prop.
  - `"keeps the prompt box without the link"`: the side-panel path is unchanged.
- [ ] **Step 2: Run** the new test file. Expected: the first case FAILS.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run** the new file plus `src/components/Common/Settings` and `src/components/Common/__tests__/ConversationTab*`. Expected: PASS, with failures identical to the base.
- [ ] **Step 5: Commit** `feat(chat): Chat settings sends instruction edits to the Instructions sheet`.

### Task 8: Role-play setup's Behavior becomes a link to Instructions

**Files:**
- Modify: `components/Option/Playground/RolePlaySetupDrawer.tsx`
  - Behavior button :1272-1284: now shows `beforeState.behavior?.title ?? "Default"` and a button "Edit in Instructions" calling the new prop `onEditInstructions: () => void`
  - "Clear behavior" :1403-1407: deleted
  - template modal :1448-1452: deleted
  - `stagedBehaviorTemplate`, `clearBehavior` and `handleBehaviorTemplateSelect`: deleted
  - `handleApply` :888-896: no longer sets `behaviorTemplate` or `clearBehavior`; keep the optional payload fields, because saved setups still carry behavior
- Modify: `PlaygroundForm.tsx` to pass `onEditInstructions={() => dispatchOpenInstructions({ source: "role-play-setup" })}`. The sheet opens over the drawer, and Save updates `beforeState` live.
- Tests: `RolePlaySetupDrawer.test.tsx` :554, :825, :865, :1122, :1151

- [ ] **Step 1: Write the failing test** `"sends behavior edits to Instructions"`: the drawer shows the current behavior title, has no "Choose behavior template" button, and "Edit in Instructions" calls `onEditInstructions`.
- [ ] **Step 2: Run** `bunx vitest run src/components/Option/Playground/__tests__/RolePlaySetupDrawer.test.tsx`. Expected: the new case FAILS.
- [ ] **Step 3: Implement.** Rewrite the old cases:
  - :825 drops the Clear-behavior part.
  - :865 stages only the generation style.
  - :1151 saves `beforeState.behavior` with `currentSystemPrompt` as its text.
  - :1122 is unchanged.
- [ ] **Step 4: Run** `bunx vitest run src/components/Option/Playground/__tests__/RolePlaySetupDrawer src/components/Option/Playground/__tests__/PlaygroundForm.role-play-starter.integration.test.tsx`. Expected: PASS.
- [ ] **Step 5: Commit** `feat(chat): role-play Behavior edits happen in Instructions`.

### Task 9: Close the stage

- [ ] **Step 1:** Run the wider suite on the branch and on its base (`344970da3c`) in a scratch worktree:
  - Areas: `src/components/Option/Playground`, `src/components/Option/Prompt`, `src/components/Common`, `src/models`, `src/hooks`, `src/components/Layouts`, `src/components/Sidepanel`, `src/tutorials`.
  - Command: `bunx vitest run <areas> --reporter=json`.

  Expected: no failing test that does not also fail on the base.
- [ ] **Step 2:** ESLint on every changed `.ts`/`.tsx` file, `tsc --noEmit --project tsconfig.json` in `apps/packages/ui` (same errors as the base), and the copy check. Expected: clean, same errors as the base, exit 0.
- [ ] **Step 3:** Push `feat/chat-composer-tools-instructions` and open a PR to `dev` titled "feat(chat): Instructions sheet and Insert saved prompt (stage 2)". The body says it lands after #4636, links the spec and this plan, and lists the "Calls made" section. Do not arm it.
