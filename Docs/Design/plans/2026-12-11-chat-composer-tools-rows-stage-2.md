# Chat composer Tools, Stage 2: Instructions sheet and Insert saved prompt

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** One Instructions sheet replaces every /chat control that writes the system prompt, and inserting a saved prompt into the message moves to the paperclip menu and `/prompt`.

**Architecture:**
- Two pure functions in a new `instructions-state.ts` decide what the sheet shows and what Save writes. They reuse the existing override rules in `components/Common/system-prompt-utils.ts` and follow the send logic in `hooks/chat-modes/normalChatMode.ts:687-727`, which is unchanged.
- A new `InstructionsSheet.tsx` (antd `Modal`) is mounted by `PlaygroundForm` only while it is open, and is opened by a new window event. It writes only through the store setters PlaygroundForm already wraps.
- "Insert saved prompt" reuses `PromptSelect` through an opt-in message-only mode, so its guarded server-prompt path is not copied.
- Every shared component keeps today's behaviour when the new props are absent, so the extension side panel is untouched.

**Tech Stack:** React 18, antd 6.2, zustand, @tanstack/react-query v5 (object-form `useQuery`), i18next, Vitest + Testing Library, Playwright (e2e locators only).

**Spec:** `Docs/Design/2026-12-11-chat-composer-tools-rows-design.md`. The relevant parts are:
- "Instructions sheet (mockup 2)"
- "Moved out of the panel (mockup 3)"
- "Resolved during the builder review" 3-4
- "Stages" 2

Mockups: `Docs/Design/assets/chat-composer-tools-rows/2-instructions.png` and `3-moved-out.png`.

**Branch:** `feat/chat-composer-tools-instructions`, cut from `feat/chat-composer-tools-rows` (PR #4636). Its PR targets `dev` and lands after #4636.

**Plan review:** a fresh reviewer checked the first draft of this plan against the source. Its five blocking findings and ten "should change" findings are folded in below:
- the library lookup
- system-prompt recipes
- the Chat settings writer
- the shared Tools listener
- modal stacking
- the anchor approach
- message-mode guards
- test feasibility
- mocks
- server-only prompts
- the title
- focus

## Global Constraints

- Copy goes through the i18next catalog (`apps/packages/ui/src/assets/locale/en/*.json`, nested keys) **and** the extension catalog (`apps/packages/ui/src/public/_locales/en/*.json`, flat `section_key: {message}` keys). `node scripts/check-chat-notes-copy.mjs origin/dev` (run from `apps/packages/ui`) must exit 0.
- CC-08 (`components/Option/Playground/__tests__/composer-one-name-one-home.test.tsx`) gets a case for each home this stage moves, in the task that moves it.
- The extension side panel must keep working unchanged. `PromptSelect`, `CurrentChatModelSettings`/`ConversationTab` and `QuickPromptInsertionReview` are shared: every new prop is optional, and omitting it gives today's behaviour.
- No backend changes.
- Spec anti-goals: losing typed instructions, saved prompts or settings while moving controls, and having two controls for one setting.
- Tests: `bunx vitest run <file>` from `apps/packages/ui`.
- ESLint, from `apps/`: `tldw-frontend/node_modules/.bin/eslint --quiet --config tldw-frontend/eslint.config.mjs --suppressions-location tldw-frontend/eslint-suppressions.packages-ui.json <absolute files>`.
- Known failures: compare every red test against the base commit `344970da3c`. A failure is pre-existing only if it also fails there.
- Commits end with `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`. Never use `--no-verify`. The PR is opened, not armed.

## Calls made for this stage (beyond the spec)

1. **No character-chat note.** The spec says the sheet notes "Sent after Ada's character prompt", but the code does otherwise:
   - In saved character chats, the server *replaces* the character's prompt with the request's system messages (`chat_service.py:3547-3560`).
   - In other chats with a character, the instructions go before the character overlay.

   Stage 3, which owns the character, words the true note.
2. **The sheet is titled "Instructions", not "Instructions for this chat", until Stage 4.** Typed text is stored per model and the library selection is global, so "this chat" would be false.
3. **The default prompt is shown as "Also sent first", not in the box.** With no library prompt, the default (`systemPromptForNonRagOption`) and the typed text are both sent, default first. Putting the default in the editable box would send it twice.
4. **The formatting guide line says "set in Tools" until Stage 4** moves that toggle to Settings.
5. **An empty box on Save means no instructions**, which also stops a library prompt. This is the sheet's only way to deselect one.
6. **The sheet never touches the message draft.** Using a library prompt that also has a message part no longer fills the draft, as PromptSelect did. That part is reachable through Insert saved prompt.
7. **Insert saved prompt inserts the prompt's message text, or its main text when it has none.** This is the Prompts page's "Use in chat" message rule. It never touches the instructions.
8. **The cockpit's prompt item reads "Instructions" and its action reads "Edit instructions"**, and both open the sheet. This is a copy fix, so the cockpit does not contradict the panel.
9. **Dropped from the old System prompts window:** the template category tabs (search covers them) and "Copy prompt" (the box is selectable). The mockup's "NEW" badge is skipped too.
10. **Save writes the same stores as today.** Making instructions belong to the chat is Stage 4's lifetimes work.

## Review Focus

1. **A selected library prompt the sheet cannot see yet, or at all.** Cases: a non-`is_system` prompt with `system_prompt` set, a lookup still pending, and a deleted id. The sheet must show what is actually sent. Save must neither clear a working selection nor run before the lookup resolves.
   - Task 4: "keeps a non-system library prompt selected on an unchanged Save", "disables Save until the library prompt resolves", "opens on a dangling library id without crashing".
2. **Cancel after Use, typing, Revert, Improve or a recipe.** Nothing may be written.
   - Task 2: "Cancel writes nothing after Use and edits".
   - Task 3: "Cancel after Improve or a recipe writes nothing".
3. **Message-only picking must not change the instructions.** That includes picking the prompt that is currently the instructions, and a template in use, which would otherwise read "Typed".
   - Task 5: "message variant never changes the instructions".
4. **Inserting into a non-empty draft.** The Overwrite / Append review must still appear, and `/prompt <text>` pre-fills the search.
   - Task 6: "inserts through the review from the attach menu and keeps instructions" and "/prompt opens the message picker with its search".
5. **Leaving Chat settings for Instructions.** Unsaved Chat settings edits must still ask before they are discarded, and Chat settings must no longer write the prompt.
   - Task 8: "asks before discarding when leaving for Instructions" and "Save leaves the system prompt alone".

---

### Task 1: What the sheet shows and what Save writes

**Files:**
- Create: `apps/packages/ui/src/components/Option/Playground/instructions-state.ts`
- Test: `apps/packages/ui/src/components/Option/Playground/__tests__/instructions-state.test.ts`

**Interfaces:**
- Consumes: `normalizeSystemPromptOverrideValue` from `components/Common/system-prompt-utils.ts:59` (draft equal to the library text gives `""`).
- Produces:
  ```ts
  export type InstructionsSourceKind = "template" | "library" | "typed" | "default" | "none"
  export type InstructionsPromptRef = { id: string; title: string; content: string }
  export type DescribeInstructionsInput = {
    typedText: string | null | undefined      // useStoreChatModelSettings.systemPrompt
    template: InstructionsPromptRef | null    // the template named by systemPromptTemplateId, content = template.content
    library: InstructionsPromptRef | null     // the selected prompt as sending resolves it: getPromptById(id), content = system_prompt ?? content
    defaultText: string | null | undefined    // systemPromptForNonRagOption()
  }
  export type InstructionsSummary = {
    kind: InstructionsSourceKind
    title: string | null       // template/library title, else null
    edited: boolean            // typed text is set and !== the template/library text (exact compare, as resolveEffectiveSystemPromptState does)
    text: string               // what the box shows: the instructions this chat sends, excluding the default
    revertText: string | null  // template/library text when edited, else null
    defaultSentFirst: boolean  // default non-empty && no library && kind !== "default"
  }
  export function describeInstructions(input: DescribeInstructionsInput): InstructionsSummary
  export type InstructionsDraft = { text: string; templateId: string | null; libraryId: string | null }
  export type InstructionsWrite = { selectedSystemPrompt: string | null; systemPrompt: string; systemPromptTemplateId: string | null }
  export function resolveInstructionsSave(draft: InstructionsDraft, library: InstructionsPromptRef | null): InstructionsWrite
  ```

`describeInstructions` applies these rules in order. "Typed" means a non-empty trimmed `typedText`.
1. Typed text with a template gives `template`.
2. Otherwise, typed text with a library prompt gives `library`, and the result is edited only if the text differs.
3. Otherwise, typed text gives `typed`.
4. With no typed text, a library prompt gives `library`, and `text` is the library text.
5. Otherwise, a non-empty default gives `default` with `text: ""`.
6. Otherwise the result is `none`.

`resolveInstructionsSave` applies these rules:
1. Blank text gives `{null, "", null}`.
2. A library prompt gives `{libraryId, normalizeSystemPromptOverrideValue({draft: text, templateContent: library.content}), null}`.
3. A template gives `{null, text, templateId}`.
4. Otherwise the result is `{null, text, null}`.

- [ ] **Step 1: Write the failing tests**

```ts
const research = { id: "research", title: "Research assistant", content: "Cite sources." }
const brief = { id: "p1", title: "Research brief", content: "Be brief." }

it("names an unedited template", () => {
  expect(describeInstructions({ typedText: "Cite sources.", template: research, library: null, defaultText: "" }))
    .toEqual({ kind: "template", title: "Research assistant", edited: false, text: "Cite sources.", revertText: null, defaultSentFirst: false })
})
it("marks an edited template and offers its text back", () => {
  expect(describeInstructions({ typedText: "Cite sources. Be terse.", template: research, library: null, defaultText: "" }))
    .toMatchObject({ kind: "template", edited: true, revertText: "Cite sources." })
})
it("shows a library prompt's own text when nothing is typed", () => {
  expect(describeInstructions({ typedText: "", template: null, library: brief, defaultText: "Default." }))
    .toEqual({ kind: "library", title: "Research brief", edited: false, text: "Be brief.", revertText: null, defaultSentFirst: false })
})
it("does not call a restored copy of the library text an edit", () => {
  expect(describeInstructions({ typedText: "Be brief.", template: null, library: brief, defaultText: "" }))
    .toMatchObject({ kind: "library", edited: false, revertText: null })
})
it("treats different typed text over a library prompt as an edit of it", () => {
  expect(describeInstructions({ typedText: "Be very brief.", template: null, library: brief, defaultText: "" }))
    .toMatchObject({ kind: "library", edited: true, text: "Be very brief.", revertText: "Be brief." })
})
it("says the default is sent first under typed text", () => {
  expect(describeInstructions({ typedText: "Answer in French.", template: null, library: null, defaultText: "Default." }))
    .toMatchObject({ kind: "typed", defaultSentFirst: true })
})
it("names the default when nothing else is set", () => {
  expect(describeInstructions({ typedText: "", template: null, library: null, defaultText: "Default." }))
    .toMatchObject({ kind: "default", text: "", defaultSentFirst: false })
})
it("shows none when nothing resolves", () => {
  expect(describeInstructions({ typedText: "", template: null, library: null, defaultText: "" }).kind).toBe("none")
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
- [ ] **Step 3: Implement** both functions. They must be pure: no store imports.
- [ ] **Step 4: Run** the same command. Expected: PASS (12 tests).
- [ ] **Step 5: Commit** `feat(chat): decide what the Instructions sheet shows and saves`.

### Task 2: The Instructions sheet

**Files:**
- Create: `apps/packages/ui/src/components/Option/Playground/InstructionsSheet.tsx`
- Modify: both `playground.json` catalogs: a new `instructions` section in the i18next catalog, `instructions_*` keys in the extension catalog.
- Test: `apps/packages/ui/src/components/Option/Playground/__tests__/InstructionsSheet.test.tsx`

**Interfaces:**
- Consumes: Task 1. `PROMPT_TEMPLATES` and `getPromptTemplateById` (`SystemPromptTemplates.tsx`). `Prompt` (`db/dexie/types`). `matchesLocalPromptSearch` (`components/Common/prompt-select-library`).
- Produces:
  ```ts
  export type InstructionsSheetProps = {
    onClose: () => void                       // the parent mounts the sheet only while open
    current: { typedText: string; templateId: string | null; libraryId: string | null }
    library: InstructionsPromptRef | null     // the selected prompt as sending resolves it
    libraryResolving: boolean                 // Save is disabled while true
    libraryPrompts: Prompt[]                  // owned prompts with system text: system_prompt || (is_system ? content : "")
    defaultText: string
    formattingGuideOn: boolean
    onSave: (write: InstructionsWrite) => void | Promise<void>
    renderImprove?: (draft: { text: string; setText: (next: string) => void }) => React.ReactNode   // Task 3
    serverLibrary?: React.ReactNode           // Task 7 slot under "My library"
  }
  export const InstructionsSheet: React.FC<InstructionsSheetProps>
  ```

Behaviour:
- **Draft and Save.** On mount, the draft is built from `current` and the box holds `describeInstructions(...).text`. Save awaits `onSave(resolveInstructionsSave(draft, refFor(draft)))` and then calls `onClose()`. After a successful Save, if the saved text contains unresolved `{{variables}}` (`hasUnresolvedTemplateTokens`), show the same warning notification PromptSelect shows (`promptSelect.templateVariablesTitle`/`Desc`). Cancel and × only close.
- **Source line.** The title is "Instructions". The source line has an "In use" badge, then one of:
  - "Template · {title}"
  - "Library · {title}"
  - "Typed"
  - "Default"
  - "None"

  "(edited)" follows when edited. A link "Revert to template" or "Revert to library prompt" appears when `revertText` is set and puts `revertText` in the box. The line is recomputed from the draft as the user types.
- **Below the box.**
  - "Also sent first: your default instructions" when `defaultSentFirst`.
  - "Also sent: Markdown formatting guide · set in Tools" when `formattingGuideOn`.
- **Tabs and search.** "Templates · {n}" lists `PROMPT_TEMPLATES`. "My library · {n}" lists `libraryPrompts`, and `serverLibrary` is rendered under that list. One search box, "Search instructions", filters both: templates by title, description and tags, and library prompts with `matchesLocalPromptSearch`. `{n}` is the filtered count.
- **Rows.** Each row has a title, a one-line description (library rows use the first line of their system text) and an always-visible button. "Use" sets the draft from the row. The row matching the draft's `templateId` or `libraryId` shows "In use", disabled.
- **Empty library.** "No saved instructions yet. Save a system prompt on the Prompts page."
- **Footer.** `renderImprove?.(...)` sits on the left; Cancel and Save on the right.

- [ ] **Step 1: Write the failing tests.** Use a fixture from `PROMPT_TEMPLATES[0]`, `current = { typedText: <its content>, templateId: <its id>, libraryId: null }`.
  - `"shows the template in use and its text"`: the line reads `Template · <title>`, and the box value is the template's content.
  - `"marks edits and reverts to the template"`: appending text shows `(edited)`, and "Revert to template" restores the content.
  - `"uses a library prompt and saves it as a selection"`: on My library, Use `{ id: "p1", title: "Research brief", content: "Be brief.", is_system: true }`, then Save. `onSave` receives `{ selectedSystemPrompt: "p1", systemPrompt: "", systemPromptTemplateId: null }`.
  - `"Cancel writes nothing after Use and edits"`: Use, type, then Cancel. `onSave` is not called, and `onClose` is called.
  - `"searches both tabs"`: with the library prompt `{ id: "z1", title: "Zebra notes", content: "Stripes.", is_system: true }`, typing `"zebra"` gives `Templates · 0` and `My library · 1`.
  - `"keeps Use visible and marks the one in use"`: every row shows "Use" or "In use" without hovering.
  - `"says what else is sent"`: with typed text, `defaultText: "D"` and `formattingGuideOn: true`, both "Also sent" lines appear.
  - `"disables Save while the library prompt resolves"`: with `libraryResolving: true`, Save is disabled.
- [ ] **Step 2: Run** `bunx vitest run src/components/Option/Playground/__tests__/InstructionsSheet.test.tsx`. Expected: FAIL, because the module does not exist.
- [ ] **Step 3: Implement** with antd `Modal` (as `SystemPromptTemplatesModal` does) and the copy above under `playground:instructions.*`, in both catalogs.
- [ ] **Step 4: Run** the test file, then the copy check. Expected: PASS, and the copy check exits 0.
- [ ] **Step 5: Commit** `feat(chat): Instructions sheet with templates, library, search and revert`.

### Task 3: Improve instructions and system recipes inside the sheet

**Files:**
- Create: `apps/packages/ui/src/components/Option/Playground/InstructionsImprove.tsx`
- Test: `apps/packages/ui/src/components/Option/Playground/__tests__/InstructionsImprove.test.tsx`

**Interfaces:**
- Consumes:
  - From `components/Common/PromptAssist/`: `usePromptAssist`, `PromptTargetAdapter`, `PromptAssistMenu` (it requires `capability` and `modelSelection`; see `PromptAssistMenu.tsx:20-36`), `PromptAssistPanel`, and the lazy `PromptRecipeBuilder` with `target="system"`.
  - `useRecipePersistenceOwner`.
  - `captureSystemPromptOverrideSnapshot`/`restoreSystemPromptOverrideSnapshot`.
  - Task 2's `renderImprove` slot.
- Produces:
  ```ts
  export type InstructionsImproveProps = {
    text: string
    setText: (next: string) => void
    // the same prompt-assist inputs ComposerToolbar passes to PromptSelect today (ComposerToolbar.tsx:436-475)
    selectedModel?: string | null
    currentProvider?: string | null
    promptAssistContextKey?: string
    promptAssistBackendKey?: string | null
    promptAssistAuthorizationRevision?: string | null
    onSelectModel?: () => void
  }
  export const InstructionsImprove: React.FC<InstructionsImproveProps>
  ```

Mirror PromptSelect's "Edit system prompt" editor, with every target change landing in the sheet's draft (`setText`), never in the store:
- capabilities query and model selection
- adapter and hook: `:312-357`
- Undo recipe: `:763-799`
- menu, with Improve now / Review changes / Build from recipe: `:1304-1316`
- recipe builder: `:1336`
- panel: `:1377-1387`

The `contextKey` is `${promptAssistContextKey}:instructions`, and the button is labelled "Improve instructions".

- [ ] **Step 1: Write the failing tests**, mocking the services as `PromptSelect.system-prompt-modal.test.tsx:1681-2034` does:
  - `"applies an improved candidate to the sheet's text"`
  - `"applies a system recipe to the sheet's text and undoes it"`
  - `"Cancel after Improve or a recipe writes nothing"`: inside `InstructionsSheet`, `onSave` is not called.
- [ ] **Step 2: Run** `bunx vitest run src/components/Option/Playground/__tests__/InstructionsImprove.test.tsx`. Expected: FAIL, because the module does not exist.
- [ ] **Step 3: Implement** `InstructionsImprove`.
- [ ] **Step 4: Run** the file plus `src/components/Common/PromptAssist`. Expected: PASS.
- [ ] **Step 5: Commit** `feat(chat): Improve instructions and system recipes inside the sheet`.

### Task 4: The sheet replaces the System prompts window on /chat

**Files:**
- Create: `apps/packages/ui/src/utils/instructions-events.ts`
- Modify `components/Option/Playground/PlaygroundForm.tsx`:
  - mount `{instructionsOpen && <InstructionsSheet …/>}` (mounted only while open, which avoids antd portal stacking under the role-play drawer and gives a fresh draft every time)
  - add an `OPEN_INSTRUCTIONS_EVENT` listener next to the `OPEN_ACTOR_SETTINGS_EVENT` effect (:1367)
  - add the save writer
  - pass `onOpenInstructions`
- Modify `components/Option/Playground/ComposerToolbar.tsx`:
  - the button at :795-804 becomes "Instructions", with `data-testid="composer-instructions-button"`, and calls `onOpenInstructions`
  - delete `systemPromptsOpen` (:281) and the `SystemPromptTemplatesModal` instance (:527-536)
- Modify `components/Option/Playground/Playground.tsx` (cockpit item :3340-3352, rail button :3966-3976), `playground-cockpit-actions.ts:104-110`, `PlaygroundContextRail.tsx:309`, and both catalogs:
  - `cockpit.prompt` becomes "Instructions"
  - `cockpit.selectPrompt` becomes "Edit instructions"
  - "Clear prompt" becomes "Clear instructions"
  - new `composer.instructions`
  - at `PlaygroundContextRail.tsx:309`, under the existing "Instructions" section, show the source summary instead of a second "Instructions"
- Tests:
  - `PlaygroundForm.role-play-starter.integration.test.tsx` (add an `onOpenInstructions` button to `StubToolbar` :1229-1287; add `systemPromptForNonRagOption` to its `@/services/tldw-server` mock at :1618)
  - `ComposerToolbar.customize.test.tsx:216-229`
  - `ComposerToolbar.role-play-mobile.test.tsx:183`
  - `ComposerToolbar.test.tsx` (modal mock :72-73)
  - `playground-cockpit-actions.test.ts:159-177`
  - CC-08
  - e2e `composer-calm.spec.ts:114`
  - e2e `chat-cockpit.real-server.spec.ts:2002-2004, :2191-2192, :2211, :2481-2482`

**Interfaces:**
- Consumes: Tasks 1-3.
- Produces:
  - `export const OPEN_INSTRUCTIONS_EVENT = "tldw:open-instructions"`
  - `export function dispatchOpenInstructions(detail?: { source?: string; returnFocusSelector?: string }): void`. On close, the sheet returns focus to `returnFocusSelector`, defaulting to `[data-testid='composer-instructions-button']`.
  - ComposerToolbar prop `onOpenInstructions: () => void`.

PlaygroundForm feeds the sheet as follows:
- `current` comes from `useStoreChatModelSettings` (`systemPrompt`, `systemPromptTemplateId`) and `selectedSystemPrompt`.
- `library` is the selected id resolved the way sending does it, using `useQuery({ queryKey: ["instructionsLibraryPrompt", id], queryFn: () => getPromptById(id), enabled: Boolean(id) })`, mapped to `{ id, title, content: system_prompt ?? content }`. A missing prompt maps to `null`. `libraryResolving` is the query's pending state.
- `libraryPrompts` comes from the `usePromptInventory("playgroundStartupPromptLibrary")` data (:837), filtered to owned prompts with system text.
- `defaultText` comes from `useQuery({ queryKey: ["instructionsDefault"], queryFn: () => systemPromptForNonRagOption() })`. The call is made inside the closure, and this only runs while the sheet is mounted.
- `formattingGuideOn` reuses the existing `useStorage(PLAYGROUND_APPEND_FORMATTING_GUIDE_PROMPT_STORAGE_KEY, false)` value (:1721).

The save writer applies, in order, because the composer setter clears typed text and the template id:
1. `setSelectedSystemPromptForComposer(write.selectedSystemPrompt ?? undefined)`
2. `setSystemPrompt(write.systemPrompt)`
3. `updateChatModelSettings({ systemPromptTemplateId: write.systemPromptTemplateId ?? undefined })`

- [ ] **Step 1: Write the failing tests** in the role-play-starter integration file, with the real sheet:
  - `"opens Instructions from Tools and saves a template"`: the store ends with the template content, its id, and `selectedSystemPrompt` null.
  - `"keeps a non-system library prompt selected on an unchanged Save"`: `selectedSystemPrompt` is a prompt with `is_system: false` and `system_prompt: "Be brief."`. Open the sheet; the source line reads "Library · …". Save. The selection is still there and `systemPrompt` is "".
  - `"disables Save until the library prompt resolves"`.
  - `"Save with an empty box stops the library prompt"`.
  - `"opens on a dangling library id without crashing"`: `selectedSystemPrompt: "missing"`, and the source line reads "None".
  - `"opens Instructions from the window event"`.
  - CC-08: `"keeps the system prompt in one Instructions home"`: Tools has an "Instructions" button and no "System prompts" button.
- [ ] **Step 2: Run** the role-play-starter file and CC-08. Expected: the new cases FAIL.
- [ ] **Step 3: Implement** the wiring:
  - Rename `openPromptSelector` to `openInstructions`, dispatching `dispatchOpenInstructions({ source: "playground-cockpit" })`.
  - Update the copy and the listed tests.
  - Update the e2e locators: "System prompts" becomes "Instructions"; the cockpit flows that expected "Search prompts..." now expect the "Instructions" dialog; :2211 expects "Instructions".
- [ ] **Step 4: Run** `bunx vitest run src/components/Option/Playground/__tests__/PlaygroundForm.role-play-starter.integration.test.tsx src/components/Option/Playground/__tests__/composer-one-name-one-home.test.tsx src/components/Option/Playground/__tests__/ComposerToolbar src/components/Option/Playground/__tests__/playground-cockpit-actions.test.ts src/components/Option/Playground/__tests__/Playground.cockpit-controls.test.tsx src/components/Option/Playground/__tests__/PlaygroundContextRail`. Expected: PASS, except failures that also fail on the base commit.
- [ ] **Step 5: Commit** `feat(chat): Instructions sheet replaces the System prompts window`.

### Task 5: PromptSelect gets an opt-in message-only mode

**Files:**
- Modify: `apps/packages/ui/src/components/Common/PromptSelect.tsx`:
  - Props (:69-84)
  - `handlePromptChange` (:452-490)
  - `applyServerPrompt` (:554-650)
  - the toggle-off branch (:1028-1031)
  - menu groups (:992-1084)
  - Dropdown trigger (:1209-1282)
- Test: `apps/packages/ui/src/components/Common/__tests__/PromptSelect.message-variant.test.tsx`

**Interfaces:**
- Produces two new optional Props:
  ```ts
  variant?: "all" | "message"   // default "all" = today's behaviour
  hiddenTrigger?: boolean       // the Dropdown (trigger={["click"]}, so outside clicks still close it) wraps an empty
                                // aria-hidden, pointer-events-none span instead of the book IconButton; it opens only
                                // through OPEN_PROMPT_SELECT_EVENT
  ```

In `variant="message"`:
- **Menu.** Favorites come first, then every other local prompt under "Saved prompts" (`promptSelect.savedPrompts`, favorites excluded so no key repeats), then the server-only prompts. The "System prompts" group and all instruction actions are dropped, and `activeKey` is unset.
- **Picking.** Picking any prompt calls only `setSelectedQuickPrompt`, with:
  - for a local prompt: `user_prompt?.trim() ? user_prompt : (system_prompt ?? content)`
  - for a server prompt: `application.kind === "system"` gives `application.userContent ?? <its system text>`, with no `upsertServerLibraryPromptCopy` and no `setSelectedSystemPrompt`; otherwise `application.content`.
- **No toggle-off.** The toggle-off at :1028-1031 is skipped. All existing revision and ownership guards stay.

- [ ] **Step 1: Write the failing tests:**
  - `"message variant lists every saved prompt and no instruction actions"`
  - `"message variant never changes the instructions"`: picking the prompt whose id is `selectedSystemPrompt`, a system prompt, and a server system prompt calls only `setSelectedQuickPrompt`. `setSelectedSystemPrompt`, `setSystemPrompt` and `upsertServerLibraryPromptCopy` are never called.
  - `"hidden trigger opens on the event with its search and closes on an outside click"`: there is no `chat-prompt-select`.
  - `"default variant keeps the instruction groups and actions"`: this is the side-panel guard.
- [ ] **Step 2: Run** `bunx vitest run src/components/Common/__tests__/PromptSelect.message-variant.test.tsx`. Expected: the first three FAIL and the last PASSES.
- [ ] **Step 3: Implement** the two props. Leave every `variant !== "message"` path unchanged.
- [ ] **Step 4: Run** `bunx vitest run src/components/Common/__tests__/PromptSelect src/components/Sidepanel`. Expected: PASS, except base failures.
- [ ] **Step 5: Commit** `feat(prompts): message-only PromptSelect mode for inserting saved prompts`.

### Task 6: Insert saved prompt in the paperclip menu and `/prompt`; the Prompt picker leaves Tools

**Files:**
- Modify:
  - `components/Option/Playground/PlaygroundSendControl.tsx`: `PlaygroundAttachmentButton` gets the prop `onInsertSavedPrompt?: () => void` and the menu item "Insert saved prompt…" with the hint "/prompt", after "Attach document" and before the divider (:56-92).
  - `PlaygroundForm.tsx`:
    - render `<PromptSelect variant="message" hiddenTrigger …/>` beside `attachmentButton` (:6036-6047), inside the same container, so it shows and hides with it
    - pass the **raw** `setSelectedQuickPrompt` (`setSelectedQuickPromptForComposer` clears the template id)
    - pass `onInsertSavedPrompt`, which closes the attach menu and calls `dispatchOpenPromptSelect({ source: "attachment-menu", returnFocusSelector: "#textarea-message" })`
  - `ComposerToolbar.tsx`:
    - delete `promptSelectControl` (:436-475, rendered :793)
    - in the effect at :266-278, `OPEN_PROMPT_SELECT_EVENT` now only calls `setShortRowOpen(true)`, which reveals the collapsed short-viewport row holding the paperclip; `OPEN_ASSISTANT_SELECT_EVENT` keeps the full Tools reveal
  - `hooks/playground/useSlashCommands.ts:218-237`: the label "Insert saved prompt", a description that names the message, and the "system" keyword dropped; the action is unchanged
  - both catalogs
- Tests:
  - `ComposerToolbar.test.tsx` (:422, :477, :495, :551)
  - `ComposerToolbar.customize.test.tsx` (:535-571)
  - `Playground.slash-commands.integration.test.tsx` (:210, :223, :257)
  - CC-08
  - e2e (all in `apps/tldw-frontend/e2e/`) `composer-calm.spec.ts:114`, `chat-cockpit.real-server.spec.ts:927-931`, `prompt-improvement.spec.ts:446-460`, `single-text-recipes.spec.ts:426-486`
  - The extension e2e copies need no change: they use `chat-prompt-select` only in the side panel (`apps/extension/tests/e2e/prompt-improvement.spec.ts:1090`), and the side panel keeps the default variant.

**Interfaces:**
- Consumes: Task 5's `variant` and `hiddenTrigger`, Task 4's `composer-instructions-button`, and Task 3's system recipes. The e2e flows that used "Edit system prompt" now go through Instructions › Improve instructions › Build from recipe.

- [ ] **Step 1: Write the failing tests:**
  - `"inserts through the review from the attach menu and keeps instructions"`: start with `selectedSystemPrompt: "p1"`, a template id set, and the draft "Hello". Open the attach menu, choose "Insert saved prompt…", then pick "Research brief". The review appears; choose Append. The draft is "Hello\n\nBe brief.", and `selectedSystemPrompt`, `systemPrompt` and `systemPromptTemplateId` are unchanged. This goes in `Playground.slash-commands.integration.test.tsx`, or a new `PlaygroundForm.insert-saved-prompt.integration.test.tsx` if that harness fits better.
  - `"/prompt opens the message picker with its search"`: `/prompt brief` opens the picker with "brief" in its search, and the instructions are unchanged. `/prompt` consumes the composer text, so no draft assertion.
  - `"keeps the paperclip reachable on short viewports"`: `OPEN_PROMPT_SELECT_EVENT` reveals the short row.
  - CC-08: `"inserts saved prompts from the attach menu, not from Tools"`.
- [ ] **Step 2: Run** those files. Expected: the new cases FAIL.
- [ ] **Step 3: Implement:**
  - Rewrite the ComposerToolbar tests that asserted PromptSelect props. Event-reveal tests keep the short-row reveal and lose the Tools-expansion expectation for prompts.
  - Update the e2e flows.
- [ ] **Step 4: Run** `bunx vitest run src/components/Option/Playground src/hooks/playground src/components/Common/__tests__/PromptSelect`. Expected: PASS, except base failures.
- [ ] **Step 5: Commit** `feat(chat): Insert saved prompt moves to the attach menu and /prompt`.

### Task 7: Server prompts in My library

**Files:**
- Create: `apps/packages/ui/src/components/Option/Playground/InstructionsServerLibrary.tsx`
- Modify: `PlaygroundForm.tsx`, which passes it into Task 2's `serverLibrary` slot and extends the save writer.
- Test: `apps/packages/ui/src/components/Option/Playground/__tests__/InstructionsServerLibrary.test.tsx`

**Interfaces:**
- Consumes:
  - `listAllServerPrompts`, `getServerPromptDetail` and `upsertServerLibraryPromptCopy`, as PromptSelect uses them (:411-423, :554-590).
  - `mergePromptLibraries` and `matchesServerPromptSearch` (`prompt-select-library`).
  - `resolveServerPromptApplication`.
  - `isServerPromptLibraryUnconfiguredError`.
  - The owner id the same way PromptSelect gets `expectedOwnerId`.
- Produces: `InstructionsServerLibrary` props `{ search: string; localPrompts: Prompt[]; expectedOwnerId: string | null; onPick: (picked: { serverPromptId: number; title: string; systemText: string }) => void }`.

The sheet also gains a draft field. `InstructionsDraft` gets `serverPrompt?: { id: number; title: string }`. On Save the writer calls `upsertServerLibraryPromptCopy`, then writes the selection with the copy's id. The copy is made on Save, not on Use, so Cancel creates nothing.

Behaviour:
- **Listing.** The server-only prompts are listed under "On the server" (`mergePromptLibraries(...).serverOnly`, filtered by `search`). The query runs only while the sheet is mounted. If no server is configured, the section is not rendered.
- **Use.** Use fetches the detail and resolves it.
  - A `system` kind stages `{ text: systemText, templateId: null, libraryId: null, serverPrompt }`.
  - Any other kind shows "This prompt has no instructions text" on the row.
  - A Use that resolves after another Use, or after Cancel, is ignored (a per-Use token).

- [ ] **Step 1: Write the failing tests:**
  - `"lists server-only prompts and stages a system one without copying it"`
  - `"copies the server prompt on Save and selects the copy"`
  - `"Cancel after Use creates no copy"`
  - `"ignores a slow Use that a later Use replaced"`
  - `"hides the section when no server is configured"`
- [ ] **Step 2: Run** the file. Expected: FAIL.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run** the file plus `InstructionsSheet.test.tsx` and the role-play-starter file. Expected: PASS.
- [ ] **Step 5: Commit** `feat(chat): server prompts can be used as instructions from the sheet`.

### Task 8: Chat settings links to Instructions on /chat

**Files:**
- Modify:
  - `components/Common/Settings/tabs/ConversationTab.tsx:856-906`: new optional prop `onOpenInstructions?: () => void`. When it is set, the "Model default system prompt" field is replaced by "This chat's instructions are set in Instructions." and an "Edit in Instructions" button.
  - `components/Common/Settings/CurrentChatModelSettings.tsx`:
    - pass the prop through
    - the button runs `requestClose` (:346-367), which keeps "Discard unsaved settings?", and calls `onOpenInstructions` only after the dialog has actually closed (from the Modal's `afterClose`, and only when this close came from the button)
    - when `onOpenInstructions` is set, Save leaves `systemPrompt` out of the values it writes (:1226-1229 uses `form.getFieldsValue(true)`, and `systemPrompt` is in `CHAT_MODEL_SETTING_KEYS` :102-103)
  - `PlaygroundForm.tsx`: the /chat instance (:7799-7805) passes `() => dispatchOpenInstructions({ source: "chat-settings", returnFocusSelector: "[data-testid='composer-instructions-button']" })`.
- Test: `components/Common/Settings/__tests__/CurrentChatModelSettings.instructions-link.test.tsx`

- [ ] **Step 1: Write the failing tests:**
  - `"links to Instructions instead of a second prompt box when asked"`
  - `"asks before discarding when leaving for Instructions"`: stage a temperature edit and click the button. The discard confirm appears. Cancelling it keeps the dialog open and does not call `onOpenInstructions`.
  - `"Save leaves the system prompt alone"`: with a library-only prompt and the prop set, Save does not write `systemPrompt`.
  - `"keeps the prompt box without the link"`: the side-panel path is unchanged.
- [ ] **Step 2: Run** the new file. Expected: the first three FAIL.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run** the new file plus `src/components/Common/Settings` and `src/components/Common/__tests__/ConversationTab*`. Expected: PASS, except base failures.
- [ ] **Step 5: Commit** `feat(chat): Chat settings sends instruction edits to the Instructions sheet`.

### Task 9: Role-play setup's Behavior becomes a link to Instructions

**Files:**
- Modify `components/Option/Playground/RolePlaySetupDrawer.tsx`:
  - the Behavior button (:1272-1284) shows `beforeState.behavior?.title ?? "Default"` and an "Edit in Instructions" button that calls the new prop `onEditInstructions: () => void`
  - delete "Clear behavior" (:1403-1407), the template modal (:1448-1452), `stagedBehaviorTemplate`, `clearBehavior` and `handleBehaviorTemplateSelect`
  - `handleApply` (:888-896) stops producing `behaviorTemplate` and `clearBehavior`
- Modify `PlaygroundForm.tsx`:
  - remove `behaviorTemplate` and `clearBehavior` from `RolePlaySetupApplyPayload`, and remove their branches in `handleApplyRolePlaySetup` (:3069-3124); only the drawer produced them, and saved setups go through `applyStartupTemplateBundle`, so tsc proves there is no other producer
  - pass `onEditInstructions={() => dispatchOpenInstructions({ source: "role-play-setup" })}`; the sheet mounts fresh, after the drawer, so it stacks above it
- Tests:
  - `RolePlaySetupDrawer.test.tsx` :554, :825, :865, :1122, :1151
  - `PlaygroundForm.role-play-starter.integration.test.tsx:2978-2980` (clicks "Clear behavior")

- [ ] **Step 1: Write the failing test** `"sends behavior edits to Instructions"`: the drawer shows the current behavior title, has no "Choose behavior template", and "Edit in Instructions" calls `onEditInstructions`.
- [ ] **Step 2: Run** `bunx vitest run src/components/Option/Playground/__tests__/RolePlaySetupDrawer.test.tsx`. Expected: the new case FAILS.
- [ ] **Step 3: Implement.** Rewrite the listed cases:
  - :825 drops the Clear-behavior part
  - :865 stages only the generation style
  - :1151 saves `beforeState.behavior` with `currentSystemPrompt`
  - :2978-2980 exercises ownership through another staged change
- [ ] **Step 4: Run** `bunx vitest run src/components/Option/Playground/__tests__/RolePlaySetupDrawer src/components/Option/Playground/__tests__/PlaygroundForm.role-play-starter.integration.test.tsx`. Expected: PASS.
- [ ] **Step 5: Commit** `feat(chat): role-play Behavior edits happen in Instructions`.

### Task 10: Close the stage

- [ ] **Step 1:** Run the wider suite on the branch and on `344970da3c` in a scratch worktree, with `bunx vitest run <areas> --reporter=json`. The areas are:
  - `src/components/Option/Playground`
  - `src/components/Option/Prompt`
  - `src/components/Common`
  - `src/models`
  - `src/hooks`
  - `src/components/Layouts`
  - `src/components/Sidepanel`
  - `src/tutorials`

  Expected: no failing test that does not also fail on the base.
- [ ] **Step 2:** Run ESLint on every changed `.ts`/`.tsx`, `tsc --noEmit --project tsconfig.json` in `apps/packages/ui`, and the copy check. Expected: lint clean, the same tsc errors as the base, and the copy check exits 0.
- [ ] **Step 3:** Push `feat/chat-composer-tools-instructions` and open a PR to `dev` titled "feat(chat): Instructions sheet and Insert saved prompt (stage 2)". The body says it lands after #4636, links the spec and this plan, and lists "Calls made". Do not arm it.
