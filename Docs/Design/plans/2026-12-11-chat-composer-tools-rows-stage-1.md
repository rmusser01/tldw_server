# Chat composer Tools rows, Stage 1 (bugs) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Fix the six bugs listed under "Bugs fixed first" in the design, before any layout change.

**Architecture:** Six independent fixes in shared UI code (`apps/packages/ui/src`). Each fix gets a failing test first. No new dependencies and no backend changes.

**Tech Stack:** React 18, TypeScript, Zustand, Vitest with Testing Library, antd notifications.

**Spec:** `Docs/Design/2026-12-11-chat-composer-tools-rows-design.md`

## Global Constraints

- All paths below are relative to `apps/packages/ui/src` unless they start with `apps/`.
- Run Vitest from `apps/packages/ui`: `bunx vitest run <file>`.
- Lint changed files from `apps/`: `tldw-frontend/node_modules/.bin/eslint --quiet --config tldw-frontend/eslint.config.mjs --suppressions-location tldw-frontend/eslint-suppressions.packages-ui.json <files>`.
- New copy needs an i18next default string in code and an entry in `assets/locale/en/playground.json` and `public/_locales/en/playground.json`. Copy the existing `composer.openuiMode` (i18next) and `composer_openuiMode` (extension) entries as the pattern.
- Copy uses sentence case and no em dashes. It must pass `node apps/packages/ui/scripts/check-chat-notes-copy.mjs`.
- Commit messages end with `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`. Never use `--no-verify`.

## Review Focus

1. **A saved temperature or penalty of 0.** Today `||` drops a saved 0. After Task 2 a 0 must be sent. Task 2 tests this.
2. **The side panel shares `PromptSelect` and `pageAssistModel`.** It must behave the same as /chat: a quick prompt keeps the system prompt, and this chat's values win. Tasks 1 and 2 test the shared code itself, not only the /chat wrapper.
3. **A web search that is aborted or superseded is not a failure.** Only real errors should warn. Today aborted or scope-changed errors are rethrown before `console.error`, so the event must be dispatched after that rethrow. Task 3 tests an abort.
4. **Clearing a library prompt on purpose still clears it.** Picking the selected library prompt again deselects it (`PromptSelect` `:1030-1032`), and the Prompt menu's clear actions still work. Task 1 keeps the existing deselect test passing.
5. **Alt+W while typing in the composer** must toggle web search, not type a character. Task 6 relies on `useWebSearchShortcuts`, whose editable-chord behaviour `hooks/keyboard/__tests__/useKeyboardShortcuts.editable-chords.test.tsx` already covers.

---

### Task 1: Inserting a message prompt keeps the instructions (bug 1)

**Files:**
- Modify: `components/Common/PromptSelect.tsx`, `handlePromptChange` (non-system branch, about `:485-488`)
- Modify: `components/Option/Playground/PlaygroundForm.tsx`, `setSelectedSystemPromptForComposer` (about `:2990-2996`)
- Test: `components/Common/__tests__/PromptSelect.server-library.test.tsx`
- Test: `components/Option/Playground/__tests__/PlaygroundForm.role-play-starter.integration.test.tsx`

**Interfaces:** none shared.

- [ ] **Step 1: Change the existing expectations to the new behaviour**

In `PromptSelect.server-library.test.tsx`, the quick-prompt test currently expects `system: [[undefined]]` and `setSelectedSystemPrompt.mock.calls` to equal `[[undefined]]`. Change both to `[]`: picking a quick prompt must not call `setSelectedSystemPrompt` at all.

- [ ] **Step 2: Add the PlaygroundForm test**

In the mocked `ComposerToolbar` of `PlaygroundForm.role-play-starter.integration.test.tsx` (about `:1268`), add a button `Clear selected system prompt` whose click calls `setSelectedSystemPrompt?.(undefined)`. Add:

```tsx
it("keeps typed instructions when no library prompt was selected", async () => {
  const user = userEvent.setup()
  playgroundFormMessageOptionState.value = { ...createMessageOptionState(), selectedSystemPrompt: null }
  chatModelSettingsState.systemPrompt = "Typed instructions"
  render(<PlaygroundForm droppedFiles={[]} />)
  await user.click(screen.getByRole("button", { name: "Clear selected system prompt" }))
  expect(chatModelSettingsState.updateSetting).not.toHaveBeenCalled()
})
```

- [ ] **Step 3: Run both files and confirm the new expectations fail**

Run: `bunx vitest run src/components/Common/__tests__/PromptSelect.server-library.test.tsx src/components/Option/Playground/__tests__/PlaygroundForm.role-play-starter.integration.test.tsx -t "quick prompt|keeps typed instructions"`
Expected: FAIL. The quick-prompt test sees `[[undefined]]`, and the new test sees `updateSetting` called with `systemPromptTemplateId` and `systemPrompt`.

- [ ] **Step 4: Fix**
  - In `PromptSelect.handlePromptChange`, delete `setSelectedSystemPrompt(undefined)` from the non-system branch. That branch now only sets the quick prompt.
  - In `setSelectedSystemPromptForComposer`, change the guard to `if ((id ?? null) === (selectedSystemPrompt ?? null)) return;`.

- [ ] **Step 5: Run both files in full**

Run: `bunx vitest run src/components/Common/__tests__/PromptSelect.server-library.test.tsx src/components/Common/__tests__/PromptSelect.server-library.antd.test.tsx src/components/Option/Playground/__tests__/PlaygroundForm.role-play-starter.integration.test.tsx`
Expected: PASS, including the existing "clears a custom override only when the selected system template identity changes".

- [ ] **Step 6: Commit** `fix(chat): inserting a saved prompt no longer wipes the chat's instructions`

### Task 2: This chat's sampling values win over saved per-model settings (bug 2)

**Files:**
- Modify: `models/index.ts`, the settings resolution in `pageAssistModel` (about `:220-330`)
- Test: `models/__tests__/pageAssistModel.sampling-defaults.test.ts`

**Interfaces:**
- Produces, for Stage 4's Style row: every sampling field `pageAssistModel` sends resolves as `currentChatModelSettings.X ?? modelSettings.X ?? userDefaultModelSettings.X`. `modelSettings` is the saved per-model settings from `getModelSettings`.

- [ ] **Step 1: Make saved per-model settings controllable in the test**

Add `modelSettings: {} as Record<string, unknown>` to `mocks`. Change the `@/services/model-settings` mock to `getModelSettings: async () => mocks.modelSettings`, and reset it to `{}` in both `beforeEach` blocks.

- [ ] **Step 2: Write the failing tests**

```ts
describe("this chat's values win over saved per-model settings", () => {
  beforeEach(() => {
    vi.clearAllMocks()
    mocks.userDefaults = {}
    mocks.modelSettings = {}
    useStoreChatModelSettings.getState().reset()
    mocks.stream.mockImplementation(async function* () { yield "Hello" })
    modelWith(["top_k"])
  })
  it("sends the chat's temperature over a saved one", async () => {
    mocks.modelSettings = { temperature: 0.3, topP: 0.5, frequencyPenalty: 0.1 }
    useStoreChatModelSettings.getState().updateSetting("temperature", 1.1)
    useStoreChatModelSettings.getState().updateSetting("topP", 0.9)
    useStoreChatModelSettings.getState().updateSetting("frequencyPenalty", 0.4)
    expect(await sentOptions()).toMatchObject({ temperature: 1.1, topP: 0.9, frequencyPenalty: 0.4 })
  })
  it("falls back to the saved per-model value before device defaults", async () => {
    mocks.modelSettings = { temperature: 0.3 }
    mocks.userDefaults = { temperature: 0.5 }
    expect((await sentOptions()).temperature).toBe(0.3)
  })
  it("sends a saved temperature of 0", async () => {
    mocks.modelSettings = { temperature: 0 }
    mocks.userDefaults = { temperature: 0.5 }
    expect((await sentOptions()).temperature).toBe(0)
  })
})
```

- [ ] **Step 3: Run and confirm the failures**

Run: `bunx vitest run src/models/__tests__/pageAssistModel.sampling-defaults.test.ts`
Expected: FAIL on the first and third tests. They send 0.3 (saved wins) and 0.5 (`||` drops 0). The XS-16 and #3283 tests still pass.

- [ ] **Step 4: Fix**

Call `getModelSettings`, including its unqualified-ID fallback, before the destructuring block. Resolve every field there as chat `??` saved model `??` device default. That covers keepAlive, temperature, both penalties, topK, topP, numCtx, numGpu, numPredict, useMMap, minP, repeatLastN, repeatPenalty, tfsZ, numKeep, numThread, useMlock and reasoningEffort. `seed` stays chat-only.

Build `payload` from the resolved values without `||`. The one exception is keepAlive, which keeps its `|| ""` empty-string handling. Keep the existing `isValidReasoningEffort` check on the resolved reasoningEffort.

- [ ] **Step 5: Run the model tests**

Run: `bunx vitest run src/models/__tests__ src/components/Sidepanel/Chat/__tests__/ModelParamsPanel.inherited-defaults.test.tsx`
Expected: PASS.

- [ ] **Step 6: Commit** `fix(chat): this chat's sampling values beat saved model settings, and a saved 0 is sent`

### Task 3: A failed web search is reported (bug 3)

**Files:**
- Create: `utils/web-search-events.ts`
- Modify: `hooks/chat-modes/normalChatMode.ts`, the web search `catch` (about `:648-654`); export `normalChatModeDefinition`
- Modify: `components/Option/Playground/PlaygroundForm.tsx`, a listener next to the `OPEN_ACTOR_SETTINGS_EVENT` effect (about `:1363`)
- Modify: `assets/locale/en/playground.json`, `public/_locales/en/playground.json`
- Test: `hooks/chat-modes/__tests__/normalChatMode.web-search-failure.test.ts` (new)
- Test: `components/Option/Playground/__tests__/PlaygroundForm.role-play-starter.integration.test.tsx`

**Interfaces:**
- Produces: `export const WEB_SEARCH_FAILED_EVENT = "tldw:web-search-failed"` in `utils/web-search-events.ts`. Stage 4's per-answer line replaces the listener; the event stays.

- [ ] **Step 1: Write the failing mode test**

The new test calls `normalChatModeDefinition.preparePrompt(ctx)` with `webSearch: true`.
- Spy `tldwClient.initialize` to resolve. Spy `tldwClient.webSearch` to reject with `new Error("provider down")`.
- Mock `getSearchSettings`, `systemPromptForNonRagOption` (returns `""`) and `getPromptById` (returns `undefined`).
- Give `servicePromptSnapshot.definitions["chat.web_search.answer"]` a minimal prompt. Copy its shape from `chat-modes.preparation-ownership.test.tsx`.
- Add the ctx fields `preparePrompt` reads until it runs.

Two cases:
- `it("announces a failed web search")`: a window listener for `WEB_SEARCH_FAILED_EVENT` is called once.
- `it("does not announce an aborted web search")`: reject with an `AbortError` and pass an aborted `ctx.signal`. The listener is not called.

- [ ] **Step 2: Run and confirm the failures**

Run: `bunx vitest run src/hooks/chat-modes/__tests__/normalChatMode.web-search-failure.test.ts`
Expected: FAIL. The import fails until `normalChatModeDefinition` is exported, then the listener is not called.

- [ ] **Step 3: Implement**
  - Create `utils/web-search-events.ts` with the constant.
  - Export `normalChatModeDefinition`.
  - In the `catch`, after the existing rethrow guard and `console.error`, add `window.dispatchEvent(new Event(WEB_SEARCH_FAILED_EVENT))`.

- [ ] **Step 4: Write the failing form test**

In `PlaygroundForm.role-play-starter.integration.test.tsx`, hoist `const notificationWarning = vi.hoisted(() => vi.fn())` and use it as `warning` in the `useAntdNotification` mock (about `:1717`). Add:

```tsx
it("warns when web search fails", () => {
  render(<PlaygroundForm droppedFiles={[]} />)
  act(() => { window.dispatchEvent(new Event(WEB_SEARCH_FAILED_EVENT)) })
  expect(notificationWarning).toHaveBeenCalledWith(expect.objectContaining({ message: "Web search failed" }))
})
```

- [ ] **Step 5: Implement the listener**

Add a `useEffect` that listens for `WEB_SEARCH_FAILED_EVENT` and calls `notificationApi.warning` with:
- `message`: `t("playground:webSearch.failedTitle", "Web search failed")`
- `description`: `t("playground:webSearch.failedBody", "This answer doesn't use web results. Check Settings › Web search, then regenerate the answer.")`

Add both keys to the two locale files.

- [ ] **Step 6: Run both test files and the copy check**

Run: `bunx vitest run src/hooks/chat-modes/__tests__/normalChatMode.web-search-failure.test.ts src/components/Option/Playground/__tests__/PlaygroundForm.role-play-starter.integration.test.tsx && node scripts/check-chat-notes-copy.mjs`
Expected: PASS.

- [ ] **Step 7: Commit** `fix(chat): say when web search fails instead of answering silently without it`

### Task 4: A library system prompt is named, not "Custom" (bug 4)

**Files:**
- Modify: `components/Option/Playground/role-play-state.ts`, `deriveBehavior` (about `:70-95`) and its input type `DeriveRolePlayStateInput`
- Modify: the caller(s) of `deriveRolePlayState` that pass `selectedSystemPrompt`; pass the selected prompt's title as `selectedSystemPromptTitle`
- Test: the existing `role-play-state` test file (`components/Option/Playground/__tests__/role-play-state*.test.ts`)

**Interfaces:**
- Produces: `DeriveRolePlayStateInput.selectedSystemPromptTitle?: string | null`. The behavior `source` gains `"library"`.

- [ ] **Step 1: Write the failing test** `it("names a selected library prompt")`

Input `{ selectedSystemPrompt: "p1", selectedSystemPromptTitle: "Research brief", systemPrompt: "" }` gives behavior `{ source: "library", title: "Research brief", modified: false }`. Typed text with no library prompt still gives `{ source: "custom", title: "Custom" }`.

- [ ] **Step 2: Run and confirm it fails** (title is "Custom")

- [ ] **Step 3: Implement**

When there is no prompt text, a library prompt is selected and it has a title, return the library behavior. Typed text still outranks the library prompt and stays "custom", matching what is sent (`normalChatMode` sends typed text over the library prompt). Have the caller look up the title from the prompt list it already loads.

If no caller has the list in reach, stop and report. Do not add a new fetch.

- [ ] **Step 4: Run the role-play-state tests and `usePlaygroundContextItems` tests.** Expected: PASS.

- [ ] **Step 5: Commit** `fix(chat): show the library prompt's name instead of "Custom"`

### Task 5: The cockpit says how long web search stays on (bug 5)

**Files:**
- Modify: `components/Option/Playground/Playground.tsx:3326-3331`. Only `playground:cockpit.webSearchPlanned` changes; the file and tab "Selected for the next message" lines are correct and stay.
- Modify: `apps/tldw-frontend/e2e/workflows/chat-cockpit.real-server.spec.ts:1971`

- [ ] **Step 1:** Change the default string to `"On until you turn it off."`. It has no locale entry today, and none is added. Stage 4 changes it to "On for this chat." when web search becomes per chat.
- [ ] **Step 2:** Change the e2e assertion to `toContainText('On until you turn it off.')`.
- [ ] **Step 3:** `grep -rn "Selected for the next message\." apps/packages/ui/src apps/tldw-frontend/e2e` should find only the file and tab copies, not web search.
- [ ] **Step 4: Commit** `fix(chat): cockpit no longer says web search is for the next message only`

### Task 6: The advertised Alt+W toggles web search on /chat (bug 6)

**Files:**
- Modify: `components/Layouts/Layout.tsx:302-305`

- [ ] **Step 1:** Import `useWebSearchShortcuts` from `@/hooks/keyboard/useKeyboardShortcuts`. Call `useWebSearchShortcuts(commandPaletteProps.onToggleWebSearch, true)` beside `useChatShortcuts`, using the same toggle the palette already uses.

The hook's behaviour, including editable fields, is covered by `useKeyboardShortcuts.editable-chords.test.tsx`. This wiring is one line and gets no new test.

- [ ] **Step 2:** Run `bunx vitest run src/hooks/keyboard src/components/Layouts`. Expected: PASS.
- [ ] **Step 3: Commit** `fix(chat): bind the Alt+W web search shortcut the command palette advertises`

### Task 7: Stage close

- [ ] Run the Playground suite and compare it with the merge base, because pre-existing failures exist. From `apps/packages/ui`, run `bunx vitest run src/components/Option/Playground src/components/Common src/models src/hooks/chat-modes src/hooks/keyboard src/components/Layouts --reporter=json --outputFile=/tmp/stage1.json`. Any failing test must also fail on the merge base before it is called pre-existing.
- [ ] Lint the changed files (see Global Constraints).
- [ ] Push `feat/chat-composer-tools-rows` and open a PR to `dev` titled `fix(chat): six Tools bugs from the per-option UX review (stage 1)`. Link the design doc and stack it on #4560. Do not arm it.

---

## Later stages (each planned in detail when reached)

- **Stage 2: Instructions sheet.**
  - Replace `SystemPromptTemplatesModal` with the sheet in mockup 2: source line, prompt in use, Templates and My library tabs, and Improve instructions.
  - Move fill-in prompts to "Insert saved prompt…" in the paperclip menu, and remove the Prompt picker from the panel.
  - Rewrite the CC-08 cases for those homes.
- **Stage 3: Character & scene sheet.**
  - Reshape `RolePlaySetupDrawer` to mockup 4: No character, a "Starts a new chat" note, Scene, Avatar, and Behavior as a link.
  - Remove the Avatar button.
- **Stage 4: Panel rows.**
  - Lay out mockup 1, with the This chat and Next message only lifetimes, per-chat web search and tool choice, and the chip rules.
  - Delete Modes, the Generation style window and ParameterPresets.
  - Move Compare into the model picker, Formatting guide into Settings, and Improve next to Send.
  - Remove the readouts, and add the per-answer web search line.
