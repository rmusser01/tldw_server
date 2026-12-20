# Chat composer Tools: Stage 4 deferred minors Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Fix the eight minors deferred from #5048's final review, one task each, each with a test that fails first.

**Architecture:** Small, independent fixes in the /chat composer (React, zustand stores, Dexie). No new modules; each fix lands where the behavior lives.

**Tech Stack:** React 18, zustand, Dexie (memory-dexie in tests), antd, Vitest + Testing Library, Playwright.

**Spec:** `Docs/Design/2026-12-11-chat-composer-tools-rows-design.md`. Source of the items: #5048's body, "Deferred minors", and its ledger's `Final: minor (deferred)` lines.

## Global Constraints

- Branch `fix/chat-composer-tools-deferred-minors` from dev `9a489437da`; one PR to dev, armed only with the owner's OK.
- UI paths below are relative to `apps/packages/ui/src`. Run Vitest from `apps/packages/ui`: `bunx vitest run <files>`.
- New copy goes in both `assets/locale/en/playground.json` and `public/_locales/en/playground.json` (flattened key, `_` for `.`).
- `PlaygroundForm.tsx` stays at or under 7,845 lines.
- Commits end with `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`.

## Review Focus

1. A saved chat opened before the browser storage read finishes keeps its own instructions (Task 1).
2. Leaving /chat for Model Playground or Research Studio shows their own temperature, not the last chat's (Task 3).
3. An imported chat whose tool record is missing fields opens, and later changes are saved (Task 6).
4. A web search that is on but unavailable on this server can still be seen and turned off (Task 5c).
5. Typing in Default instructions, then leaving Settings without clicking away, keeps the text (Task 4).

---

### Task 1: The stored prompt doesn't overwrite an opened chat's (minor 1)

**Files:** Modify `hooks/chat/usePromptPersistence.ts`. Create `hooks/chat/__tests__/usePromptPersistence.test.tsx`.

**Interfaces:** Consumes `chatToolStateOwned()` from `utils/chat-tool-state.ts` and `useStoreMessageOption.getState().historyId`.

- [ ] **Step 1: Failing tests.** Mock `@plasmohq/storage/hook`'s `useStorage` to return `[stored, setStored]` from a variable you change between rerenders.
  - `"does not restore the stored prompt into a saved chat /chat has opened"`: `setChatLevelKeys(CHAT_LEVEL_SETTING_KEYS)`, `setHistoryId("chat-1")`; render with stored `null`, selected `"chat-own"`; rerender with stored `"global-last"`. Expect `setSelectedSystemPrompt` not called.
  - `"still restores the stored prompt into a new draft"`: same, but historyId `null`. Expect it called with `"global-last"`.
- [ ] **Step 2: Run; expect the first test to FAIL** (called with "global-last").
- [ ] **Step 3: Implement.** In the storage-to-store effect's "differs" branch, if `chatToolStateOwned()` and the historyId is a saved chat (truthy, not `"temp"`), mark hydrated and set the ref to the stored value without calling the setter.
- [ ] **Step 4: Run; expect PASS.** Also run `hooks/chat/__tests__/useChatToolState.test.tsx`.
- [ ] **Step 5: Commit** `fix(chat): a late stored prompt no longer lands in an opened chat`.

### Task 2: Compare with another model… always opens Add models (minor 2)

**Files:** Modify `components/Option/Playground/CompareToggle.tsx` and `PlaygroundForm.tsx` (~3371–3427). Test: `__tests__/CompareToggle.compact.test.tsx`.

**Interfaces:** Produces the `CompareToggle` prop `openAddModelsRequest?: number`, which replaces `autoOpenAddModels`. Opens the popover when it mounts with a value of 1 or more, and again each time the value changes.

- [ ] **Step 1: Failing test** `"opens Add models again when asked while Compare is on"`. Render with `openAddModelsRequest={1}` and expect the popover open. Close it with Escape. Rerender with `2` and expect it open again. Update the existing `autoOpenAddModels: true` case to `openAddModelsRequest: 1`.
- [ ] **Step 2: Run; expect FAIL.**
- [ ] **Step 3: Implement.**
  - CompareToggle: `useState(Boolean(request))`, plus an effect keyed on a ref holding the last request it handled.
  - PlaygroundForm: replace `compareAutoOpen` with a counter (reset to 0 when Compare turns off). The footer action bumps it every time. It toggles Compare on and announces "Compare mode enabled." only when Compare was off.
- [ ] **Step 4: Run; expect PASS.** Also run `__tests__/ChatModelSelectorDropdown.compare.test.tsx`.
- [ ] **Step 5: Commit** `fix(chat): Compare with another model opens Add models even when Compare is on`.

### Task 3: /chat's chat-level values stay in /chat (minor 3)

**Files:** Modify `store/model.tsx`. Test: `store/__tests__/model.chat-level.test.ts`.

**Interfaces:** Adds two private store fields, not exported as API: `chatLevelBaseline?: Partial<ChatModelSettings>` and `chatLevelStash?: Partial<ChatModelSettings>`.

- [ ] **Step 1: Failing tests.**
  - `"leaves a model's own temperature alone when the chat sets one"`: scope `openai:a`, `updateSettings({ temperature: 0.9 })`. Then `setChatLevelKeys(KEYS)` and `updateSettings({ temperature: 0.3 })`, and expect `store().temperature` to be 0.3. Then `setChatLevelKeys([])` and expect `store().temperature` to be 0.9.
  - `"gives other pages their own values back when /chat closes"`: no scope; `updateSettings({ temperature: 0.5 })`. Then `setChatLevelKeys(KEYS)` and `updateSettings({ temperature: 0.3, systemPrompt: "chat" })`. Then `setChatLevelKeys([])`: temperature is 0.5 and systemPrompt is undefined.
  - `"brings the chat's values back when /chat opens again"`: continuing from the previous test, `setChatLevelKeys(KEYS)` gives temperature 0.3 and systemPrompt "chat".
- [ ] **Step 2: Run; expect FAIL.**
- [ ] **Step 3: Implement.**
  - `routeSettingsUpdate` no longer strips chat keys from model scopes; the read path already masks them.
  - `setChatLevelKeys`: going from no keys to keys saves the chat-level keys of `globalSettings` as the baseline and puts back the stash if there is one. Going from keys to none saves the chat's values as the stash and puts back the baseline.
  - `reset` leaves both fields alone.
- [ ] **Step 4: Run; expect PASS.** Also run `model.scoped-settings.test.ts`, `hooks/chat/__tests__/useChatToolState.test.tsx`, `__tests__/PlaygroundRuntimeInspector*` and the Sidepanel runtime tests.
- [ ] **Step 5: Commit** `fix(chat): a chat's Style and instructions no longer leak into other pages`.

### Task 4: Default instructions save as you type (minor 4)

**Files:** Modify `components/Option/Settings/NewChatDefaultsSettings.tsx`. Test: `components/Option/Settings/__tests__/ChatSettings.chat-defaults.test.tsx`.

- [ ] **Step 1: Failing tests.**
  - `"saves default instructions without leaving the box"`: type "Be brief." and expect `setSystemPromptForNonRagOption` last called with "Be brief.", with no blur.
  - `"keeps typing that beats a slow load"`: the load is a deferred promise. Type "Mine", then resolve the load with "Old". The box still reads "Mine".
- [ ] **Step 2: Run; expect FAIL.**
- [ ] **Step 3: Implement.** Save in `onChange` and drop `onBlur`. An edited ref stops the load from overwriting.
- [ ] **Step 4: Run; expect PASS.**
- [ ] **Step 5: Commit** `fix(settings): default instructions save as you type and survive a slow load`.

### Task 5: Value-line and focus gaps (minor 5a–e)

**Files:** Modify `components/Option/Playground/ToolsRow.tsx`, `ToolsStyleRow.tsx`, `ToolsModelToolsRow.tsx`, `tools-rows.ts`, `hooks/useComposerToolsRows.tsx` and `PlaygroundForm.tsx` (the rows input), plus both catalogs. Tests: `__tests__/ToolsRow.test.tsx`, `ToolsStyleRow.test.tsx`, `ToolsModelToolsRow.test.tsx`, `tools-rows.test.ts`, `ComposerToolsPanel.test.tsx` and `harness/tools-rows-panel.tsx`.

**Interfaces:**
- `ComposerToolsRowsInput.hasWebSearch` becomes `boolean | null`, where null means not known yet.
- `webSearchRowState` gets `unavailable: boolean`.
- New copy:
  - `playground:composer.tools.loading` = "Loading…"
  - `playground:composer.tools.modelToolsChecking` = "Checking for tools…"
  - `playground:composer.tools.webSearchUnavailable` = "This server doesn't offer web search"

Sub-items:
- [ ] **5a, Instructions row while a library prompt resolves.** Test: with `summary: null`, the row's value reads "Loading…". Implement in `useComposerToolsRows`.
- [ ] **5b, Model tools while loading.** Test: `loading` and `checked` with `toolCount 0` reads "Checking for tools…", not "0 tools available". Implement in the value line (loading wins over the count).
- [ ] **5c, Web search chip with no row.**
  - Tests:
    - `webSearchRowState({ on: true, unavailable: true, … })` gives the reason "This server doesn't offer web search" and `canTurnOn: true`, because an on switch can always be turned off.
    - The rows render a Web search row when `hasWebSearch: false` and `webSearch: true`. They render none when both are false.
  - Implement: render the row when `hasWebSearch === true || webSearch`, with the reason when `hasWebSearch === false`. PlaygroundForm passes `capabilities ? Boolean(capabilities.hasWebSearch) : null`.
- [ ] **5d, Fallback focus target has a name.**
  - Test: `focusToolsRow("modelTools")` when the trigger is disabled focuses an element whose accessible name is "Model tools".
  - Implement: the row div gets `role="group"` and `aria-labelledby` pointing at its name element, `tools-row-${id}-name`.
- [ ] **5e, Style line describes the presets, not a group.**
  - Test: each preset button has the accessible description `style.valueLine`.
  - Implement: the Style control is a small component that takes `aria-describedby`, which ToolsRow's clone passes, and puts it on each button. Drop its inner `role="group"`: the row group already names it.
- [ ] Run all the files above and expect FAIL before, PASS after. Commit per sub-item or once, as `fix(chat): Tools rows say what's loading and name every focus target`.

### Task 6: A failed or malformed record doesn't stop saves (minor 6)

**Files:** Modify `utils/chat-tool-state.ts` and `hooks/chat/useChatToolState.ts`. Tests: `hooks/chat/__tests__/useChatToolState.test.tsx` and `db/dexie/__tests__/chat-tool-state.test.ts`.

**Interfaces:** Produces `chatToolValuesFrom(record: Partial<ChatToolStateRecord>): ChatToolValues`. Every field is type-checked; a bad field gets its `legacyChatToolValues(null)` default and a bad style key is dropped.

- [ ] **Step 1: Failing tests.**
  - `chatToolValuesFrom({ webSearch: "yes", style: { temperature: "hot", topP: 0.5 } } as never)` equals defaults with `style: { topP: 0.5 }`.
  - `"opens a chat whose record is malformed and saves later changes"`: put `{ history_id: "bad", webSearch: true, updatedAt: 1 }` and open "bad". Web search is on. Then `setToolChoice("auto")`: the stored record has full `instructions` and `toolChoice: "auto"`.
  - `"retries a failed record read and keeps saving"`: `getChatToolState` rejects once for "c1", whose record has instructions "Keep". After opening, instructions read "Keep" and a later change is saved.
- [ ] **Step 2: Run; expect FAIL.**
- [ ] **Step 3: Implement.**
  - Apply saved records through `chatToolValuesFrom`.
  - Wrap the two reads (`getChatToolState`, `readLegacyValues`) in a retry: 3 attempts, 100 ms × attempt between them, stopping when the chat is no longer current. On an "opened" arrival's first failure, apply blank values so the previous chat's instructions never show, as the catch already does.
  - After the third failure, keep today's behavior (no saves, console warning).
- [ ] **Step 4: Run; expect PASS.** The existing d525c9eca12 tests stay green.
- [ ] **Step 5: Commit** `fix(chat): a bad or briefly unreadable chat record no longer stops saving`.

### Task 7: End-to-end test of opening a legacy chat from a draft (minor 7)

**Files:** Create `hooks/chat/__tests__/chat-tool-state.load-integration.test.tsx`. Test only.

- [ ] **Step 1: Write** `"opening a legacy chat from a draft with values shows the legacy chat's instructions and keeps the draft's out of it"`.
  - Setup:
    - Memory-dexie, as in `useChatToolState.test.tsx`.
    - Render the real `useChatToolState` and the real `useLoadLocalConversation`. The deps write to `useStoreMessageOption` and `useStoreChatModelSettings`.
    - Mock a selection context whose `loadConversation` hands a local receipt to the accept callback, so `captureChatDraftLoad("switch")` records the switch. Follow `hooks/__tests__/useLoadLocalConversation.history-selection.test.tsx` for the mock's shape.
  - Draft: chat-level keys on, web search on, systemPrompt "Draft text".
  - Legacy chat "old": a `chatHistories` row with `last_used_prompt.prompt_content` "Old text" and no `chatToolStates` row.
  - After `load("old")`:
    - live systemPrompt is "Old text" and web search is off;
    - `getChatToolState("old")` has systemPrompt "Old text" and `webSearch: false`;
    - the draft's "Draft text" is nowhere in the store or the record.
- [ ] **Step 2: Run.** It should PASS on the current code, since this is a guard. Then prove it bites: temporarily change `newChatArrival` to return "created" and watch it FAIL, then revert.
- [ ] **Step 3: Commit** `test(chat): drive opening a legacy chat through the real loader and per-chat state`.

### Task 8: Run the edited e2e specs (minor 8)

**Files:** Run only. Fix a spec only where its locator or copy is stale, not the product.

- [ ] Use the production build recipe:
  - copy `apps` with `git archive` into the scratchpad and `bun install --frozen-lockfile`;
  - `bun run build:dev` with `NEXT_PUBLIC_API_URL=http://127.0.0.1:8000 NEXT_PUBLIC_TLDW_DEPLOYMENT_MODE=advanced SKIP_WXT_PREPARE=1`;
  - stage `public` and `.next/static`, then serve standalone.
  - The backend runs with CI's UX Smoke Gate env and the mock OpenAI server. Never the real `.env` keys.
- [ ] Run `e2e/smoke/composer-calm.spec.ts`, `e2e/workflows/chat-tool-approval-parity.spec.ts` and `e2e/workflows/chat-cockpit.real-server.spec.ts` on this branch. Run the same specs on dev `9a489437da` for the baseline.
- [ ] Expected: every failure on the branch also fails on dev. A branch-only failure is a finding: fix it with a test, or rule on it in the ledger.
- [ ] Record the results in the ledger and the PR body.

## Self-review

- Coverage: minors 1–8 map to Tasks 1–8. Minor 5's five sub-items are 5a–5e.
- Interfaces: `openAddModelsRequest` (Task 2), `chatToolValuesFrom` (Task 6) and `hasWebSearch: boolean | null` (Task 5c) are each produced and consumed within their own task.
