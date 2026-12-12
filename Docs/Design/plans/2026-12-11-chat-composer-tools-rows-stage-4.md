# Chat composer Tools, Stage 4: panel rows, lifetimes, chips and the remaining moves

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Tools becomes two groups of rows, "This chat" and "Next message only". Each row shows its value and keeps it for its stated lifetime. Modes, the Generation style window, the readouts and the summary line go. Compare, Markdown formatting, the token meter and Improve move to their homes. Chips open their row. Answers say whether web search ran. Stage 3's ten deferred findings are fixed first.

**Architecture:**
- **Per-chat values** (web search, model tools, instructions, style) live in a new Dexie table keyed by history id, as Compare's do.
  - One hook loads them when a chat opens and saves every change.
  - The live values stay in today's stores, so the send path doesn't change.
- **Chat-level settings.** Instructions and the six Style settings stop being per model in /chat, through an opt-in store flag that /chat sets and the side panel doesn't.
- **The panel** is a layout component holding row components. Every row is one `ToolsRow` with an icon, a name, a value line and one control.
- **Value lines** come from pure functions, so they're tested without rendering.

**Tech Stack:** React 18, antd 6.2, zustand, Dexie 4, i18next, Vitest + Testing Library + fake-indexeddb, Playwright (locators only).

**Spec:** `Docs/Design/2026-12-11-chat-composer-tools-rows-design.md`, all of "Decisions", "Resolved during the builder review" and "Stages" 4.

Mockups: `Docs/Design/assets/chat-composer-tools-rows/1-tools-panel.png` and `3-moved-out.png`.

## Global Constraints

- **Copy** goes through the i18next catalog (`apps/packages/ui/src/assets/locale/en/*.json`, nested keys) **and** the extension catalog (`apps/packages/ui/src/public/_locales/en/*.json`, flat `section_key: {message}` keys).
  - `node scripts/check-chat-notes-copy.mjs origin/dev` must exit 0. Run it from `apps/packages/ui`.
- **CC-08** (`components/Option/Playground/__tests__/composer-one-name-one-home.test.tsx`) gets a rewritten or new case for each home a task moves, in that task.
- **The extension side panel keeps working unchanged.** These are shared: `AssistantSelect`, `CurrentChatModelSettings`, `ChatModelSelectorDropdown`, `useStoreChatModelSettings`, `CompareToggle`.
  - Every new prop is optional.
  - Every new store behaviour is opt-in.
  - Leaving them out gives today's behaviour.
- **No backend changes.** The server already keeps unknown per-chat settings keys (`chat_settings_validation.py`), but nothing here needs that.
- **Spec anti-goals:**
  - no lost typed instructions, saved prompts or settings;
  - no two controls for one setting;
  - no row whose value is wrong.
- **`PlaygroundForm.tsx` sits at its max-lines ratchet** (base 7845, now about 7783) and must not grow overall. Build row props in the new hooks named below, not inline.
- **Kept test ids.** These stay on the control that replaces them, so tutorials and e2e selectors survive:
  - `composer-options-toggle`, `composer-options-panel`
  - `knowledge-search-toggle` (Sources row)
  - `web-search-toggle` (Web search switch)
  - `composer-instructions-button` (Instructions row)
  - `composer-role-play-setup` (Character row)
  - `mcp-tools-toggle` (Model tools menu)
  - `openui-request-mode-toggle` (Interactive response switch)
- **Tests:** run `bunx vitest run <file>` from `apps/packages/ui`.
- **ESLint**, from `apps/`: `tldw-frontend/node_modules/.bin/eslint --quiet --config tldw-frontend/eslint.config.mjs --suppressions-location tldw-frontend/eslint-suppressions.packages-ui.json <absolute files>`.
- **Known failures:** compare every red test against the base commit `87d0062b66` (Stage 3's head). A failure is pre-existing only if it also fails there.
- **Commits** end with `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`. Never use `--no-verify`.
- **The PR is opened, not armed.** It lands after #4821.

## Stage 3's deferred findings, and where each is fixed

| # | Finding (Stage 3 final review) | Task |
|---|---|---|
| 1 | "In a saved character chat…" also shows in a new, unsent tracked chat | 1 |
| 2 | After staging "No character" the picker trigger reads "Select character or persona" | 2 |
| 3 | Old names in the sheet ("Role-play layers", "Keep this drawer open…", "Identity and behavior were applied…") and orphaned keys `resetGeneration`, `previewChanges`, `sceneDetails` | 1 |
| 4 | `afterClose`, `returnFocusOnCloseRef` and the open-reset effect never run | 3 |
| 5 | Section order is Character, Behavior, Avatar, Scene; mockup 4 shows Character, Scene, Avatar, Behavior | 3 |
| 6 | A scene load error disables Avatar "Change" and "Open Scene Director" | 3 |
| 7 | The generation chip's own `onClick` still points at `onOpenRolePlaySetup` | 19 |
| 8 | Clear scene and Reset scene also clear Scene Director details the sheet doesn't show | 4 |
| 9 | Test gaps: a labelled pick through PlaygroundForm's apply, Avatar stacking with the real Modal, the mobile path to Avatar | 22 |
| 10 | The selected "No character" row has no check and no `aria-current`; other rows share the gap | 2 |

Each is a named test in its task. None is left to a PR-body line.

## Calls made for this stage (beyond the spec)

1. **Where per-chat values are stored.** A Dexie table `chatToolStates`, keyed by history id like Compare's `compareStates`. That is the spec's "Compare's per-history pattern".
   - Server chats use their local mirror id, as Compare does.
   - Values don't sync to the server, so another device starts that chat with defaults.
2. **Carry-over when a new chat is first saved.** The code that creates the history marks the new id *before* calling `setHistoryId` (`markChatCreatedFromDraft`). So the load hook knows to keep the draft's values instead of resetting them.
   - Compare's own carry-over has the race this avoids: it marks after an `await`, and it skips the first save. Compare is a "This chat" control, so it uses the same mark (Task 7).
3. **Chat-level settings are opt-in.** /chat calls `setChatLevelKeys(CHAT_LEVEL_SETTING_KEYS)` on mount and clears it on unmount.
   - Those keys are `systemPrompt`, `systemPromptTemplateId`, `temperature`, `topP`, `topK`, `frequencyPenalty`, `presencePenalty` and `repeatPenalty`.
   - The side panel never sets the flag, so it keeps per-model scoping.
   - The Advanced window edits the same chat-level fields, so it stays one setting. Its scope help says so (Task 15).
4. **Chats saved before Stage 4 have no record.** Opening one gives:
   - web search off, model tools Off, Style at the model default;
   - its `last_used_prompt` as the instructions, or Default if it has none.
   
   The record is then written. The two old `last_used_prompt` restores (`useLoadLocalConversation.ts:160-161`, `usePlaygroundSessionPersistence.tsx:884-895`) are removed, so one owner applies instructions.
5. **Reloading an unsaved draft** restores web search and the library prompt from their existing session stores. Model tools, Style and typed instructions reset, as typed instructions do today.
6. **Style shows a selected segment only when this chat's own values match a preset.** "Model default" never selects one.
   - Matching uses today's rule: temperature and top-p within 0.05, and top-k exact when both are set.
   - In saved character chats the row writes `chatGenerationOverride` (temperature, top_p, repetition_penalty), as the spec says.
7. **Sources row and its "only from sources" mode.**
   - It counts pinned results, tabs and files.
   - "Answer only from my sources" is today's answer mode `chatMode === "rag"`; no switch of that name exists.
   - While it is on, the value line adds "· answers only from sources" and Web search is disabled with the reason.
8. **Options that block Send in a saved role-play chat are disabled there, with the reason.** `usePlaygroundSubmit.ts:446-459` refuses them at Send.
   - The spec names Interactive response. The same applies to Web search, "Compare with another model…" and Model tools "Always" (`native_history_client_tools_unsupported`).
9. **The token meter moves to the bottom bar**, beside the model picker, while the chat has messages. Today it renders only inside Tools.
   - The Session and Chat readouts were the general way into Session insights. The Context window window that the meter opens gets a "Session insights" button.
10. **Defaults for new chats live in Settings.**
    - Markdown formatting joins Settings › Chat.
    - The web search defaults already live in Settings › Web search, so More tools loses its duplicate "Simple search mode" and "Default on for new chats". Its "Open web search settings" link stays.
    - The footer link opens Settings › Chat. Its hint is "Markdown formatting and other chat defaults · Settings".
11. **Compare.** "Compare with another model…" sits in the model picker's footer, beside "Help me choose a model". Clicking it turns Compare on.
    - While Compare is on, today's `CompareToggle` (models and Add models) shows beside the picker.
    - When Compare was started from the picker, its Add models popover opens.
12. **Advanced model settings.** `CurrentChatModelSettings` gets an optional `title` prop. /chat passes "Advanced model settings"; the side panel is unchanged.
13. **The web search note.**
    - Stage 1's failure toast stays.
    - A search that returned no results shows no note.
    - "Retry with search" is offered only on the last answer, because regenerate only redoes the last one.
    - The note shows in both the normal and the compact message view.
14. **Tool choice labels.** None → "Off" and Required → "Always", changed on the existing keys so the cockpit and the panel say the same.
15. **One PR for Stage 4**, per the spec's "one PR per stage". The ten follow-ups land first, so they are reviewable on their own.
16. **Sources, Character & scene and Compare keep their current storage.** The spec's "Changes from today" lists only web search, model tools and the panel's open state. These three already belong to the chat:
    - files are per-chat session files;
    - pins clear on New chat;
    - the scene and character live with the chat record;
    - Compare uses `compareStates`.
17. **"Default instructions" gets an editor.** The spec says the default prompt is "edited under Defaults for new chats", but nothing edits `systemPromptForNonRagOption` today. Settings › Chat gets the field (Task 12).

## Review Focus

1. **An unsaved chat's values survive its first save.** This covers local chats, chats the server creates, and Compare.
   - Task 7: "carries an unsaved chat's values into its first save" and "keeps compare models when an unsaved chat is first saved".
2. **Opening a chat saved before this stage** shows its own last used prompt and default values, never the previous chat's.
   - Task 7: "opens a chat saved before this change with its last used prompt and default values" and "…with default instructions, not the previous chat's".
3. **Switching model inside a chat** keeps Style and Instructions, and the side panel keeps per-model scoping.
   - Task 5: "keeps temperature and instructions across a model switch once chat-level keys are set" and "keeps per-model scoping when chat-level keys aren't set".
4. **Saved character and role-play chats.** Nothing offered there may fail at Send.
   - Task 10: "writes the chat's generation override in a saved character chat".
   - Task 12: "sends a saved character chat with Markdown formatting on, without the guide".
   - Task 16: "doesn't offer Always in a saved character chat".
   - Task 17: "turns Web search off with the reason in a saved role-play chat" and "disables Interactive response in a saved role-play chat".
5. **The Style line equals what is sent,** including saved per-model values and a saved 0.
   - Task 9: "keeps a saved 0 instead of skipping it" and "reads Model default with the values actually sent".

---

## Part A: Stage 3's deferred findings

### Task 1: The sheets say what is true (findings 1 and 3)

**Files:**
- Modify:
  - `apps/packages/ui/src/assets/locale/en/playground.json` (`instructions.characterReplaces`, `instructions.savedPromptAsTyped`, `composer.rolePlayLayers` ~745, `composer.rolePlayRestoreError` ~743, `resetGeneration` ~750, `previewChanges` ~798, `sceneDetails` ~801)
  - `apps/packages/ui/src/public/_locales/en/playground.json` (the same keys, flat)
  - `apps/packages/ui/src/components/Option/Playground/RolePlaySetupDrawer.tsx` (region at ~1187, partial-save error at ~819)
  - the fallbacks in `InstructionsSheet.tsx`
- Test:
  - `__tests__/InstructionsSheet.test.tsx`
  - `__tests__/RolePlaySetupDrawer.test.tsx`
  - `__tests__/composer-one-name-one-home.test.tsx`

**Copy** (key → English):

| Key | English |
|---|---|
| `instructions.characterReplaces` | "In a character chat like this, these instructions replace {{name}}'s own prompt. Leave the box empty to keep it." |
| `instructions.savedPromptAsTyped` | "A character chat like this can't send a saved prompt, so Save keeps its text as typed instructions." |
| `composer.characterSceneSections` (replaces `rolePlayLayers`) | "Character & scene sections" |
| `composer.rolePlayRestoreError` | "Settings could not be applied, and the previous scene could not be restored. Keep this sheet open and retry Apply." |
| the partial-save error at ~819 | "The character was applied, but the scene couldn't be saved. Your changes are still here; retry Apply." |

- [ ] **Step 1: Write the failing tests.**
  - InstructionsSheet: "says the instructions replace the character's prompt without calling the chat saved".
    - With a tracked character Ada, the note contains "In a character chat like this".
    - Nothing on screen matches `/saved character chat/i`.
  - RolePlaySetupDrawer: "names its sections Character & scene". The region `getByRole("region", { name: "Character & scene sections" })` exists.
  - RolePlaySetupDrawer: "asks to keep the sheet open when the scene can't be restored". Extend the existing restore-failure test so it expects the new copy.
  - CC-08: "keeps role-play-era names out of the sheet's copy".
    - The en `composer` section has none of the keys `rolePlayLayers`, `resetGeneration`, `previewChanges` or `sceneDetails`.
    - No en `composer.*` value matches `/drawer|Identity and behavior were applied/i`.
- [ ] **Step 2: Run them and watch them fail.**
  - Run: `bunx vitest run src/components/Option/Playground/__tests__/InstructionsSheet.test.tsx src/components/Option/Playground/__tests__/RolePlaySetupDrawer.test.tsx src/components/Option/Playground/__tests__/composer-one-name-one-home.test.tsx`
  - Expected: the four new or changed cases FAIL.
- [ ] **Step 3: Change the copy in both catalogs and the fallbacks.**
  - Before deleting the four keys, run `grep -rn "composer\.\(rolePlayLayers\|resetGeneration\|previewChanges\|sceneDetails\)" src` and expect no hits outside the catalogs.
  - `resetGenerationStyle` is a different key and stays.
- [ ] **Step 4: Run the same command.** Expected: PASS.
- [ ] **Step 5: Run the copy check.**
  - Run: `node scripts/check-chat-notes-copy.mjs origin/dev`
  - Expected: exit 0.
- [ ] **Step 6: Commit** with `fix(chat): the sheets say what is true about character chats and use the sheet's own names`.

### Task 2: The picker shows what is picked (findings 2 and 10)

**Files:**
- Modify: `apps/packages/ui/src/components/Common/AssistantSelect.tsx` (props `:30-50`, trigger label `:777-780`, rows `:900-990`)
- Modify: `RolePlaySetupDrawer.tsx` (the `AssistantSelect` it renders)
- Test: `components/Common/__tests__/AssistantSelect.behavior.test.tsx`, `__tests__/RolePlaySetupDrawer.identity.test.tsx`

**Interfaces:**
- Produces: `markSelected?: boolean` on `AssistantSelect`. When it is true:
  - the selected entry row gets `aria-current="true"` and a check icon (`data-testid="assistant-select-check"`, `aria-hidden`);
  - so does the "No character" row when `noneOption.selected` is true.
- The sheet passes `markSelected`. It also passes `labelOverride={t("playground:composer.noCharacter", "No character")}` while "No character" is staged. The existing `labelOverride` prop is at `:39`.

- [ ] **Step 1: Write the failing tests.**
  - "marks the selected row with a check and aria-current when asked". With `selection` id `"8"` and `markSelected`, the "Captain Reyes" row has `aria-current="true"` and contains `assistant-select-check`.
  - "marks No character when it is the selection". With `noneOption.selected: true` and `markSelected`, the "No character" row has `aria-current="true"`.
  - "marks nothing without markSelected". No element in the menu has `aria-current`, and there is no `assistant-select-check`.
  - Sheet: "names No character on the picker after it is staged". Pick "No character", and the picker trigger reads "No character".
- [ ] **Step 2: Run them and watch them fail.**
  - Run: `bunx vitest run src/components/Common/__tests__/AssistantSelect.behavior.test.tsx src/components/Option/Playground/__tests__/RolePlaySetupDrawer.identity.test.tsx`
  - Expected: the first, second and fourth FAIL; the third PASSES.
- [ ] **Step 3: Implement the prop and the sheet's two props.**
- [ ] **Step 4: Run the same files plus the side panel.**
  - Run: `bunx vitest run src/components/Common/__tests__/AssistantSelect.behavior.test.tsx src/components/Common/__tests__/AssistantSelect.tabs.test.tsx src/components/Option/Playground/__tests__/RolePlaySetupDrawer.identity.test.tsx src/components/Sidepanel`
  - Expected: PASS.
- [ ] **Step 5: Commit** with `fix(chat): the character picker marks and names what is picked`.

### Task 3: Sheet structure: order, enabled actions, no dead focus code (findings 4, 5 and 6)

**Files:**
- Modify: `RolePlaySetupDrawer.tsx`:
  - `returnFocusOnCloseRef` and its reset effect at `:155-160`;
  - the assignment at `:294`;
  - `afterClose` at `:1087-1089`;
  - the scene `<fieldset>` at `:1160-1351`;
  - the section order.
- Modify: `PlaygroundForm.tsx`, but only if it passes a `returnFocusRef` that this removes.
- Test: `__tests__/RolePlaySetupDrawer.test.tsx`, `__tests__/RolePlaySetupDrawer.scene-ownership.test.tsx`

- [ ] **Step 1: Write the failing tests.**
  - "orders the sections Character, Scene, Avatar, Behavior". The `h3` headings inside the sheet read in exactly that order.
  - "keeps Avatar Change and Open Scene Director enabled when the scene fails to load". Make the scene read reject. "Change" and "Open Scene Director" are not disabled, and the scene switch is.
- [ ] **Step 2: Run them and watch them fail.**
  - Run: `bunx vitest run src/components/Option/Playground/__tests__/RolePlaySetupDrawer.test.tsx src/components/Option/Playground/__tests__/RolePlaySetupDrawer.scene-ownership.test.tsx`
  - Expected: both FAIL.
- [ ] **Step 3: Implement.**
  - Reorder the sections.
  - Close the scene fieldset after the scene notes, Clear scene and Reset scene, so the Avatar section and "Open Scene Director" sit outside it.
  - Delete the three dead pieces. Delete the `returnFocusRef` prop too if nothing else reads it.
- [ ] **Step 4: Run the sheet's tests and the focus cases.**
  - Run: `bunx vitest run src/components/Option/Playground/__tests__/RolePlaySetupDrawer src/components/Option/Playground/__tests__/composer-one-name-one-home.test.tsx`
  - Expected: PASS, including CC-08's focus case.
- [ ] **Step 5: Commit** with `fix(chat): Character & scene follows the mockup's order and keeps unrelated actions enabled`.

### Task 4: Clear and Reset scene say what else they clear (finding 8)

**Files:**
- Modify: `apps/packages/ui/src/components/Option/Playground/role-play-scene.ts` (`:53-71`)
- Modify: `RolePlaySetupDrawer.tsx`, under Clear scene and Reset scene
- Modify: both catalogs. The new key is `composer.sceneAlsoClears`: "Also clears {{count}} Scene Director details."
- Test: `__tests__/role-play-scene.test.ts`, `__tests__/RolePlaySetupDrawer.scene-ownership.test.tsx`

**Interfaces:**
- Produces: `export function countHiddenSceneDetails(scene: <the scene type role-play-scene.ts already uses>): number`. It counts the non-empty Scene Director aspect fields that Clear and Reset remove. The switch and the notes don't count.

- [ ] **Step 1: Write the failing tests.**
  - "counts the Scene Director details the sheet doesn't show". A scene with two aspect fields set, plus notes, gives `2`. An empty scene gives `0`.
  - "says Clear scene also clears hidden Scene Director details". With two aspects set, the sheet shows "Also clears 2 Scene Director details.". With none, the line is absent.
- [ ] **Step 2: Run them and watch them fail.**
  - Run: `bunx vitest run src/components/Option/Playground/__tests__/role-play-scene.test.ts src/components/Option/Playground/__tests__/RolePlaySetupDrawer.scene-ownership.test.tsx`
  - Expected: FAIL.
- [ ] **Step 3: Implement** the function and the line. The line is `text-xs text-text-subtle`, and it is shown only when the count is above 0.
- [ ] **Step 4: Run the same command.** Expected: PASS.
- [ ] **Step 5: Commit** with `fix(chat): Clear and Reset scene say they also clear Scene Director details`.

## Part B: Lifetimes

### Task 5: Instructions and Style are chat-level in /chat

**Files:**
- Modify: `apps/packages/ui/src/store/model.tsx` (`getEffectiveSettingsState` `:231-245`, `applyActiveSettingsUpdate` `:247-295`, the store's state and actions, and `reset`)
- Modify: `apps/packages/ui/src/components/Option/Playground/Playground.tsx`: set the flag on mount and clear it on unmount
- Test: `apps/packages/ui/src/store/__tests__/model.chat-level.test.ts`

**Interfaces:**
- Produces:
  ```ts
  export const CHAT_LEVEL_SETTING_KEYS = ["systemPrompt", "systemPromptTemplateId", "temperature", "topP",
    "topK", "frequencyPenalty", "presencePenalty", "repeatPenalty"] as const
  // store state and action
  chatLevelKeys: readonly string[]            // default []
  setChatLevelKeys: (keys: readonly string[]) => void
  ```
- Behaviour:
  - While a key is in `chatLevelKeys`, an update to it goes to `globalSettings` even with an active scope, and is removed from that scope's settings.
  - The effective value of a chat-level key comes from `globalSettings` only.
  - `reset()` keeps `chatLevelKeys`.

- [ ] **Step 1: Write the failing tests.**
  - "keeps temperature and instructions across a model switch once chat-level keys are set":
    - `setChatLevelKeys(CHAT_LEVEL_SETTING_KEYS)`;
    - scope `"openai:a"`, then `updateSettings({ temperature: 0.2, systemPrompt: "x" })`;
    - scope `"openai:b"`;
    - the state has `temperature` 0.2 and `systemPrompt` "x".
  - "keeps per-model scoping for other settings". `numCtx` set under scope a is undefined under scope b.
  - "keeps per-model scoping when chat-level keys aren't set" (the side panel). `temperature` set under scope a is undefined under scope b.
  - "lets the chat-level value win over an older scoped one":
    - scoped `temperature` 0.9 under scope a, set before the flag;
    - then the flag, and `updateSettings({ temperature: 0.3 })`;
    - the state has 0.3.
- [ ] **Step 2: Run them and watch them fail.**
  - Run: `bunx vitest run src/store/__tests__/model.chat-level.test.ts`
  - Expected: the first and fourth FAIL.
- [ ] **Step 3: Implement the store change and the `Playground.tsx` effect.**
- [ ] **Step 4: Run the new file and the store's existing tests.**
  - Run: `bunx vitest run src/store/__tests__ src/components/Sidepanel/Chat`
  - Expected: PASS.
- [ ] **Step 5: Commit** with `feat(chat): instructions and style are chat-level settings in /chat`.

### Task 6: A table for each chat's tool state

**Files:**
- Modify:
  - `apps/packages/ui/src/db/dexie/types.ts`
  - `db/dexie/schema.ts` (table declaration, plus `this.version(21)` after version 20)
  - `db/dexie/chat.ts` (`removeChatHistory` `:400`, `deleteChatHistory` `:450-470`)
  - `db/dexie/helpers.ts` (next to `getCompareState`/`saveCompareState` at `:237-247`)
- Test: `apps/packages/ui/src/db/dexie/__tests__/chat-tool-state.test.ts`. Use fake-indexeddb, as `chat-search-index.test.ts` does.

**Interfaces:**
- Produces:
  ```ts
  export type ToolChoice = "none" | "auto" | "required"
  export type ChatStyleValues = Partial<Pick<ChatModelSettings,
    "temperature" | "topP" | "topK" | "frequencyPenalty" | "presencePenalty" | "repeatPenalty">>
  export type ChatToolStateRecord = {
    history_id: string
    webSearch: boolean
    toolChoice: ToolChoice
    instructions: { systemPrompt: string; templateId: string | null; selectedSystemPrompt: string | null }
    style: ChatStyleValues            // {} means the model default
    updatedAt: number
  }
  // helpers.ts
  export const getChatToolState: (historyId: string) => Promise<ChatToolStateRecord | undefined>
  export const saveChatToolState: (record: ChatToolStateRecord) => Promise<void>
  ```
- The schema change is `this.version(21).stores({ chatToolStates: 'history_id' })`. It is additive only, with no upgrade function.
- Both chat deletions delete the row inside their existing transaction, with `db.chatToolStates` added to its table list.

- [ ] **Step 1: Write the failing tests.**
  - "saves and reads a chat's tool state by history id".
  - "deletes a chat's tool state with the chat". Call `deleteChatHistory("h1")`, and `getChatToolState("h1")` is `undefined`.
- [ ] **Step 2: Run them and watch them fail.**
  - Run: `bunx vitest run src/db/dexie/__tests__/chat-tool-state.test.ts`
  - Expected: FAIL.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run them, plus the schema tests.**
  - Run: `bunx vitest run src/db/dexie/__tests__`
  - Expected: PASS.
- [ ] **Step 5: Commit** with `feat(chat): store each chat's tool state locally`.

### Task 7: One owner for each chat's values

**Files:**
- Create: `apps/packages/ui/src/utils/chat-tool-state.ts`, `apps/packages/ui/src/hooks/chat/useChatToolState.ts`
- Modify:
  - `hooks/useMessageOption.tsx`: mount next to `useCompareMode`.
  - `hooks/chat/useCompareMode.ts`: the load effect `:101-147` and the save effect `:149-192`.
  - `hooks/chat-helper/index.ts`: each place a new history's id is assigned (`:317`, `:417`, `:517`, `:780`).
  - `hooks/chat/useChatActions.ts:4780`: the compare path.
  - `hooks/chat-modes/normalChatMode.ts:1087`: the server mirror, when the chat started unsaved.
  - `hooks/chat/useClearChat.ts:140-143`.
  - `hooks/useLoadLocalConversation.ts:160-161` and `hooks/usePlaygroundSessionPersistence.tsx:884-895`: remove the instruction restores.
  - `components/Option/Playground/Playground.tsx:3328-3331`: the cockpit's "On until you turn it off." becomes "On for this chat.", on the same key.
- Test:
  - `hooks/chat/__tests__/useChatToolState.test.tsx` (fake-indexeddb)
  - `hooks/chat/__tests__/useCompareMode.hydration.test.tsx`
  - `hooks/chat/__tests__/useClearChat.new-chat-defaults.test.tsx`

**Interfaces:**
- Consumes: Task 5's chat-level keys and Task 6's helpers.
- Produces:
  ```ts
  // utils/chat-tool-state.ts
  export type ChatToolValues = Omit<ChatToolStateRecord, "history_id" | "updatedAt">
  export function captureChatToolValues(): ChatToolValues    // reads useStoreMessageOption + useStoreChatModelSettings
  export function applyChatToolValues(values: ChatToolValues): void
  export function legacyChatToolValues(lastUsedPrompt?: { prompt_id?: string; prompt_content?: string } | null,
    libraryContent?: string | null): ChatToolValues
  export function markChatCreatedFromDraft(historyId: string): void
  export function isChatCreatedFromDraft(historyId: string): boolean
  // hooks/chat/useChatToolState.ts
  export function useChatToolState(historyId: string | null): void
  ```
- Rules for `useChatToolState`:
  - **Unsaved chats.** `null` and `"temp"` are never loaded or saved.
  - **When the id changes to a saved one:**
    - If a record exists, apply it.
    - If there is none and `isChatCreatedFromDraft(id)` is true, save the current values without applying anything (carry-over).
    - Otherwise apply `legacyChatToolValues(<that chat's chatHistories.last_used_prompt>)` and save it. If the prompt has an id, use the library prompt's content when `prompt_content` is empty, as the removed restore did.
  - **Saving.**
    - A `subscribe` on both stores saves on every change to a tracked field, with no debounce.
    - It saves only when the store's current `historyId` equals the id whose record has finished loading.
    - So writes made while a chat is still loading never land in it.
- `markChatCreatedFromDraft` is called *before* each `setHistoryId(newId)` that turns an unsaved chat into a saved one.
- `useCompareMode`:
  - Its load effect treats `isChatCreatedFromDraft(id)` like `compareNewHistoryIdsRef.has(id)`.
  - It saves once when it carries over. Today the first save is skipped because `compareHydratingRef` is still true.
- New chat (`useClearChat`):
  - replaces `if (defaultInternetSearchOn) setWebSearch(true)` with `setWebSearch(Boolean(defaultInternetSearchOn))`;
  - adds `setToolChoice("none")` and `setSelectedSystemPrompt(null)`.

- [ ] **Step 1: Write the failing tests.**
  - **Hook:**
    - "restores a chat's web search, model tools, instructions and style when it opens".
    - "keeps each chat's values apart when switching chats". Chat A has web search on and B has it off; switch A → B → A.
    - "carries an unsaved chat's values into its first save":
      - web search on, Always, typed "Be brief", temperature 0.2;
      - `markChatCreatedFromDraft("h9")`, then `setHistoryId("h9")`;
      - the stored record and the stores both hold those values.
    - "opens a chat saved before this change with its last used prompt and default values". A history row with `last_used_prompt: { prompt_content: "Old" }` and no record gives web search false, `toolChoice` `"none"`, style `{}` and `systemPrompt` "Old".
    - "opens a chat saved before this change with default instructions, not the previous chat's". The previous chat typed "Leak"; the opened legacy chat has no `last_used_prompt`; `systemPrompt` is "".
    - "never stores a temporary chat's values". With `"temp"`, `getChatToolState("temp")` is `undefined` after a change.
  - **Compare:** "keeps compare models when an unsaved chat is first saved":
    - compare on with two models, then mark and set id `"h9"`;
    - the store keeps both models;
    - `getCompareState("h9")` returns them.
  - **New chat:**
    - "starts a new chat with web search from the Settings default". With the default false and web search on, New chat turns it off.
    - "starts a new chat with model tools off and default instructions".
- [ ] **Step 2: Run them and watch them fail.**
  - Run: `bunx vitest run src/hooks/chat/__tests__/useChatToolState.test.tsx src/hooks/chat/__tests__/useCompareMode.hydration.test.tsx src/hooks/chat/__tests__/useClearChat.new-chat-defaults.test.tsx`
  - Expected: FAIL.
- [ ] **Step 3: Implement the module, the hook, the marks, the Compare change, the New chat defaults and the two removals.**
- [ ] **Step 4: Run them, plus every suite that touches chat loading.**
  - Run: `bunx vitest run src/hooks src/components/Option/Playground/__tests__/Playground.conversation-reset.integration.test.tsx`
  - Expected: the new tests PASS.
  - Existing tests that asserted the removed `last_used_prompt` restores now assert it through the hook. Rewrite each one to open the chat with the hook mounted, and keep its expected prompt.
- [ ] **Step 5: Commit** with `feat(chat): web search, model tools, instructions and style belong to each chat`.

### Task 8: Whether Search & Context is open is not stored

**Files:**
- Modify: `PlaygroundForm.tsx:1235-1238`: `useStorage("playgroundKnowledgeSearchOpen", false)` becomes `React.useState(false)`.
- Before changing it, run `grep -rn "playgroundKnowledgeSearchOpen" src` and move every other reader to the prop.
- Test: `__tests__/PlaygroundForm.signals.guard.test.ts`

- [ ] **Step 1: Write the failing test** "doesn't store whether Search & Context is open". No non-test file under `src` contains `"playgroundKnowledgeSearchOpen"`.
- [ ] **Step 2: Run it and watch it fail.**
  - Run: `bunx vitest run src/components/Option/Playground/__tests__/PlaygroundForm.signals.guard.test.ts`
  - Expected: FAIL.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run it, plus the knowledge panel tests.**
  - Run: `bunx vitest run src/components/Option/Playground/__tests__/PlaygroundForm.signals.guard.test.ts src/components/Option/Knowledge`
  - Expected: PASS.
- [ ] **Step 5: Commit** with `fix(chat): Search & Context opens closed in every chat`.

## Part C: Style

### Task 9: The values actually sent, and which preset they match

**Files:**
- Modify: `apps/packages/ui/src/models/chat-sampling-defaults.ts`
- Modify: `models/index.ts:219-225`: use the shared per-model lookup.
- Create: `apps/packages/ui/src/components/Option/Playground/style-presets.ts`
- Test: `models/__tests__/resolve-sent-sampling.test.ts`, `components/Option/Playground/__tests__/style-presets.test.ts`

**Interfaces:**
- Produces:
  ```ts
  // models/chat-sampling-defaults.ts
  export type SamplingLayers = { chat: ChatStyleValues; perModel?: ChatStyleValues | null; device?: ChatStyleValues | null }
  export function resolveSentSampling(layers: SamplingLayers): { temperature: number; topP: number }
  export async function getSavedModelSettings(modelId: string): Promise<ChatStyleValues | null>
  // style-presets.ts
  export const STYLE_PRESET_KEYS = ["creative", "balanced", "precise"] as const
  export type StylePresetKey = (typeof STYLE_PRESET_KEYS)[number]
  export function chatStyleIsSet(chat: ChatStyleValues): boolean
  export function matchStylePreset(chat: ChatStyleValues): StylePresetKey | null
  export function styleValueLine(chat: ChatStyleValues, sent: { temperature: number; topP: number }, t: TFunction): string
  ```
- `resolveSentSampling` resolves each value with `??` in this order: chat, then per-model, then device, then `CHAT_REQUEST_SAMPLING_FALLBACKS` (temperature 0.7, top-p 1).
- `getSavedModelSettings` is today's lookup from `models/index.ts:220-224`: the provider-qualified id, then the bare id.
- `matchStylePreset` compares only this chat's own values, using the `PRESETS` values from `ParameterPresets.tsx`.

| Key | English |
|---|---|
| `composer.tools.styleValues` | "Temperature {{temperature}} · top-p {{topP}}" |
| `composer.tools.styleModelDefault` | "Model default · temperature {{temperature}} · top-p {{topP}}" |
| `composer.tools.styleCustom` | "Custom: temperature {{temperature}} · top-p {{topP}}" |

- [ ] **Step 1: Write the failing tests.**
  - "uses this chat's value before saved model settings, device defaults and built-in defaults". Chat temperature 0.2, per-model 0.5 and device 0.9 give 0.2. Chat `{}` gives 0.5.
  - "keeps a saved 0 instead of skipping it". Per-model temperature 0 gives 0.
  - "falls back to temperature 0.7 and top-p 1".
  - "matches Balanced from this chat's values". `{ temperature: 0.7, topP: 0.9, topK: 40 }` gives `"balanced"`.
  - "matches no preset for the model default". `{}` gives `null`.
  - "reads Model default with the values actually sent". Chat `{}` with sent `{ temperature: 0.5, topP: 0.8 }` gives "Model default · temperature 0.5 · top-p 0.8".
  - "reads Custom for values that match no preset". Chat `{ temperature: 0.4 }` with sent `{ temperature: 0.4, topP: 1 }` gives "Custom: temperature 0.4 · top-p 1".
- [ ] **Step 2: Run them and watch them fail.**
  - Run: `bunx vitest run src/models/__tests__/resolve-sent-sampling.test.ts src/components/Option/Playground/__tests__/style-presets.test.ts`
  - Expected: FAIL.
- [ ] **Step 3: Implement.** Then switch `models/index.ts` to `getSavedModelSettings`.
- [ ] **Step 4: Run them, plus the model request tests.**
  - Run: `bunx vitest run src/models src/components/Option/Playground/__tests__/style-presets.test.ts`
  - Expected: PASS.
- [ ] **Step 5: Commit** with `feat(chat): compute the sampling values a chat actually sends`.

### Task 10: The Style row

**Files:**
- Create:
  - `apps/packages/ui/src/hooks/playground/useChatStyle.ts`
  - `apps/packages/ui/src/components/Option/Playground/ToolsStyleRow.tsx`
- Test:
  - `hooks/playground/__tests__/useChatStyle.test.tsx`
  - `components/Option/Playground/__tests__/ToolsStyleRow.test.tsx`

**Interfaces:**
- Consumes: Task 9's functions, `useChatSettingsRecord` (`hooks/chat/useChatSettingsRecord.ts`), and `PRESETS`.
- Produces:
  ```ts
  export type ChatStyle = {
    preset: StylePresetKey | null; isSet: boolean; valueLine: string
    choose: (key: StylePresetKey) => void; reset: () => void
  }
  export function useChatStyle(input: { modelId: string | null; historyId: string | null;
    serverChatId: string | null; savedCharacterChat: boolean }): ChatStyle
  export const ToolsStyleRow: React.FC<{ style: ChatStyle }>
  ```
- **Store path:**
  - `choose` calls `updateSettings(PRESETS[key].settings)`.
  - `reset` sets the six style keys to `undefined`.
- **Saved character chat path:**
  - `choose` writes `chatGenerationOverride: { ...current, enabled: true, temperature, top_p, repetition_penalty }` through the record's `updateSettings`.
  - `reset` writes `enabled: false`.
  - The value line reads the override while it is enabled.
- **The row:**
  - three buttons with `aria-pressed`, in a `role="group"` named "Style";
  - none is pressed when `preset` is null;
  - the row's name is "Style", and its value is `valueLine`.

- [ ] **Step 1: Write the failing tests.**
  - "presses no preset and reads Model default in a new chat".
  - "presses Balanced and sets its values when it is picked". The store has temperature 0.7 and topP 0.9, and Balanced has `aria-pressed="true"`.
  - "writes the chat's generation override in a saved character chat":
    - choosing Precise calls the record's `updateSettings` with `chatGenerationOverride` containing `{ enabled: true, temperature: 0.2, top_p: 0.8, repetition_penalty: 1 }`;
    - the store's temperature stays undefined.
  - "returns to the model default". After `choose("creative")` then `reset()`, `isSet` is false and the six keys are undefined.
- [ ] **Step 2: Run them and watch them fail.**
  - Run: `bunx vitest run src/hooks/playground/__tests__/useChatStyle.test.tsx src/components/Option/Playground/__tests__/ToolsStyleRow.test.tsx`
  - Expected: FAIL.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run the same command.** Expected: PASS.
- [ ] **Step 5: Commit** with `feat(chat): an inline Style row that shows what is sent`.

## Part D: Moves out of the panel

Each task removes its control from today's panel in the same commit, so the panel never has two homes for one feature.

### Task 11: Compare lives in the model picker; Modes goes

**Files:**
- Modify:
  - `ChatModelSelectorDropdown.tsx`: footer `:301-316`, plus a new optional prop.
  - `CompareToggle.tsx`: optional `autoOpenAddModels`.
  - `PlaygroundForm.tsx`: `compareControl` `:3413-3425`; Modes `:5522-5534`; the Modes prop at the toolbar mount; a Compare entry beside the picker while Compare is on.
  - `ComposerToolbar.tsx`: `modeLauncherButton` and `compareControl` slots.
- Delete: `PlaygroundModeLauncher.tsx` and its tests.
- New key: `compare.withAnotherModel`: "Compare with another model…".
- Test:
  - `__tests__/ChatModelSelectorDropdown.compare.test.tsx`
  - `__tests__/composer-one-name-one-home.test.tsx` (rewrite the cases at `:137`, `:329`, `:341`)
  - `__tests__/composer-toolbar-size-tokens.guard.test.tsx`

**Interfaces:**
- Produces:
  - `footerAction?: { label: string; onClick: () => void; disabled?: boolean; reason?: string }` on `ChatModelSelectorDropdown`. It renders above "Help me choose a model".
  - `autoOpenAddModels?: boolean` on `CompareToggle`. The Add models popover starts open.
- PlaygroundForm passes `footerAction` only while `compareFeatureEnabled`:
  - its click calls `toggleCompareMode()` when Compare is off, and marks the toggle to auto-open;
  - it is disabled with the saved role-play reason (call 8).
- `CompareToggle` renders beside the picker only while Compare is on.
- Alt+Shift+C and the empty-state starter are unchanged.

- [ ] **Step 1: Write the failing tests.**
  - "offers Compare with another model at the foot of the picker". With `footerAction`, the open menu shows "Compare with another model…", and clicking it calls `onClick` once.
  - "adds no footer action without the prop".
  - CC-08, rewritten from `:137`: "starts Compare from the model picker, not from Modes". No `PlaygroundModeLauncher.tsx` exists, and no non-test source references `playground:composer.modes`.
  - CC-08, rewritten from `:329`/`:341`: "opens Character & scene from its Tools control". Clicking `composer-role-play-setup` opens the sheet, and closing it returns focus there.
- [ ] **Step 2: Run them and watch them fail.**
  - Run: `bunx vitest run src/components/Option/Playground/__tests__/ChatModelSelectorDropdown.compare.test.tsx src/components/Option/Playground/__tests__/composer-one-name-one-home.test.tsx`
  - Expected: FAIL.
- [ ] **Step 3: Implement. Delete Modes and update the size-token guard.**
- [ ] **Step 4: Run the picker's, toolbar's and Compare tests.**
  - Run: `bunx vitest run src/components/Option/Playground/__tests__/ChatModelSelectorDropdown src/components/Option/Playground/__tests__/ComposerToolbar src/components/Option/Playground/__tests__/composer src/components/Option/ResearchWorkspace src/hooks/chat/__tests__/useCompareMode`
  - Expected: PASS.
- [ ] **Step 5: Commit** with `feat(chat): Compare starts from the model picker; Modes is gone`.

### Task 12: Defaults for new chats live in Settings

**Files:**
- Modify:
  - `components/Option/Settings/ChatSettings.tsx`: a row in "Chat behavior", plus its `data/settings-index.ts` entry.
  - `ComposerToolbar.tsx`: delete the formatting guide toggle `:770-784`, its summary item `:618-625` and its `hiddenAttention` entry `:353`.
  - `PlaygroundToolsPopover.tsx:164-208`: delete "Simple search mode" and "Default on for new chats", and keep "Open web search settings".
  - `PlaygroundForm.tsx:2048-2050` and `:4356-4358`, and `hooks/chat/useChatActions.ts:4287`, `:4430`: drop `systemPromptAppendix` from `unsupportedContext`.
  - the native character send: make sure no appendix is added. Check `hooks/chat/native-history-character-send.ts`.
  - `InstructionsSheet.tsx:313`: the line reads "Also sent: Markdown formatting guide · change in Settings". "change in Settings" is a link to `/settings/chat`, and the line is hidden in saved character chats.

**Copy** (`settings` namespace in both catalogs):

| Key | English |
|---|---|
| `formatAnswersMarkdown` | "Ask models to format answers in Markdown" |
| `formatAnswersMarkdownHelp` | "Adds a short formatting guide to what each chat sends. Not sent in saved character chats." |
| `defaultInstructions` | "Default instructions" |
| `defaultInstructionsHelp` | "Sent in new chats until you give a chat its own instructions." |

- The Markdown row uses `useStorage(PLAYGROUND_APPEND_FORMATTING_GUIDE_PROMPT_STORAGE_KEY, false)`, the same key, so existing choices carry over.
- The Default instructions field is a textarea that reads `systemPromptForNonRagOption()` and saves with `setSystemPromptForNonRagOption` (`services/tldw-server.ts:621-629`) on blur.

- Test:
  - `components/Option/Settings/__tests__/ChatSettings.format-markdown.test.tsx`
  - `hooks/chat/__tests__/native-character-preflight.formatting.test.ts`
  - `__tests__/InstructionsSheet.test.tsx`
  - CC-08 (rewrite `:153`)

- [ ] **Step 1: Write the failing tests.**
  - "keeps the Markdown formatting choice on the same key". With storage `playgroundAppendFormattingGuidePrompt: true`, the Settings switch is on. Toggling it writes `false`.
  - "edits the default instructions new chats start from". The field shows the stored default. Typing "Be concise" and blurring calls `setSystemPromptForNonRagOption("Be concise")`.
  - "sends a saved character chat with Markdown formatting on, without the guide":
    - with the key on, `validateNativeCharacterConfiguration` doesn't throw;
    - the native request's system text doesn't contain the guide's first line (`utils/output-formatting-guide.ts:4`).
  - InstructionsSheet: "points the formatting guide line at Settings". The link "change in Settings" has `href` `/settings/chat`.
  - InstructionsSheet: "hides the formatting guide line in a saved character chat".
  - CC-08, rewritten from `:153`: "keeps new-chat defaults in Settings, not in Tools or More tools":
    - no `composer-formatting-guide-toggle`;
    - More tools has no "Simple search mode" and no "Default on for new chats".
- [ ] **Step 2: Run them and watch them fail.**
  - Run: `bunx vitest run src/components/Option/Settings/__tests__/ChatSettings.format-markdown.test.tsx src/hooks/chat/__tests__/native-character-preflight.formatting.test.ts src/components/Option/Playground/__tests__/InstructionsSheet.test.tsx src/components/Option/Playground/__tests__/composer-one-name-one-home.test.tsx`
  - Expected: FAIL.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run them, plus the toolbar, popover and send-path suites.**
  - Run: `bunx vitest run src/components/Option/Settings src/components/Option/Playground/__tests__ src/hooks/chat`
  - Expected: PASS, apart from known failures.
- [ ] **Step 5: Commit** with `feat(chat): Markdown formatting is a Settings default and never blocks a character chat`.

### Task 13: The token meter sits in the bottom bar; readouts go

**Files:**
- Modify:
  - `TokenProgressBar.tsx`: optional `costLine?: string | null`, shown as the tooltip's last line.
  - `CostEstimation.tsx`: extract `useSessionCost(modelId, provider, messages): string | null` from `SessionCostEstimation` `:213-289`.
  - `ComposerToolbar.tsx`: delete the readouts row `:785-809` and the neutral filter `:359-365`; add a `tokenMeter` slot beside the model picker.
  - `PlaygroundForm.tsx:3402-3412`: pass `costLine` in pro mode only.
  - `PlaygroundContextWindowModal.tsx`: a "Session insights" button that opens session insights.
- Test: `__tests__/TokenProgressBar.test.tsx`, `__tests__/ComposerToolbar.test.tsx` (`:707` Session readout), `__tests__/PlaygroundContextWindowModal.insights.test.tsx`

- [ ] **Step 1: Write the failing tests.**
  - "adds the cost to the token meter's tooltip when given". Hovering shows "Cost: $0.01" when `costLine` is "Cost: $0.01", and no cost line without it.
  - ComposerToolbar, rewritten from `:707`: "shows the token meter beside the model picker, not as a readout in Tools". `tokenMeter` renders outside `composer-options-panel`, and the panel has no Session or Chat readout.
  - "opens Session insights from the context window".
- [ ] **Step 2: Run them and watch them fail.**
  - Run: `bunx vitest run src/components/Option/Playground/__tests__/TokenProgressBar.test.tsx src/components/Option/Playground/__tests__/ComposerToolbar.test.tsx src/components/Option/Playground/__tests__/PlaygroundContextWindowModal.insights.test.tsx`
  - Expected: FAIL.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run the same command plus `ComposerToolbar.customize.test.tsx`.**
  - Rewrite its `:738` Pro "Session cost" case so cost is found in the meter's tooltip.
  - Expected: PASS.
- [ ] **Step 5: Commit** with `feat(chat): the token meter leaves Tools and carries the session cost`.

### Task 14: Improve sits beside Send when the draft has text

**Files:**
- Modify:
  - `ComposerToolbar.tsx`: delete the `promptAssistAction` slot in the panel `:715`; add `improveAction` before `composer-inline-send-control` `:962`.
  - `PlaygroundForm.tsx:5985-6011`: build it compact, without `showLabel`, and pass it only when `form.values.message.trim()` is non-empty.
- Test: `__tests__/ComposerToolbar.test.tsx`, `components/Chat/composer/__tests__/PromptAssistComposerAction.shell-wiring.test.ts:152`, CC-08 (new case)

- [ ] **Step 1: Write the failing tests.**
  - "shows Improve just before Send". `improveAction` renders as the previous sibling of `composer-inline-send-control`.
  - The shell-wiring guard, rewritten: "mounts Improve beside Send only when the draft has text". PlaygroundForm passes `improveAction` behind `message.trim()`.
  - CC-08: "keeps Improve beside Send, not in Tools". `composer-options-panel` has no "Improve prompt".
- [ ] **Step 2: Run them and watch them fail.**
  - Run: `bunx vitest run src/components/Option/Playground/__tests__/ComposerToolbar.test.tsx src/components/Chat/composer/__tests__/PromptAssistComposerAction.shell-wiring.test.ts src/components/Option/Playground/__tests__/composer-one-name-one-home.test.tsx`
  - Expected: FAIL.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run the same command.** Expected: PASS.
- [ ] **Step 5: Commit** with `feat(chat): Improve sits beside Send while there is a draft`.

### Task 15: "Advanced model settings", by one name

**Files:**
- Modify:
  - `components/Common/Settings/CurrentChatModelSettings.tsx`: optional `title?: string`, used for the Drawer and Modal title (`:1333-1362`). The en `common:modelSettings.scopeHelp` is reworded (below).
  - `PlaygroundForm.tsx:7681`: pass `title`.
  - `PlaygroundForm.tsx:7300-7337`: the nextgen "Change model" opens the model picker (`openModelApiSelector`), not Chat settings.
  - `ComposerToolbar.tsx:747-755`: the "Chat settings" button reads "Advanced model settings" until Task 18 moves it to the footer.
- Test:
  - `components/Common/Settings/__tests__/CurrentChatModelSettings.title.test.tsx`
  - CC-08 (new case)
  - `__tests__/Playground.horizon0d-retire-pro-and-state.test.tsx:172` (update if it names the window)

**Copy:**

| Key | English |
|---|---|
| `composer.tools.advancedSettings` | "Advanced model settings" |
| `scopeHelp` | "Temperature, top-p, top-k and penalties are saved with this chat; Style in Tools sets them too. Other Model and Advanced parameters are defaults for the selected model. Save applies staged defaults and scene edits to future turns. API/model choices apply immediately; conversation controls save separately to this chat." |

- [ ] **Step 1: Write the failing tests.**
  - "uses the given title". With `title="Advanced model settings"` the dialog is named that. Without it, it is named "Current Chat Model Settings".
  - CC-08: "names Advanced model settings once in /chat". No /chat English string or fallback says "Chat settings" for this window.
  - A nextgen brief test: "opens the model picker from Change model".
- [ ] **Step 2: Run them and watch them fail.**
  - Run: `bunx vitest run src/components/Common/Settings/__tests__/CurrentChatModelSettings.title.test.tsx src/components/Option/Playground/__tests__/composer-one-name-one-home.test.tsx`
  - Expected: FAIL.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run them, plus the settings and side panel suites.**
  - Run: `bunx vitest run src/components/Common/Settings src/components/Sidepanel src/components/Option/Playground/__tests__/composer-one-name-one-home.test.tsx`
  - Expected: PASS.
- [ ] **Step 5: Commit** with `feat(chat): one name for the advanced model settings window`.

## Part E: Rows and the panel

### Task 16: The Model tools row

**Files:**
- Create: `apps/packages/ui/src/components/Option/Playground/ToolsModelToolsRow.tsx`
- Modify:
  - `hooks/playground/useMcpToolsControl.ts` (labels `:113-182`);
  - both catalogs: `composer.toolChoiceNone` "Off", `composer.toolChoiceRequired` "Always";
  - `PlaygroundForm.tsx:4881-4889`: the MCP tools resource is also visible while the Model tools menu is open.
- Delete: `PlaygroundMcpControl.tsx` once Task 18 stops rendering it, in that task.
- Test: `__tests__/ToolsModelToolsRow.test.tsx`, `__tests__/PlaygroundForm.signals.guard.test.ts`

**Interfaces:**
- Produces:
  ```ts
  export const ToolsModelToolsRow: React.FC<{
    choice: ToolChoice; onChoiceChange: (c: ToolChoice) => void
    toolCount: number; loading: boolean; unavailableReason: string | null
    savedCharacterChat: boolean; onMenuOpenChange: (open: boolean) => void; onConfigure: () => void }>
  ```
- **Trigger:** `data-testid="mcp-tools-toggle"`; it shows the choice's label and is disabled when `unavailableReason` is set.
- **Menu:**
  - Off, Auto and Always, which send `none`, `auto` and `required`;
  - Auto and Always are disabled while loading or with 0 tools;
  - Always is also disabled in a saved character chat;
  - "Configure tools" at the end.
- **Value line:**
  - "{{count}} MCP tools available" (`composer.tools.modelToolsCount`);
  - or the reason;
  - or, before the first check, "Open the menu to check for MCP tools" (`composer.tools.modelToolsUnchecked`).
- **Row name:** "Model tools" (`composer.tools.modelTools`).

- [ ] **Step 1: Write the failing tests.**
  - "names the choices Off, Auto and Always and sends none, auto and required". Clicking Always calls `onChoiceChange("required")`.
  - "starts checking for tools when the menu opens". `onMenuOpenChange(true)` is called on open.
  - "shows how many MCP tools are available". A count of 12 gives "12 MCP tools available".
  - "says why model tools are unavailable". With reason "MCP tools are offline", the value is that and the trigger is disabled.
  - "doesn't offer Always in a saved character chat".
  - Guard: "makes MCP tools visible while the Model tools menu is open". PlaygroundForm's MCP visibility reads the menu's open state.
- [ ] **Step 2: Run them and watch them fail.**
  - Run: `bunx vitest run src/components/Option/Playground/__tests__/ToolsModelToolsRow.test.tsx src/components/Option/Playground/__tests__/PlaygroundForm.signals.guard.test.ts`
  - Expected: FAIL.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run the same command plus `src/components/Option/Playground/__tests__/usePlaygroundRawPreview.mcp-tools.test.tsx`.** Expected: PASS.
- [ ] **Step 5: Commit** with `feat(chat): a Model tools row that says Off, Auto or Always and loads its count`.

### Task 17: One row shape and the remaining value lines

**Files:**
- Create:
  - `apps/packages/ui/src/components/Option/Playground/tools-rows.ts`
  - `apps/packages/ui/src/components/Option/Playground/ToolsRow.tsx`
- Test: `__tests__/tools-rows.test.ts`, `__tests__/ToolsRow.test.tsx`

**Interfaces:**
- Produces:
  ```ts
  export type ToolsRowId = "sources" | "webSearch" | "instructions" | "character" | "style" | "modelTools" | "interactive"
  export type RowState = { value: string; disabled: boolean; reason: string | null }
  export function sourcesValueLine(i: { pinned: number; tabs: number; files: number; sourcesOnly: boolean }, t: TFunction): string
  export function webSearchRowState(i: { on: boolean; sourcesOnly: boolean; savedRoleplay: boolean }, t: TFunction): RowState
  export function characterValueLine(i: { name: string | null; sceneOn: boolean }, t: TFunction): string
  export function interactiveRowState(i: { on: boolean; savedRoleplay: boolean; sending: boolean }, t: TFunction): RowState
  export const ToolsRow: React.FC<{ id: ToolsRowId; icon: LucideIcon; name: string; value: string;
    reason?: string | null; control: React.ReactNode }>
  ```
- `ToolsRow` renders `<div data-tools-row={id}>` holding the icon, the name, the value line (`id="tools-row-<id>-value"`) and the control.
  - The control is described by the value line through `aria-describedby`.
  - When `reason` is set, it replaces the value line.

**Copy** (`playground` namespace, `composer.tools.*`):

| Key | English |
|---|---|
| `thisChat` | "This chat" |
| `thisChatHint` | "Saved with this conversation" |
| `nextMessage` | "Next message only" |
| `nextMessageHint` | "Turns off after you send" |
| `sources` | "Sources" |
| `sourcesPinned` | "{{count}} pinned" |
| `sourcesNone` | "Nothing pinned" |
| `sourcesOnly` | "answers only from sources" |
| `webSearchOn` | "Searches the web before each answer" |
| `off` | "Off" |
| `webSearchSourcesOnly` | "Off while answers come only from your sources" |
| `savedRoleplayBlocked` | "Not available in a saved role-play chat. Start a new chat to use it." |
| `character` | "Character" |
| `characterNone` | "None" |
| `characterSceneOn` | "{{name}} · scene on" |
| `interactive` | "Interactive response" |
| `interactiveHint` | "Answer with an interactive view (OpenUI)" |
| `newChatDefaults` | "Defaults for new chats" |
| `newChatDefaultsHint` | "Markdown formatting and other chat defaults · Settings" |
| `advancedSettingsHint` | "Context window, sampling, request overrides" |

Tabs and files reuse `composer.contextTabs` and `composer.contextFiles`.

- [ ] **Step 1: Write the failing tests.**
  - "lists pinned results, tabs and files". `{ pinned: 2, tabs: 3, files: 0 }` gives "2 pinned · 3 tabs".
  - "says Nothing pinned".
  - "adds answers only from sources". Nothing pinned with `sourcesOnly` gives "Nothing pinned · answers only from sources".
  - "turns Web search off with the reason while answers come only from sources". The result is disabled with reason "Off while answers come only from your sources".
  - "turns Web search off with the reason in a saved role-play chat".
  - "reads the character and whether the scene is on". This gives "Ada Lovelace · scene on", or "None".
  - "disables Interactive response in a saved role-play chat".
  - ToolsRow: "describes its control with the value line". The control's `aria-describedby` points at the element whose text is the value.
- [ ] **Step 2: Run them and watch them fail.**
  - Run: `bunx vitest run src/components/Option/Playground/__tests__/tools-rows.test.ts src/components/Option/Playground/__tests__/ToolsRow.test.tsx`
  - Expected: FAIL.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run the same command.** Expected: PASS.
- [ ] **Step 5: Commit** with `feat(chat): one row shape for Tools and the value lines it shows`.

### Task 18: The Tools panel: two groups of rows

**Files:**
- Create:
  - `apps/packages/ui/src/components/Option/Playground/ComposerToolsPanel.tsx`
  - `apps/packages/ui/src/components/Option/Playground/hooks/useComposerToolsRows.tsx`
- Modify:
  - `ComposerToolbar.tsx`: replace the panel's content `:636-849` with a `toolsPanel` slot. Delete:
    - the summary line `:603-635`;
    - the Generation style window (`:247`, `:316`, `:433`, `:447-457`, `:756-765`);
    - `<ParameterPresets>` `:766`;
    - the column groups and their props (`researchLaunchButton`, `mcpControl`, `openUIRequestButton`, the character select, the role-play setup button, Chat settings).
  - `PlaygroundForm.tsx`: build the rows with `useComposerToolsRows`; delete `openUIRequestButton` `:5850-5875` and `mcpControl` `:5827`.
  - Delete `PlaygroundMcpControl.tsx`.
  - Delete the stale `composer.groups.*` keys from both catalogs after a grep shows no use.
- Test:
  - `__tests__/ComposerToolsPanel.test.tsx`
  - the toolbar suites:
    - `ComposerToolbar.test.tsx`: `:210`, `:477-494`, `:501`, `:604-700`
    - `ComposerToolbar.customize.test.tsx`: `:203`, `:369`, `:507`, `:654`, `:738`
    - `ComposerToolbar.role-play-mobile.test.tsx`
  - `PlaygroundForm.role-play-starter.integration.test.tsx`: `:5134-5171`
  - the source guards listed in Step 4
  - CC-08 (rewrite `:353`)

**Interfaces:**
- Consumes: Tasks 10, 16 and 17. Plus `useInstructionsSummary` and `instructionsSourceLabel` (`InstructionsSheet.tsx:26`), and `isSavedRoleplayConversation`.
- Produces:
  ```ts
  export const ComposerToolsPanel: React.FC<{ thisChat: React.ReactNode; nextMessage: React.ReactNode;
    onOpenAdvancedSettings: () => void; onOpenNewChatDefaults: () => void }>
  export function useComposerToolsRows(input: /* the values PlaygroundForm already has */): { thisChat: React.ReactNode; nextMessage: React.ReactNode }
  export function focusToolsRow(id: ToolsRowId): void   // in ComposerToolsPanel.tsx
  ```
- `focusToolsRow` focuses the first enabled `button` or `[role=switch]` inside `[data-tools-row=id]`, on the next animation frame.
- **Layout:**
  - The panel keeps `<section id="composer-options-panel" aria-label="Composer tools">`.
  - **This chat** is a `role="group"` labelled by its heading, with the hint under it.
    - Rows: Sources, Web search (only when `hasWebSearch`), Instructions, Character, Style, Model tools.
    - `md:grid-cols-2`, and one column below `md`.
  - **Next message only:** the Interactive response row.
  - **Footer:** two link buttons with their hints. "Advanced model settings" opens `CurrentChatModelSettings`. "Defaults for new chats" navigates to `/settings/chat`.
- **Controls:**
  - Sources is a chevron button (`knowledge-search-toggle`) that opens Search & Context.
  - Web search is an antd `Switch` (`web-search-toggle`).
  - Instructions (`composer-instructions-button`) and Character (`composer-role-play-setup`) are chevron buttons that open their sheets.
  - Interactive response is a `Switch` (`openui-request-mode-toggle`).

- [ ] **Step 1: Write the failing tests.**
  - "groups the rows under This chat and Next message only". There are two groups named "This chat" and "Next message only", and their row names are in mockup order.
  - "says each group's lifetime". The texts "Saved with this conversation" and "Turns off after you send" are present.
  - "opens Advanced model settings and Defaults for new chats from the footer".
  - "focuses a row's control". `focusToolsRow("style")` focuses the Style row's first preset button.
  - CC-08, rewritten from `:353`: "keeps character, scene and avatar in one Character & scene home". The Character row is the only Tools control that opens the sheet, and there is no character select in Tools.
  - CC-08: "has one Style home". There is no "Generation style" string in /chat English copy or fallbacks.
- [ ] **Step 2: Run them and watch them fail.**
  - Run: `bunx vitest run src/components/Option/Playground/__tests__/ComposerToolsPanel.test.tsx src/components/Option/Playground/__tests__/composer-one-name-one-home.test.tsx`
  - Expected: FAIL.
- [ ] **Step 3: Implement.** Then rewrite the toolbar and integration cases listed under Files so they find the same controls by their row names.
- [ ] **Step 4: Run every suite the panel touches.**
  - Run: `bunx vitest run src/components/Option/Playground src/components/Chat/composer src/tutorials`
  - Expected: PASS, apart from known failures.
  - Update these source guards where they read the old grid:
    - `Playground.responsive-parity.guard.test.ts:56-126`
    - `Playground.cockpit-regression.guard.test.ts:60`
    - `Playground.horizon0c-layout-a11y.test.tsx:33`
    - `PlaygroundForm.signals.guard.test.ts:33`
    - `tutorials/__tests__/p1-target-contracts.test.ts:134`
  - Each keeps its intent, and none is deleted.
- [ ] **Step 5: Check the ratchet.**
  - Run: `wc -l src/components/Option/Playground/PlaygroundForm.tsx`
  - Expected: no more than the line count at the start of this task.
- [ ] **Step 6: Commit** with `feat(chat): Tools shows rows grouped by how long they last`.

## Part F: Chips

### Task 19: Each chip opens its row (finding 7)

**Files:**
- Modify:
  - `hooks/usePlaygroundContextItems.ts`: the item set;
  - `ComposerToolbar.tsx`: delete the overrides at `:488-495`, the strip's id allow-list `:332-344`, and the tabs and files buttons `:566-591`;
  - `PlaygroundForm.tsx`: pass `focusToolsRow`.
- Test: `__tests__/usePlaygroundContextItems.role-play.test.tsx`, `__tests__/usePlaygroundContextItems.rows.test.tsx`, `__tests__/ComposerToolbar.test.tsx:554-604`

**Interfaces:**
- Consumes: `focusToolsRow`, Task 10's `ChatStyle`, Task 17's value lines, and the Instructions source label.
- New hook input: `onFocusToolsRow: (id: ToolsRowId) => void`.
- **The item set:**

| Chip | Shown when | Body | × |
|---|---|---|---|
| `sources` | anything pinned, tabs, files, or `sourcesOnly` | `onFocusToolsRow("sources")` | none |
| `webSearch` | web search on | focus row | turns it off (today's) |
| `instructions` | the source is not Default, None or "{{name}}'s own prompt" | focus row | none |
| `character` | a character is selected (role-play identity or selected character) | focus row | clears the selection (today's `onClearRolePlayIdentity`) |
| `style` | `style.isSet` | focus row | `style.reset()` |
| `modelTools` | the choice isn't `none` | focus row | sets `none` |
| `interactive` | Interactive response is on | focus row | turns it off |
| `compare` | Compare is on | opens the model picker (`openModelApiSelector`) | `onDisableCompareMode` |

- **Kept unchanged:** `sessionStatus`, `rolePlayCompatibility`, `json`, `budget`, `truncationRisk`, `contextMix`, `model`, `temporary`. The strip still drops `model` and `temporary`.
- **Deleted:** `knowledge`, `ragPinned`, `rolePlayContext`, `prompt`, the old `character`, `preset`, `rolePlayIdentity`, `rolePlayBehavior`, `rolePlayScene`, `rolePlayGenerationStyle`, `sessionUsage` and `messageCount`.
- **Labels and × names** (`composer.context.*`):
  - labels: "Sources", "Instructions", "Character", "Style", "Model tools", "Interactive";
  - × names: "Use the model default", "Turn model tools off", "Turn interactive response off", "Turn compare off".

- [ ] **Step 1: Write the failing tests.**
  - "opens the Style row from the Style chip, not Character & scene" (finding 7). The style chip's `onClick` calls `onFocusToolsRow("style")`, and `onOpenRolePlaySetup` isn't called.
  - "returns Style to the model default from its ×".
  - "gives content chips no ×". The `sources` and `instructions` items have no `onDismiss`.
  - "keeps the character chip's × to clear the selection only".
  - "opens the model picker from the Compare chip and turns Compare off from its ×".
  - "shows no Knowledge, Prompt, Preset or role-play layer chips".
  - ComposerToolbar: "opens Tools and focuses the row when a chip is clicked". With the panel closed, clicking the Web search chip opens `composer-options-panel` and focuses `web-search-toggle`.
- [ ] **Step 2: Run them and watch them fail.**
  - Run: `bunx vitest run src/components/Option/Playground/__tests__/usePlaygroundContextItems.rows.test.tsx src/components/Option/Playground/__tests__/usePlaygroundContextItems.role-play.test.tsx src/components/Option/Playground/__tests__/ComposerToolbar.test.tsx`
  - Expected: FAIL.
- [ ] **Step 3: Implement.** Rewrite the role-play chip tests for the folded `character` and `instructions` chips.
- [ ] **Step 4: Run the same command plus `src/components/Option/Playground/__tests__/ComposerToolbar.customize.test.tsx`.** Expected: PASS.
- [ ] **Step 5: Commit** with `feat(chat): chips open their Tools row and only option chips turn things off`.

## Part G: The web search note

### Task 20: The failure is stored with the answer

**Files:**
- Modify:
  - `hooks/chat-modes/normalChatMode.ts:647-656`: return `webSearchFailed: true` from `preparePrompt` when the search throws; the event stays.
  - `hooks/chat-modes/chatModePipeline.ts` (`:910`, `:1351-1358`, `:1450`): put `metadataExtra.webSearchFailed = true` on the answer's variant and in `saveMessageOnSuccess`.
- Test: `hooks/chat-modes/__tests__/normalChatMode.web-search-failure.test.ts`

- [ ] **Step 1: Write the failing test** "marks the answer when web search fails". Make the search throw:
  - `preparePrompt` returns `webSearchFailed: true`;
  - the pipeline's saved message has `metadataExtra.webSearchFailed === true`;
  - `WEB_SEARCH_FAILED_EVENT` still fires.
- [ ] **Step 2: Run it and watch it fail.**
  - Run: `bunx vitest run src/hooks/chat-modes/__tests__/normalChatMode.web-search-failure.test.ts`
  - Expected: FAIL.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run it plus `src/hooks/chat-modes`.** Expected: PASS.
- [ ] **Step 5: Commit** with `feat(chat): remember on the answer that web search failed`.

### Task 21: Each answer says whether it searched the web

**Files:**
- Create: `apps/packages/ui/src/components/Common/Playground/WebSearchAnswerNote.tsx`
- Modify:
  - `Message.tsx`: after the actions bar, before `message-sources` (`:3311-3431`); a new optional prop `onRetryWithWebSearch?: () => void`.
  - `CompactMessage.tsx:536-565`.
  - `PlaygroundChat.tsx:1619`: pass the retry only to the last assistant message.
  - `hooks/chat/useChatActions.ts:5678` and `hooks/handlers/messageHandlers.ts:72-290`: `regenerateLastMessage` accepts `requestOverrides?: ChatModeOverrides` and passes it to each `onSubmit`.
- Test:
  - `components/Common/Playground/__tests__/WebSearchAnswerNote.test.tsx`
  - `hooks/handlers/__tests__/regenerate-request-overrides.test.ts`

**Interfaces:**
- Produces:
  ```ts
  export const WebSearchAnswerNote: React.FC<{ sources?: Array<{ mode?: string }>; failed?: boolean;
    onShowSources?: () => void; onRetryWithWebSearch?: () => void }>
  ```
- It renders nothing unless there is a web result (`mode === "web_search"`) or `failed` is set.
- In `Message.tsx`, "Show sources" calls `setSourcesExpanded(true)` and scrolls `message-sources` into view.

**Copy:**

| Key | English |
|---|---|
| `webSearchNote.searched` | "Searched the web · {{count}} results" |
| `webSearchNote.showSources` | "Show sources" |
| `webSearchNote.failed` | "Web search failed, answered without it" |
| `webSearchNote.retry` | "Retry with search" |

- [ ] **Step 1: Write the failing tests.**
  - "says how many web results the answer used". Five `web_search` sources and two `rag` sources give "Searched the web · 5 results". "Show sources" calls `onShowSources`.
  - "says when web search failed and offers a retry". With `failed` and a retry handler, the failure text shows, and "Retry with search" calls it.
  - "offers no retry on older answers". With `failed` and no handler, there is no retry button.
  - "shows nothing for an answer without web search".
  - "passes request overrides through regenerate". `regenerateLastMessage({ requestOverrides: { webSearch: true } })` reaches `onSubmit` with `requestOverrides.webSearch === true`.
- [ ] **Step 2: Run them and watch them fail.**
  - Run: `bunx vitest run src/components/Common/Playground/__tests__/WebSearchAnswerNote.test.tsx src/hooks/handlers/__tests__/regenerate-request-overrides.test.ts`
  - Expected: FAIL.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run them plus `src/components/Common/Playground src/hooks/handlers src/components/Option/Playground/__tests__/PlaygroundChat*`.** Expected: PASS.
- [ ] **Step 5: Commit** with `feat(chat): every answer says whether it searched the web`.

## Part H: Proof and finish

### Task 22: Character & scene through the real form (finding 9)

**Files:**
- Test: `__tests__/PlaygroundForm.character-scene.integration.test.tsx`. Base it on `PlaygroundForm.role-play-starter.integration.test.tsx`'s harness, with antd's real `Modal`.

- [ ] **Step 1: Write the tests.**
  - "replaces the chat when a pick labelled Starts a new chat is applied" (9a):
    - in a saved character chat, open the Character row;
    - pick a character whose row says "Starts a new chat", then Apply;
    - `dispatchChatRouteReplacement` (or the route replacement `applyAssistantSelection` uses) is called once with the new selection.
  - "stacks Avatar settings above the sheet" (9b). After Avatar "Change", the avatar dialog's `.ant-modal-root` comes after the sheet's in `document.body`, and its `z-index` is not lower.
  - "reaches Avatar from Tools on a phone" (9c). At a 390 px viewport (`matchMedia` mocked as the mobile suites do):
    - Tools → Character row → sheet;
    - Avatar "Change" opens the avatar settings.
- [ ] **Step 2: Run them.**
  - Run: `bunx vitest run src/components/Option/Playground/__tests__/PlaygroundForm.character-scene.integration.test.tsx`
  - Expected: PASS. These pin behaviour that already exists.
  - If one fails, the behaviour is broken: debug it as a finding, fix it, and ledger the cause.
  - Before trusting a pass, make each test fail once by breaking its precondition: skip Apply, render the avatar Modal first, or hide the Character row on mobile. This proves the test can fail.
- [ ] **Step 3: Commit** with `test(chat): drive Character & scene through the real form`.

### Task 23: E2E, tutorials, the spec, and the gates

**Files:**
- Modify:
  - `apps/tldw-frontend/e2e/smoke/composer-calm.spec.ts` (`:103-116`, `:238-260`, `:362-381`)
  - `e2e/workflows/chat-cockpit.real-server.spec.ts` (`:918-933`, `:1970`, `:1977-1990`, `:3680-3695`)
  - `e2e/workflows/journeys/character-chat-phase7-readiness.spec.ts:670-671`
  - `e2e/workflows/journeys/character-chat-phase6.spec.ts`
  - `e2e/workflows/service-prompts-runtime.spec.ts:631-639`
  - `e2e/workflows/chat-tool-approval-parity.spec.ts:313`
  - `e2e/utils/page-objects/ChatPage.ts:267`
  - `e2e/utils/__tests__/chat-page-controls.test.ts`
  - `apps/extension/tests/e2e/prompt-improvement.spec.ts`
  - `src/tutorials/definitions/playground.ts:53,100`
- Modify: the spec. Mark Stage 4 shipped, and correct anything this plan changed, by pointing at its calls 1-17.

- [ ] **Step 1: Update every locator to the new names.**
  - "Context setup", "Prompts & people" and "Response & tools" become the groups "This chat" and "Next message only".
  - "Chat settings" and "Current Chat Model Settings" become "Advanced model settings".
  - "On until you turn it off." becomes "On for this chat.".
  - The compare chip keeps its "Compare · 2 models" text.
  - Kept test ids stay. Keep each spec's intent; delete no test.
- [ ] **Step 2: Run the e2e unit tests and the tutorial contracts.**
  - Run: `bunx vitest run src/tutorials` from `apps/packages/ui`, and the `e2e/utils/__tests__` suite from `apps/tldw-frontend`.
  - Expected: PASS.
- [ ] **Step 3: Run the whole-branch gates and compare each with base `87d0062b66`.**
  - The wide Vitest suite over Option/Playground, Option/Prompt, Common, models, hooks, Layouts, Sidepanel and tutorials: the failing names must equal the base list.
  - `tsc --noEmit`: no errors beyond the base's.
  - ESLint on every changed file: clean.
  - `node scripts/check-chat-notes-copy.mjs origin/dev`: exit 0.
  - `wc -l PlaygroundForm.tsx`: at most 7845.
- [ ] **Step 4: Commit** with `test(e2e): follow Stage 4's names and homes` and `docs(chat): mark Stage 4 shipped and record its calls`.
