# Chat composer Tools, Stage 4: panel rows, lifetimes, chips and the remaining moves

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Tools becomes two groups of rows, "This chat" and "Next message only". Each row shows its value and keeps it for its stated lifetime. Modes, the Generation style window, the readouts and the summary line go. Compare, Markdown formatting, the token meter and Improve move to their homes. Chips open their row. Answers say whether web search ran, and when an interactive view fell back to plain text. Stage 3's ten deferred findings are fixed first.

**Architecture:**
- **Per-chat values** (web search, model tools, instructions, style) live in a new Dexie table keyed by history id, as Compare's do.
  - One hook, mounted once in `Playground.tsx`, loads them when a chat opens and saves every change.
  - It tells a chat that was just created from the draft apart from one that was opened, using the draft system's own transition record.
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
- **The extension side panel keeps working unchanged.** These are shared: `AssistantSelect`, `CurrentChatModelSettings`, `ChatModelSelectorDropdown`, `useStoreChatModelSettings`, `CompareToggle`, `useClearChat`, `PlaygroundMessage` (`Message.tsx`), `resolveInheritedSampling`.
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
2. **Carry-over when a new chat is first saved.** The hook decides from the draft system's own record (`chatDraftTransition`, `chatDraftAddress`), not from per-site marks.
   - A saved chat with no record was **opened** when the last transition is a `"switch"` to that chat's address. Then its old values apply.
   - Otherwise it was just **created** from the draft (`"bind"`, or a save that never switched the address), and the live values are kept.
   - Branch and fork copy the source chat's record explicitly.
   - Compare uses the same rule, which fixes its own carry-over and first save (Task 7).
3. **Chat-level settings are opt-in.** /chat calls `setChatLevelKeys(CHAT_LEVEL_SETTING_KEYS)` on mount and clears it on unmount.
   - Those keys are `systemPrompt`, `systemPromptTemplateId`, `temperature`, `topP`, `topK`, `frequencyPenalty`, `presencePenalty` and `repeatPenalty`.
   - Every writer honours the flag, including the Advanced window's `updateScopedSetting` path.
   - The side panel never sets the flag, so it keeps per-model scoping.
4. **Chats saved before Stage 4 have no record.** Opening one gives:
   - web search off, model tools Off, Style at the model default;
   - its `last_used_prompt` as the instructions, or Default.

   The record is then written. All six /chat `last_used_prompt` restores are removed, so one owner applies instructions. The side panel's restore stays.
5. **Reloading an unsaved draft** restores web search and the library prompt from their existing session stores, for fresh drafts only. Model tools, Style and typed instructions reset, as typed instructions do today.
6. **Style shows a selected segment only when this chat's own values match a preset.** "Model default" never selects one. Matching uses today's rule: temperature and top-p within 0.05, and top-k exact when both are set. Where the values go depends on the chat:
   - **Plain chats:** the six settings in the store.
   - **Character chats not saved yet:** only temperature, top-p and the two penalties. The character send path refuses top-k and repeat penalty (`native-character-preflight.ts:30-66`).
   - **Saved character chats** (a tracked character chat with a server id, or `isSavedRoleplayConversation`): the chat's `chatGenerationOverride`, as the spec says. With the override off, the line reads "Character default", because those sends carry no sampling values.
7. **Sources row and its "only from sources" mode.**
   - It counts pinned results, tabs and files.
   - "Answer only from my sources" is today's answer mode `chatMode === "rag"`. No switch of that name exists, and that mode never runs a web search (`ragMode.ts`).
   - While it is on, the value line adds "· answers only from sources", Web search can't be turned on, and the Web search chip hides.
8. **Options that would block Send are disabled where they would block it, and the reason is shown.** An option that is already on can always be turned off.
   - **Saved role-play chats** refuse web search, interactive response, Compare, and pinned sources and files at Send (`usePlaygroundSubmit.ts:446-459`). The rows and the picker's Compare action say so.
   - **Character chats** refuse Model tools Auto (once tools are loaded) and Always.
   - Alt+W, `/web` and the palette are not gated. Send still refuses with its message.
9. **The token meter moves to the bottom bar**, beside the model picker, while the chat has messages. It is hidden on short viewports, like the other secondary controls. The Context window window that the meter opens gets a "Session insights" button, because the readouts were the general way in.
10. **Defaults for new chats live in Settings.**
    - Markdown formatting and Default instructions join Settings › Chat.
    - The web search defaults already live in Settings › Web search, so More tools loses its duplicates. Its "Open web search settings" link stays.
    - The footer link opens Settings › Chat.
11. **Compare.** "Compare with another model…" sits in the model picker's footer. Clicking it turns Compare on and announces it, as Modes did.
    - While Compare is on, today's `CompareToggle` shows beside the picker. On phones it collapses to a count pill.
    - It opens its Add models popover when started from the picker.
12. **Advanced model settings.** `CurrentChatModelSettings` gets an optional `title` prop. /chat passes "Advanced model settings"; the side panel is unchanged.
13. **Answer notes.**
    - Answers say "Searched the web · N results", "Searched the web · no results" (a search that ran and returned nothing, stored locally) or "Web search failed, answered without it".
    - An interactive response request that came back as plain text says so.
    - The flags live in the message's local `metadataExtra`; server-synced copies don't carry them, as the spec says.
    - The notes are opt-in on the shared message component, so the side panel is unchanged.
    - Stage 1's failure toast stays, without its advice to regenerate, which can't work while web search is on.
14. **"Retry with search" can't be a regenerate.** Every /chat regenerate refuses while web search is on (`useChatActions.ts:3747-3753`, `:4283`). So Retry asks the same question again as a new message with web search on. **The user chose this (option A) on 2026-12-12.**
    - Because web search now stays on per chat, Regenerate says why it is unavailable while web search is on, instead of failing after the click.
15. **Tool choice labels.** None → "Off" and Required → "Always", changed on the existing keys so the cockpit and the panel say the same.
16. **One PR for Stage 4**, per the spec's "one PR per stage".
    - The ten follow-ups land first.
    - The move tasks add new homes. Task 18 then removes the old panel in one step, so the toolbar tests are rewritten once.
17. **Sources, Character & scene and Compare keep their current storage.** The spec's "Changes from today" lists only web search, model tools and the panel's open state.
18. **"Default instructions" gets an editor in Settings › Chat.** The spec says the default prompt is "edited under Defaults for new chats", but nothing edits `systemPromptForNonRagOption` today.
19. **The bottom bar must fit a 390 px phone.** These keep the composer's size tokens and get guard cases:
    - Improve, as an icon in the Send group;
    - the meter;
    - the Compare control.

## Review Focus

1. **A new chat's values survive its first save,** however it is saved: local, server-created, character, saved by chat-helper, or Compare. A chat opened from a fresh draft never takes the draft's values.
   - Task 7: "carries a new chat's values into its first save", "…when it is saved without an address change", "opens a legacy chat from a fresh draft without adopting the draft's values" and "keeps compare models when a new chat is first saved".
2. **Opening a chat saved before this stage, or forking one.** It shows its own values, never the previous chat's, and the source chat's record is left alone.
   - Task 7: "opens a chat saved before this change with its last used prompt and default values" and "copies the source chat's values to a fork without changing the source".
3. **Switching model inside a chat, or saving from Advanced.** Style and Instructions follow the chat, and the side panel keeps per-model scoping.
   - Task 5: "keeps temperature and instructions across a model switch once chat-level keys are set", "applies an Advanced save of temperature to this chat" and "keeps per-model scoping when chat-level keys aren't set".
4. **Character and role-play chats.** Nothing offered there may fail at Send.
   - Task 10: "drops top-k and repeat penalty in a character chat" and "writes the chat's generation override in a saved character chat".
   - Task 12: "ignores the formatting guide when deciding what a character chat can't send".
   - Task 16: "offers only Off in a character chat".
   - Task 17: "won't turn Web search on in a saved role-play chat, but turns it off".
5. **The Style line equals what is sent,** including saved per-model values, a saved 0, and "Character default".
   - Task 9: "keeps a saved 0 instead of skipping it" and "reads Model default with the values actually sent".
   - Task 10: "reads Character default when the override is off".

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
- Modify: `apps/packages/ui/src/store/model.tsx`:
  - `getEffectiveSettingsState` `:231-245`;
  - `applyActiveSettingsUpdate` `:247-295`;
  - `updateScopedSetting`;
  - the state and actions, and `reset`.
- Modify: `components/Option/Playground/Playground.tsx`:
  - set the flag on mount and clear it on unmount;
  - the cockpit's "override" marking at `:3503-3516` treats a chat-level value as this chat's.
- Test: `apps/packages/ui/src/store/__tests__/model.chat-level.test.ts`, plus the cockpit test that covers `:3503-3516`.

**Interfaces:**
- Produces:
  ```ts
  export const CHAT_LEVEL_SETTING_KEYS = ["systemPrompt", "systemPromptTemplateId", "temperature", "topP",
    "topK", "frequencyPenalty", "presencePenalty", "repeatPenalty"] as const
  chatLevelKeys: readonly string[]            // state, default []
  setChatLevelKeys: (keys: readonly string[]) => void
  ```
- **One private helper routes every write.** The paths are `updateSettings`, `updateSetting`, `setSystemPrompt` and `updateScopedSetting(scope, key, value)`. A key in `chatLevelKeys` goes to `globalSettings` and is removed from every scope's settings.
- The effective value of a chat-level key comes from `globalSettings` only.
- `reset()` keeps `chatLevelKeys`.

- [ ] **Step 1: Write the failing tests.**
  - "keeps temperature and instructions across a model switch once chat-level keys are set":
    - set the flag;
    - scope `"openai:a"`, then `updateSettings({ temperature: 0.2, systemPrompt: "x" })`;
    - scope `"openai:b"`;
    - the state has 0.2 and "x".
  - "applies an Advanced save of temperature to this chat". With the flag set, `updateScopedSetting("openai:a", "temperature", 0.4)` with scope a active gives effective temperature 0.4, and still 0.4 under scope b.
  - "keeps per-model scoping for other settings". `numCtx` set under scope a is undefined under scope b.
  - "keeps per-model scoping when chat-level keys aren't set". `temperature` set under scope a is undefined under scope b.
  - "lets the chat-level value win over an older scoped one". Scoped 0.9 is set before the flag; then the flag and `updateSettings({ temperature: 0.3 })` give 0.3.
  - Cockpit: "marks a chat-level value as this chat's, not the default".
- [ ] **Step 2: Run them and watch them fail.**
  - Run: `bunx vitest run src/store/__tests__/model.chat-level.test.ts`, plus the cockpit test file.
  - Expected: the flag-dependent cases FAIL.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run them, plus the store's, the Advanced window's and the side panel's tests.**
  - Run: `bunx vitest run src/store/__tests__ src/components/Common/Settings src/components/Sidepanel/Chat`
  - Expected: PASS.
- [ ] **Step 5: Commit** with `feat(chat): instructions and style are chat-level settings in /chat`.

### Task 6: A table for each chat's tool state

**Files:**
- Modify:
  - `apps/packages/ui/src/db/dexie/types.ts`
  - `db/dexie/schema.ts`: the table declaration, plus `this.version(21)` after version 20
  - `db/dexie/chat.ts`: `removeChatHistory` `:400`, `deleteChatHistory` `:450-470`, `deleteAllChatHistory` `:470-477`
  - `db/dexie/server-chat-mirror.ts`: `removeServerChatMirror` `:113-140`
  - `db/dexie/helpers.ts`: next to `getCompareState` and `saveCompareState` at `:237-247`
  - `libs/export-import.ts`: wherever `compareStates` appears (`:52`, `:273`, `:420`)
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
  export const copyChatToolState: (fromHistoryId: string, toHistoryId: string) => Promise<void>
  ```
- The schema change is `this.version(21).stores({ chatToolStates: 'history_id' })`. It is additive only, with no upgrade function. If dev reaches version 21 first, bump it at rebase.
- Every chat deletion deletes the row inside its existing transaction.
- Export and import carry the table as they carry `compareStates`.

- [ ] **Step 1: Write the failing tests.**
  - "saves and reads a chat's tool state by history id".
  - "deletes a chat's tool state with the chat". After `deleteChatHistory("h1")`, `getChatToolState("h1")` is `undefined`. Repeat for `deleteAllChatHistory` and `removeServerChatMirror`.
  - "copies a chat's tool state to another chat".
  - "exports and imports chat tool states".
- [ ] **Step 2: Run them and watch them fail.**
  - Run: `bunx vitest run src/db/dexie/__tests__/chat-tool-state.test.ts`
  - Expected: FAIL.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run them, plus the Dexie and export/import tests.**
  - Run: `bunx vitest run src/db/dexie/__tests__ src/libs`
  - Expected: PASS.
- [ ] **Step 5: Commit** with `feat(chat): store each chat's tool state locally`.

### Task 7: One owner for each chat's values

**Files:**
- Create: `apps/packages/ui/src/utils/chat-tool-state.ts`, `apps/packages/ui/src/hooks/chat/useChatToolState.ts`
- Modify:
  - `components/Option/Playground/Playground.tsx`: mount the hook once, beside Task 5's flag. It is not mounted in `useMessageOption`, which has 21 callers.
  - `hooks/chat/useCompareMode.ts`: load effect `:101-147`, save effect `:149-192`.
  - `hooks/chat/useChatActions.ts:5502` (branch) and `hooks/handlers/messageHandlers.ts:957-961` (fork): call `copyChatToolState(source, child)` before `setHistoryId(child)`, and drop the fork's prompt writes.
  - `hooks/chat/useClearChat.ts:140-143`: the New chat defaults.
  - Remove the /chat `last_used_prompt` restores:
    - `hooks/useLoadLocalConversation.ts:160-161`
    - `hooks/usePlaygroundSessionPersistence.tsx:770-777` and `:884-895`
    - `components/Option/Playground/Playground.tsx:1915-1929`
    - `hooks/useOmniSearchDeps.tsx:505-515`
  - `hooks/usePlaygroundSessionPersistence.tsx:668`: restore `webSearch` from the session store only when the restored chat is a fresh draft.
  - `components/Option/Playground/Playground.tsx:3328-3331`: the cockpit's "On until you turn it off." becomes "On for this chat.", on the same key.
- Test:
  - `hooks/chat/__tests__/useChatToolState.test.tsx` (fake-indexeddb)
  - `hooks/chat/__tests__/useCompareMode.hydration.test.tsx`
  - `hooks/chat/__tests__/useClearChat.new-chat-defaults.test.tsx`
  - `hooks/handlers/__tests__/fork-tool-state.test.ts`

**Interfaces:**
- Consumes: Task 5's flag and Task 6's helpers.
- Produces:
  ```ts
  // utils/chat-tool-state.ts
  export type ChatToolValues = Omit<ChatToolStateRecord, "history_id" | "updatedAt">
  export function captureChatToolValues(): ChatToolValues    // reads useStoreMessageOption + useStoreChatModelSettings
  export function applyChatToolValues(values: ChatToolValues): void   // selected prompt first, then systemPrompt, as PlaygroundInstructions.tsx:145-165 does
  export function legacyChatToolValues(lastUsedPrompt?: { prompt_id?: string; prompt_content?: string } | null,
    libraryContent?: string | null): ChatToolValues
  export function newChatArrival(state: Pick<State, "chatDraftTransition" | "chatDraftAddress" | "serverChatId">,
    historyId: string): "opened" | "created"
  // hooks/chat/useChatToolState.ts
  export function useChatToolState(): void      // reads historyId from useStoreMessageOption
  ```
- **`newChatArrival`** returns `"opened"` when `chatDraftTransition.kind === "switch"` and `chatDraftAddress` names this chat: `kind "local"` with `id === historyId`, or `kind "native"` with `id === serverChatId`. Every other case returns `"created"`, which covers `"bind"` and a save that never switched the address.
- **Rules for `useChatToolState`:**
  - **Unsaved chats.** `null` and `"temp"` are never loaded or saved.
  - **When the id changes to a saved one,** read the record, then:
    - if it exists, apply it;
    - if it doesn't and the arrival is `"created"`, save the live values and apply nothing (carry-over);
    - if it doesn't and the arrival is `"opened"`, apply `legacyChatToolValues(<that chat's chatHistories.last_used_prompt>)` and save it. If the prompt has an id, use the library prompt's content when `prompt_content` is empty.
  - **Saving.** A `subscribe` on both stores saves on every change to a tracked field, with no debounce. It saves only when the store's current `historyId` equals the id whose record has finished loading, so writes made while a chat loads never land in it.
- **`useCompareMode`'s load effect.** When there is no row and the arrival is `"created"`, it keeps the state and saves once. Today it resets the state, or skips the first save.
- **New chat (`useClearChat`),** only while /chat's flag is set (`chatLevelKeys.length > 0`), so the side panel's New chat is unchanged:
  - `setWebSearch(Boolean(defaultInternetSearchOn))`
  - `setToolChoice("none")`
  - `setSelectedSystemPrompt(null)`

- [ ] **Step 1: Write the failing tests.**
  - **Hook:**
    - "restores a chat's web search, model tools, instructions and style when it opens".
    - "keeps each chat's values apart when switching chats". Chat A has web search on and B has it off; switch A → B → A.
    - "carries a new chat's values into its first save":
      - web search on, Always, typed "Be brief", temperature 0.2;
      - then `setChatDraftAddress(local "h9", { kind: "bind", sourceAddress: <fresh> })` and `setHistoryId("h9")`;
      - the record and the stores keep the values.
    - "carries a new chat's values when it is saved without an address change". The address stays fresh, then `setHistoryId("h9")`. This is the chat-helper and persona path.
    - "opens a chat saved before this change with its last used prompt and default values". On a `"switch"` to local `h5` with `last_used_prompt: { prompt_content: "Old" }`, web search is false, `toolChoice` is `"none"`, style is `{}` and `systemPrompt` is "Old".
    - "opens a legacy chat from a fresh draft without adopting the draft's values". The draft has web search on and typed "Leak". On a `"switch"` to `h5`, which has no `last_used_prompt`, web search is false and `systemPrompt` is "".
    - "opens a server chat without adopting the draft's values". A `"switch"` to native `c1` with mirror `h6` behaves the same.
    - "never stores a temporary chat's values".
  - **Fork:** "copies the source chat's values to a fork without changing the source". After a local fork of `h1` into `h2`, `h2`'s record equals `h1`'s, and `h1`'s is unchanged.
  - **Compare:** "keeps compare models when a new chat is first saved". With Compare on and two models, a `"bind"` to `h9` keeps both models in the store and in `getCompareState("h9")`.
  - **New chat:**
    - "starts a new chat with web search from the Settings default". With the default false and web search on, New chat turns it off.
    - "starts a new chat with model tools off and default instructions".
    - "leaves the side panel's New chat as it was". Without the flag, `toolChoice` and the selected prompt are unchanged.
- [ ] **Step 2: Run them and watch them fail.**
  - Run: `bunx vitest run src/hooks/chat/__tests__/useChatToolState.test.tsx src/hooks/chat/__tests__/useCompareMode.hydration.test.tsx src/hooks/chat/__tests__/useClearChat.new-chat-defaults.test.tsx src/hooks/handlers/__tests__/fork-tool-state.test.ts`
  - Expected: FAIL.
- [ ] **Step 3: Implement the module, the hook, the Compare change, branch and fork, New chat, and the removals.**
- [ ] **Step 4: Run them, plus every suite that loads chats.**
  - Run: `bunx vitest run src/hooks src/components/Option/Playground/__tests__/Playground.conversation-reset.integration.test.tsx src/components/Common/ChatSidebar`
  - Expected: the new tests PASS.
  - Rewrite each existing test that asserted a removed `last_used_prompt` restore so it asserts the same prompt through the hook.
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
- Modify: `apps/packages/ui/src/models/chat-sampling-defaults.ts`. Extend `resolveInheritedSampling` (`:39-57`) rather than adding a parallel function.
- Modify: `models/index.ts:219-225`: use the shared per-model lookup.
- Create: `apps/packages/ui/src/components/Option/Playground/style-presets.ts`
- Test: `models/__tests__/resolve-sent-sampling.test.ts`, `components/Option/Playground/__tests__/style-presets.test.ts`

**Interfaces:**
- Produces:
  ```ts
  // models/chat-sampling-defaults.ts
  export function resolveInheritedSampling(savedDefaults: <today's type>,
    layers?: { chat?: ChatStyleValues; perModel?: ChatStyleValues | null }): <today's return type>
  export async function getSavedModelSettings(modelId: string): Promise<ChatStyleValues | null>
  // style-presets.ts
  export const STYLE_PRESET_KEYS = ["creative", "balanced", "precise"] as const
  export type StylePresetKey = (typeof STYLE_PRESET_KEYS)[number]
  export function chatStyleIsSet(chat: ChatStyleValues): boolean
  export function matchStylePreset(chat: ChatStyleValues): StylePresetKey | null
  export function styleValueLine(chat: ChatStyleValues, sent: { temperature: number; topP: number }, t: TFunction): string
  ```
- With `layers`, each value resolves with `??` in this order: chat, then per-model, then device defaults, then `CHAT_REQUEST_SAMPLING_FALLBACKS` (temperature 0.7, top-p 1). Without `layers` it behaves as today, so the side panel is unchanged.
- `getSavedModelSettings` is today's lookup from `models/index.ts:220-224`: the provider-qualified id, then the bare id.
- `matchStylePreset` compares only this chat's own values, using `getPresetByKey` (`ParameterPresets.tsx:129-130`). `PRESETS` itself isn't exported.

| Key | English |
|---|---|
| `composer.tools.styleValues` | "Temperature {{temperature}} · top-p {{topP}}" |
| `composer.tools.styleModelDefault` | "Model default · temperature {{temperature}} · top-p {{topP}}" |
| `composer.tools.styleCustom` | "Custom: temperature {{temperature}} · top-p {{topP}}" |
| `composer.tools.styleCharacterDefault` | "Character default" |

- [ ] **Step 1: Write the failing tests.**
  - "uses this chat's value before saved model settings, device defaults and built-in defaults". Chat 0.2, per-model 0.5 and device 0.9 give 0.2. Chat `{}` gives 0.5.
  - "keeps a saved 0 instead of skipping it". Per-model temperature 0 gives 0.
  - "falls back to temperature 0.7 and top-p 1".
  - "resolves as before without layers". Today's case for the side panel gives the same result.
  - "matches Balanced from this chat's values". `{ temperature: 0.7, topP: 0.9, topK: 40 }` gives `"balanced"`.
  - "matches Balanced without top-k". `{ temperature: 0.7, topP: 0.9 }` gives `"balanced"`. This is the character chat case.
  - "matches no preset for the model default". `{}` gives `null`.
  - "reads Model default with the values actually sent". Chat `{}` with sent `{ temperature: 0.5, topP: 0.8 }` gives "Model default · temperature 0.5 · top-p 0.8".
  - "reads Custom for values that match no preset". Chat `{ temperature: 0.4 }` with sent `{ temperature: 0.4, topP: 1 }` gives "Custom: temperature 0.4 · top-p 1".
- [ ] **Step 2: Run them and watch them fail.**
  - Run: `bunx vitest run src/models/__tests__/resolve-sent-sampling.test.ts src/components/Option/Playground/__tests__/style-presets.test.ts`
  - Expected: FAIL.
- [ ] **Step 3: Implement.** Then switch `models/index.ts` to `getSavedModelSettings`.
- [ ] **Step 4: Run them, plus the model request and side panel sampling tests.**
  - Run: `bunx vitest run src/models src/components/Option/Playground/__tests__/style-presets.test.ts src/components/Sidepanel/Chat`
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
- Consumes:
  - Task 9's functions;
  - `useChatSettingsRecord` (`hooks/chat/useChatSettingsRecord.ts`);
  - `getPresetByKey`;
  - `isSavedRoleplayConversation` (`hooks/chat/roleplay-resume-source.ts:5-19`).
- Produces:
  ```ts
  export type ChatStyleTarget = "store" | "characterStore" | "override"
  export type ChatStyle = {
    preset: StylePresetKey | null; isSet: boolean; valueLine: string; ready: boolean
    choose: (key: StylePresetKey) => void; reset: () => void
  }
  export function chatStyleTarget(input: { trackedCharacter: boolean; serverChatId: string | null;
    savedRoleplay: boolean }): ChatStyleTarget
  export function useChatStyle(input: { modelId: string | null; historyId: string | null; serverChatId: string | null;
    trackedCharacter: boolean; savedRoleplay: boolean }): ChatStyle
  export const ToolsStyleRow: React.FC<{ style: ChatStyle }>
  ```
- **`chatStyleTarget`:**
  - `savedRoleplay`, or `trackedCharacter` with a `serverChatId`, gives `"override"`;
  - otherwise `trackedCharacter` gives `"characterStore"`;
  - otherwise `"store"`.
- PlaygroundForm passes `trackedCharacter = effectiveAssistantState?.mode === "tracked_character"` and `savedRoleplay = isSavedRoleplayConversation(historySelection)`.
- **`"store"`:**
  - `choose` writes the preset's six settings through `updateSettings`;
  - `reset` sets the six to `undefined`.
- **`"characterStore"`:** the same, but only `temperature`, `topP`, `frequencyPenalty` and `presencePenalty`. The character send path refuses `topK` and `repeatPenalty`.
- **`"override"`:**
  - `choose` writes `chatGenerationOverride: { ...current, enabled: true, temperature, top_p, repetition_penalty }` through the record's `updateSettings`;
  - `reset` writes `enabled: false`;
  - the value line reads the override while it is enabled, and "Character default" when it is off;
  - `ready` follows the record's `isReady`.
- **The row:**
  - three buttons with `aria-pressed`, in a `role="group"` named "Style";
  - none is pressed when `preset` is null;
  - the buttons are disabled while `ready` is false;
  - the row's name is "Style", and its value is `valueLine`.

- [ ] **Step 1: Write the failing tests.**
  - "presses no preset and reads Model default in a new chat".
  - "presses Balanced and sets its values when it is picked". The store has temperature 0.7, topP 0.9 and topK 40, and Balanced has `aria-pressed="true"`.
  - "drops top-k and repeat penalty in a character chat". With `"characterStore"`, Creative leaves `topK` and `repeatPenalty` undefined and sets temperature 1.2.
  - "writes the chat's generation override in a saved character chat":
    - choosing Precise calls the record's `updateSettings` with `chatGenerationOverride` containing `{ enabled: true, temperature: 0.2, top_p: 0.8, repetition_penalty: 1 }`;
    - the store's temperature stays undefined.
  - "reads Character default when the override is off".
  - "disables the presets until the chat's settings load".
  - "returns to the model default". After `choose("creative")` then `reset()`, `isSet` is false and the six keys are undefined.
- [ ] **Step 2: Run them and watch them fail.**
  - Run: `bunx vitest run src/hooks/playground/__tests__/useChatStyle.test.tsx src/components/Option/Playground/__tests__/ToolsStyleRow.test.tsx`
  - Expected: FAIL.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run the same command.** Expected: PASS.
- [ ] **Step 5: Commit** with `feat(chat): an inline Style row that shows what is sent`.

## Part D: New homes

These tasks add each feature's new home and its tests. Task 18 removes the old panel in one step, along with the old controls and their test cases. CC-08's "one home" cases are written there, so the toolbar tests are rewritten once.

### Task 11: Compare starts from the model picker

**Files:**
- Modify:
  - `ChatModelSelectorDropdown.tsx`: footer `:301-316` and a new optional prop.
  - `CompareToggle.tsx`: optional `autoOpenAddModels` and `compact` props.
  - `PlaygroundForm.tsx`: pass the footer action; render `CompareToggle` beside the picker while Compare is on; announce through the existing `onModeAnnouncement` path (`:5531`).
- New key: `compare.withAnotherModel`: "Compare with another model…".
- Test:
  - `__tests__/ChatModelSelectorDropdown.compare.test.tsx`
  - `__tests__/CompareToggle.compact.test.tsx`
  - `__tests__/composer-toolbar-size-tokens.guard.test.tsx`

**Interfaces:**
- Produces:
  - `footerAction?: { label: string; onClick: () => void; disabled?: boolean; reason?: string }` on `ChatModelSelectorDropdown`. It renders above "Help me choose a model" and closes the menu when clicked.
  - `autoOpenAddModels?: boolean` on `CompareToggle`. The Add models popover starts open.
  - `compact?: boolean` on `CompareToggle`. It shows only a "{{count}} models" pill that opens the same popover, sized with the composer's text-control token.
- PlaygroundForm passes `footerAction` only while `compareFeatureEnabled`:
  - its click calls `toggleCompareMode()` when Compare is off, marks the toggle to auto-open, and announces "Compare on";
  - it is disabled with the saved role-play reason (call 8).
- `CompareToggle` renders beside the picker only while Compare is on, with `compact` on mobile.
- Alt+Shift+C and the empty-state starter are unchanged.

- [ ] **Step 1: Write the failing tests.**
  - "offers Compare with another model at the foot of the picker". With `footerAction`, the open menu shows "Compare with another model…", and clicking it calls `onClick` once and closes the menu.
  - "adds no footer action without the prop".
  - "disables Compare with another model with its reason".
  - "shows a compact Compare pill that opens Add models". With `compact`, there is one button "2 models", and clicking it opens "Add models".
  - Size guard: "sizes the compact Compare pill with the text-control token".
- [ ] **Step 2: Run them and watch them fail.**
  - Run: `bunx vitest run src/components/Option/Playground/__tests__/ChatModelSelectorDropdown.compare.test.tsx src/components/Option/Playground/__tests__/CompareToggle.compact.test.tsx src/components/Option/Playground/__tests__/composer-toolbar-size-tokens.guard.test.tsx`
  - Expected: FAIL.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run the picker's, Compare's and research workspace's tests.**
  - Run: `bunx vitest run src/components/Option/Playground/__tests__/ChatModelSelectorDropdown src/components/Option/Playground/__tests__/CompareToggle src/components/Option/ResearchWorkspace src/hooks/chat/__tests__/useCompareMode`
  - Expected: PASS.
- [ ] **Step 5: Commit** with `feat(chat): start Compare from the model picker`.

### Task 12: Defaults for new chats live in Settings

**Files:**
- Modify:
  - `components/Option/Settings/ChatSettings.tsx`: two rows in "Chat behavior", plus their `data/settings-index.ts` entries.
  - `PlaygroundToolsPopover.tsx:164-208`: delete "Simple search mode" and "Default on for new chats"; keep "Open web search settings".
  - Create `hooks/chat/native-unsupported-context.ts` and use it at all four sites that compute `unsupportedContext` today: `PlaygroundForm.tsx:2030-2051` and `:4356`, and `hooks/chat/useChatActions.ts:4283` and `:4426`. It leaves the formatting guide out.
  - `InstructionsSheet.tsx:313`:
    - the line reads "Also sent: Markdown formatting guide · change in Settings";
    - "change in Settings" links to `/settings/chat`;
    - the line is hidden in tracked character chats, where the guide isn't sent.
- Test:
  - `components/Option/Settings/__tests__/ChatSettings.chat-defaults.test.tsx`
  - `hooks/chat/__tests__/native-unsupported-context.test.ts`
  - `__tests__/InstructionsSheet.test.tsx`
  - `__tests__/PlaygroundToolsPopover.web-search-defaults.test.tsx`

**Interfaces:**
- Produces:
  ```ts
  export function nativeUnsupportedContext(input: { webSearch: boolean; selectedSystemPrompt: string | null;
    plainSavedQuestion: boolean; uploadedFiles: number; actorEnabled: boolean; steering: boolean; replyActive: boolean;
    researchContext: unknown; dynamicUIRequest: unknown; historyOverride: boolean; overlayAssistant: boolean }): boolean
  ```
  The input names follow the four sites' existing expressions without the appendix term. Where one site uses a term the others don't, it becomes an optional field.

**Copy** (`settings` namespace in both catalogs):

| Key | English |
|---|---|
| `formatAnswersMarkdown` | "Ask models to format answers in Markdown" |
| `formatAnswersMarkdownHelp` | "Adds a short formatting guide to what each chat sends. Not sent in character chats." |
| `defaultInstructions` | "Default instructions" |
| `defaultInstructionsHelp` | "Sent in new chats until you give a chat its own instructions." |

- The Markdown row uses `useStorage(PLAYGROUND_APPEND_FORMATTING_GUIDE_PROMPT_STORAGE_KEY, false)`, the same key, so existing choices carry over.
- The Default instructions field is a textarea. It reads `systemPromptForNonRagOption()` and saves with `setSystemPromptForNonRagOption` (`services/tldw-server.ts:621-629`) on blur.

- [ ] **Step 1: Write the failing tests.**
  - "keeps the Markdown formatting choice on the same key". With storage `playgroundAppendFormattingGuidePrompt: true` the switch is on, and toggling it writes `false`.
  - "edits the default instructions new chats start from". The field shows the stored default. Typing "Be concise" and blurring calls `setSystemPromptForNonRagOption("Be concise")`.
  - "ignores the formatting guide when deciding what a character chat can't send". With every other input clear, `nativeUnsupportedContext` returns false. With `webSearch: true` it returns true.
  - InstructionsSheet: "points the formatting guide line at Settings". The "change in Settings" link has `href` `/settings/chat`.
  - InstructionsSheet: "hides the formatting guide line in a character chat".
  - "keeps only the web search settings link in More tools". There is no "Simple search mode" and no "Default on for new chats", and "Open web search settings" is present.
- [ ] **Step 2: Run them and watch them fail.**
  - Run: `bunx vitest run src/components/Option/Settings/__tests__/ChatSettings.chat-defaults.test.tsx src/hooks/chat/__tests__/native-unsupported-context.test.ts src/components/Option/Playground/__tests__/InstructionsSheet.test.tsx src/components/Option/Playground/__tests__/PlaygroundToolsPopover.web-search-defaults.test.tsx`
  - Expected: FAIL.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run them, plus the send path and the popover suites.**
  - Run: `bunx vitest run src/components/Option/Settings src/components/Option/Playground/__tests__/PlaygroundToolsPopover* src/hooks/chat`
  - Expected: PASS, apart from known failures.
- [ ] **Step 5: Commit** with `feat(chat): new-chat defaults live in Settings, and Markdown formatting never blocks a character chat`.

### Task 13: The token meter sits in the bottom bar

**Files:**
- Modify:
  - `TokenProgressBar.tsx`: optional `costLine?: string | null`, shown as the tooltip's last line; the trigger takes the composer's text-control size token.
  - `CostEstimation.tsx`: extract `useSessionCost(modelId, provider, messages): string | null` from `SessionCostEstimation` `:213-289`.
  - `ComposerToolbar.tsx`: a `tokenMeter` slot beside the model picker, marked `shortHidden`.
  - `PlaygroundForm.tsx:3402-3412`: pass `costLine` in pro mode only.
  - `PlaygroundContextWindowModal.tsx`: a "Session insights" button that calls the existing `openSessionInsightsModal` (`PlaygroundForm.tsx:2929`).
- Test:
  - `__tests__/TokenProgressBar.test.tsx`
  - `__tests__/ComposerToolbar.test.tsx`
  - `__tests__/PlaygroundContextWindowModal.insights.test.tsx`
  - `__tests__/composer-toolbar-size-tokens.guard.test.tsx`

- [ ] **Step 1: Write the failing tests.**
  - "adds the cost to the token meter's tooltip when given". Hovering shows "Cost: $0.01" when `costLine` is "Cost: $0.01", and no cost line without it.
  - "shows the token meter beside the model picker". `tokenMeter` renders in the bottom bar, outside `composer-options-panel`.
  - "hides the token meter on short viewports".
  - "opens Session insights from the context window".
  - Size guard: "sizes the token meter with the text-control token".
- [ ] **Step 2: Run them and watch them fail.**
  - Run: `bunx vitest run src/components/Option/Playground/__tests__/TokenProgressBar.test.tsx src/components/Option/Playground/__tests__/ComposerToolbar.test.tsx src/components/Option/Playground/__tests__/PlaygroundContextWindowModal.insights.test.tsx src/components/Option/Playground/__tests__/composer-toolbar-size-tokens.guard.test.tsx`
  - Expected: FAIL.
- [ ] **Step 3: Implement.** The meter stays in the panel's readouts too until Task 18 removes them.
- [ ] **Step 4: Run the same command.** Expected: PASS.
- [ ] **Step 5: Commit** with `feat(chat): the token meter sits beside the model picker and carries the session cost`.

### Task 14: Improve sits beside Send when the draft has text

**Files:**
- Modify:
  - `ComposerToolbar.tsx`: an `improveAction` slot in the Send group, just before `composer-inline-send-control` `:962`.
  - `PlaygroundForm.tsx:5985-6011`: build a second, compact `PromptAssistComposerAction` (icon only, the composer's icon-button size token) for that slot. It stays mounted and is hidden (`hidden`) while `form.values.message.trim()` is empty, so its recipe Undo survives (`PromptAssistComposerAction.tsx:263`, `:394-405`).
- Test:
  - `__tests__/ComposerToolbar.test.tsx`
  - `components/Chat/composer/__tests__/PromptAssistComposerAction.shell-wiring.test.ts:152`
  - `__tests__/composer-toolbar-size-tokens.guard.test.tsx`

- [ ] **Step 1: Write the failing tests.**
  - "shows Improve just before Send". `improveAction` renders as the previous sibling of `composer-inline-send-control`.
  - The shell-wiring guard, rewritten: "keeps Improve mounted beside Send and hides it while the draft is empty".
  - Size guard: "sizes Improve beside Send with the icon-button token".
- [ ] **Step 2: Run them and watch them fail.**
  - Run: `bunx vitest run src/components/Option/Playground/__tests__/ComposerToolbar.test.tsx src/components/Chat/composer/__tests__/PromptAssistComposerAction.shell-wiring.test.ts src/components/Option/Playground/__tests__/composer-toolbar-size-tokens.guard.test.tsx`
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
- Test: `components/Common/Settings/__tests__/CurrentChatModelSettings.title.test.tsx`, plus the nextgen brief test.

**Copy:**

| Key | English |
|---|---|
| `composer.tools.advancedSettings` | "Advanced model settings" |
| `scopeHelp` | "Temperature, top-p, top-k and penalties are saved with this chat; Style in Tools sets them too. Other Model and Advanced parameters are defaults for the selected model. Save applies staged defaults and scene edits to future turns. API/model choices apply immediately; conversation controls save separately to this chat." |

- [ ] **Step 1: Write the failing tests.**
  - "uses the given title". With `title="Advanced model settings"` the dialog is named that. Without it, it is named "Current Chat Model Settings".
  - "opens the model picker from Change model".
- [ ] **Step 2: Run them and watch them fail.**
  - Run: `bunx vitest run src/components/Common/Settings/__tests__/CurrentChatModelSettings.title.test.tsx`, plus the nextgen brief test file.
  - Expected: FAIL.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run them, plus the settings and side panel suites.**
  - Run: `bunx vitest run src/components/Common/Settings src/components/Sidepanel`
  - Expected: PASS.
- [ ] **Step 5: Commit** with `feat(chat): one name for the advanced model settings window`.

## Part E: Rows and the panel

### Task 16: The Model tools row

**Files:**
- Create: `apps/packages/ui/src/components/Option/Playground/ToolsModelToolsRow.tsx`
- Modify:
  - `hooks/playground/useMcpToolsControl.ts` (labels `:113-182`);
  - both catalogs: `composer.toolChoiceNone` "Off", `composer.toolChoiceRequired` "Always";
  - `PlaygroundForm.tsx:4881-4889`: the MCP tools resource is visible and engaged when `mcpSettingsOpen || mcpPopoverOpen || toolChoice !== "none"`, using the existing `mcpPopoverOpen` (`useMcpToolsControl.ts:31`).
- Test: `__tests__/ToolsModelToolsRow.test.tsx`, `__tests__/PlaygroundForm.signals.guard.test.ts`

**Interfaces:**
- Produces:
  ```ts
  export const ToolsModelToolsRow: React.FC<{
    choice: ToolChoice; onChoiceChange: (c: ToolChoice) => void
    toolCount: number; loading: boolean; checked: boolean; unavailableReason: string | null
    characterChat: boolean; open: boolean; onOpenChange: (open: boolean) => void; onConfigure: () => void }>
  ```
  `open` and `onOpenChange` are `mcpPopoverOpen` and `setMcpPopoverOpen`.
- **Trigger:** `data-testid="mcp-tools-toggle"`, showing the choice's label.
  - It is disabled only when `unavailableReason` is set: there is no MCP, or it is unhealthy, as `PlaygroundMcpControl.tsx:68` decides today.
  - "No MCP tools available" before the first check is not a reason to disable it.
- **Menu:** Off, Auto and Always, which send `none`, `auto` and `required`, then "Configure tools".
  - Auto and Always are disabled while loading or with 0 tools.
  - In a character chat (`trackedCharacter`), both are disabled, with the reason "Character chats can't use model tools". Off always works.
- **Value line:**
  - "{{count}} MCP tools available" (`composer.tools.modelToolsCount`) once checked;
  - "Open the menu to check for MCP tools" (`composer.tools.modelToolsUnchecked`) before;
  - or the reason.
- **Row name:** "Model tools" (`composer.tools.modelTools`).

- [ ] **Step 1: Write the failing tests.**
  - "names the choices Off, Auto and Always and sends none, auto and required". Clicking Always calls `onChoiceChange("required")`.
  - "asks to open when clicked, before any check". With `checked: false` and count 0, the trigger is enabled and `onOpenChange(true)` is called.
  - "shows how many MCP tools are available". `checked` with count 12 gives "12 MCP tools available".
  - "says why model tools are unavailable". With reason "MCP tools are offline", the value is that and the trigger is disabled.
  - "offers only Off in a character chat".
  - Guard: "loads MCP tools while the menu is open or a choice other than Off is saved". PlaygroundForm's MCP visibility reads `mcpPopoverOpen` and `toolChoice`.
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
  export type RowState = { value: string; canTurnOn: boolean; reason: string | null }
  export function sourcesValueLine(i: { pinned: number; tabs: number; files: number; sourcesOnly: boolean;
    savedRoleplay: boolean }, t: TFunction): { value: string; reason: string | null }
  export function webSearchRowState(i: { on: boolean; sourcesOnly: boolean; savedRoleplay: boolean }, t: TFunction): RowState
  export function characterValueLine(i: { name: string | null; sceneOn: boolean }, t: TFunction): string
  export function interactiveRowState(i: { on: boolean; savedRoleplay: boolean; sending: boolean }, t: TFunction): RowState
  export function thisChatHint(temporary: boolean, t: TFunction): string
  export const ToolsRow: React.FC<{ id: ToolsRowId; icon: LucideIcon; name: string; value: string;
    reason?: string | null; control: React.ReactNode }>
  ```
- **A blocked option that is on can still be turned off.** Its switch stays enabled while on and is disabled only while off (`canTurnOn: false`). The reason shows either way.
- `sourcesValueLine` returns the saved role-play reason when anything is pinned or attached in such a chat.
- `ToolsRow` renders `<div data-tools-row={id} tabIndex={-1}>`, holding the icon, the name, the value line (`id="tools-row-<id>-value"`) and the control.
  - The control is described by the value line through `aria-describedby`.
  - When `reason` is set, it shows under the value line with a warning tone.

**Copy** (`playground` namespace, `composer.tools.*`):

| Key | English |
|---|---|
| `thisChat` | "This chat" |
| `thisChatHint` | "Saved with this conversation" |
| `thisChatTemporaryHint` | "Kept while this temporary chat is open" |
| `nextMessage` | "Next message only" |
| `nextMessageHint` | "Turns off after you send" |
| `sources` | "Sources" |
| `sourcesPinned` | "{{count}} pinned" |
| `sourcesNone` | "Nothing pinned" |
| `sourcesOnly` | "answers only from sources" |
| `webSearchOn` | "Searches the web before each answer" |
| `off` | "Off" |
| `webSearchSourcesOnly` | "Can't search the web while answers come only from your sources" |
| `savedRoleplayBlocked` | "A saved role-play chat can't send this. Start a new chat to use it." |
| `character` | "Character" |
| `characterNone` | "None" |
| `characterSceneOn` | "{{name}} · scene on" |
| `interactive` | "Interactive response" |
| `interactiveHint` | "Answer with an interactive view (OpenUI)" |
| `newChatDefaults` | "Defaults for new chats" |
| `newChatDefaultsHint` | "Markdown formatting, default instructions and more · Settings" |
| `advancedSettingsHint` | "Context window, sampling, request overrides" |

Tabs and files reuse `composer.contextTabs` and `composer.contextFiles`.

- [ ] **Step 1: Write the failing tests.**
  - "lists pinned results, tabs and files". `{ pinned: 2, tabs: 3, files: 0 }` gives "2 pinned · 3 tabs".
  - "says Nothing pinned".
  - "adds answers only from sources". This gives "Nothing pinned · answers only from sources".
  - "warns about pinned sources in a saved role-play chat".
  - "won't turn Web search on while answers come only from sources".
  - "won't turn Web search on in a saved role-play chat, but turns it off". Off gives `canTurnOn: false` with the reason. On gives `canTurnOn: true` with the reason.
  - "reads the character and whether the scene is on". This gives "Ada Lovelace · scene on", or "None".
  - "disables turning on Interactive response in a saved role-play chat".
  - "says a temporary chat's values last while it is open".
  - ToolsRow: "describes its control with the value line".
- [ ] **Step 2: Run them and watch them fail.**
  - Run: `bunx vitest run src/components/Option/Playground/__tests__/tools-rows.test.ts src/components/Option/Playground/__tests__/ToolsRow.test.tsx`
  - Expected: FAIL.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run the same command.** Expected: PASS.
- [ ] **Step 5: Commit** with `feat(chat): one row shape for Tools and the value lines it shows`.

### Task 18: The Tools panel replaces the old columns

**Files:**
- Create:
  - `apps/packages/ui/src/components/Option/Playground/ComposerToolsPanel.tsx`
  - `apps/packages/ui/src/components/Option/Playground/hooks/useComposerToolsRows.tsx`
- Modify `ComposerToolbar.tsx`:
  - Replace the column grid (`:636-810`) with a `toolsPanel` slot.
  - Keep the pro-mode server sync button and the "Saved locally + on your server" hint (`:811-848`) under the groups.
  - Delete:
    - the summary line `:603-635`;
    - the Generation style window (`:247`, `:316`, `:433`, `:447-457`, `:756-765`);
    - `<ParameterPresets>` `:766`;
    - the formatting guide toggle `:770-784`, its summary item and its `hiddenAttention` entry `:353`;
    - the readouts `:786-809` and the neutral filter `:359-365`;
    - the Improve slot in the panel `:715`;
    - `compareControl` `:767`, `modeLauncherButton`, `mcpControl`, `openUIRequestButton`, the character select, the role-play setup button and Chat settings, with their props.
- Modify `PlaygroundForm.tsx`:
  - build the rows with `useComposerToolsRows`;
  - delete `compareControl` `:3413-3425`, Modes `:5522-5534`, `mcpControl` `:5827` and `openUIRequestButton` `:5850-5875`.
- Delete `PlaygroundModeLauncher.tsx`, `PlaygroundMcpControl.tsx` and their tests.
- Delete the stale `composer.groups.*` keys from both catalogs after a grep shows no use.
- Test:
  - `__tests__/ComposerToolsPanel.test.tsx`
  - CC-08: rewrite `:137`, `:153`, `:329`, `:341`, `:353`, and add the cases below
  - the toolbar suites:
    - `ComposerToolbar.test.tsx`: `:210`, `:477-501`, `:604-707`
    - `ComposerToolbar.customize.test.tsx`: `:203`, `:369`, `:507`, `:654`, `:738`
    - `ComposerToolbar.role-play-mobile.test.tsx`
  - `PlaygroundForm.role-play-starter.integration.test.tsx`: `:5134-5171`
  - the source guards listed in Step 4

**Interfaces:**
- Consumes:
  - Tasks 10, 16 and 17;
  - `useInstructionsSummary`;
  - `instructionsSourceLabel` (`InstructionsSheet.tsx:26`);
  - `isSavedRoleplayConversation`.
- Produces:
  ```ts
  export const ComposerToolsPanel: React.FC<{ thisChat: React.ReactNode; nextMessage: React.ReactNode;
    temporary: boolean; onOpenAdvancedSettings: () => void; onOpenNewChatDefaults: () => void }>
  export function useComposerToolsRows(input: /* the values PlaygroundForm already has */): { thisChat: React.ReactNode; nextMessage: React.ReactNode }
  export function focusToolsRow(id: ToolsRowId): void   // in ComposerToolsPanel.tsx
  ```
- `focusToolsRow` focuses the first enabled `button` or `[role=switch]` in `[data-tools-row=id]`, or the row itself when none is enabled.
- **Layout:**
  - The panel keeps `<section id="composer-options-panel" aria-label="Composer tools">`.
  - **This chat** is a `role="group"` labelled by its heading, with `thisChatHint` under it.
    - Rows: Sources, Web search (only when `hasWebSearch`), Instructions, Character, Style, Model tools.
    - `md:grid-cols-2`, and one column below `md`.
  - **Next message only:** the Interactive response row.
  - **Footer:** two link buttons with their hints. "Advanced model settings" opens `CurrentChatModelSettings`. "Defaults for new chats" navigates to `/settings/chat`.
- **Controls** (the kept test ids):
  - Sources is a chevron button (`knowledge-search-toggle`) that opens Search & Context.
  - Web search is an antd `Switch` (`web-search-toggle`).
  - Instructions (`composer-instructions-button`) and Character (`composer-role-play-setup`) are chevron buttons that open their sheets.
  - Interactive response is a `Switch` (`openui-request-mode-toggle`).

- [ ] **Step 1: Write the failing tests.**
  - "groups the rows under This chat and Next message only". There are two groups named "This chat" and "Next message only", and their row names are in mockup order.
  - "says each group's lifetime". The texts "Saved with this conversation" and "Turns off after you send" are present.
  - "opens Advanced model settings and Defaults for new chats from the footer".
  - "focuses a row's control". `focusToolsRow("style")` focuses the Style row's first preset button. With every control disabled, it focuses the row.
  - "keeps the server sync hint in pro mode".
  - CC-08 cases:
    - "starts Compare from the model picker, not from Modes". No `PlaygroundModeLauncher.tsx`, and no non-test source references `playground:composer.modes`.
    - "keeps new-chat defaults in Settings, not in Tools or More tools". There is no `composer-formatting-guide-toggle`.
    - "opens Character & scene from the Character row". Closing the sheet returns focus to `composer-role-play-setup`.
    - "keeps character, scene and avatar in one Character & scene home". The Character row is the only Tools control that opens the sheet.
    - "has one Style home". There is no "Generation style" in /chat English copy or fallbacks.
    - "keeps Improve beside Send, not in Tools".
    - "names Advanced model settings once in /chat". No /chat English string or fallback calls this window "Chat settings".
- [ ] **Step 2: Run them and watch them fail.**
  - Run: `bunx vitest run src/components/Option/Playground/__tests__/ComposerToolsPanel.test.tsx src/components/Option/Playground/__tests__/composer-one-name-one-home.test.tsx`
  - Expected: FAIL.
- [ ] **Step 3: Implement.** Then rewrite the toolbar and integration cases under Files so they find the same controls by their row names.
- [ ] **Step 4: Run every suite the panel touches.**
  - Run: `bunx vitest run src/components/Option/Playground src/components/Chat/composer src/tutorials`
  - Expected: PASS, apart from known failures.
  - Update these source guards where they read the old grid:
    - `Playground.responsive-parity.guard.test.ts:56-126`
    - `Playground.cockpit-regression.guard.test.ts:60`
    - `Playground.horizon0c-layout-a11y.test.tsx:33`
    - `Playground.horizon0d-retire-pro-and-state.test.tsx:172`
    - `PlaygroundForm.signals.guard.test.ts:33`
    - `composer-toolbar-size-tokens.guard.test.tsx` (the Modes trigger)
    - `tutorials/__tests__/p1-target-contracts.test.ts:134`
  - Each keeps its intent, and none is deleted.
- [ ] **Step 5: Check the ratchet.**
  - Run: `wc -l src/components/Option/Playground/PlaygroundForm.tsx`
  - Expected: no more than the line count at the start of Task 11.
- [ ] **Step 6: Commit** with `feat(chat): Tools shows rows grouped by how long they last`.

## Part F: Chips

### Task 19: Each chip opens its row (finding 7)

**Files:**
- Modify:
  - `hooks/usePlaygroundContextItems.ts`: the item set;
  - `ComposerToolbar.tsx`: delete the overrides at `:488-495`, the strip's id allow-list `:332-344`, and the tabs and files buttons `:566-591`;
  - `PlaygroundForm.tsx`: `onFocusToolsRow`.
- Test:
  - `__tests__/usePlaygroundContextItems.role-play.test.tsx`
  - `__tests__/usePlaygroundContextItems.rows.test.tsx`
  - `__tests__/ComposerToolbar.test.tsx:554-604`

**Interfaces:**
- Consumes:
  - `focusToolsRow`;
  - Task 10's `ChatStyle`;
  - Task 17's value lines;
  - the Instructions source label;
  - the panel's open state (`useCasualComposerDisclosure("playgroundComposerOptionsExpanded")`, `PlaygroundForm.tsx:5559`).
- **`onFocusToolsRow(id)` in PlaygroundForm** opens the panel when it is closed, then calls `focusToolsRow(id)` after the commit.
- New hook input: `onFocusToolsRow: (id: ToolsRowId) => void`.
- **The item set:**

| Chip | Shown when | Body | × |
|---|---|---|---|
| `sources` | anything pinned, tabs, files, or `sourcesOnly` | `onFocusToolsRow("sources")` | none |
| `webSearch` | web search on and not `sourcesOnly` | focus row | turns it off (today's) |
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
  - "hides the Web search chip while answers come only from sources".
  - "shows no Knowledge, Prompt, Preset or role-play layer chips".
  - ComposerToolbar, driven through PlaygroundForm's `onFocusToolsRow`: "opens Tools and focuses the row when a chip is clicked". With the panel closed, clicking the Web search chip opens `composer-options-panel` and focuses `web-search-toggle`.
- [ ] **Step 2: Run them and watch them fail.**
  - Run: `bunx vitest run src/components/Option/Playground/__tests__/usePlaygroundContextItems.rows.test.tsx src/components/Option/Playground/__tests__/usePlaygroundContextItems.role-play.test.tsx src/components/Option/Playground/__tests__/ComposerToolbar.test.tsx`
  - Expected: FAIL.
- [ ] **Step 3: Implement.** Rewrite the role-play chip tests for the folded `character` and `instructions` chips.
- [ ] **Step 4: Run the same command plus `src/components/Option/Playground/__tests__/ComposerToolbar.customize.test.tsx`.** Expected: PASS.
- [ ] **Step 5: Commit** with `feat(chat): chips open their Tools row and only option chips turn things off`.

## Part G: Answer notes

### Task 20: Each answer records whether its web search and interactive view happened

**Files:**
- Modify:
  - `hooks/chat-modes/normalChatMode.ts:590-656`: `preparePrompt` returns `webSearchRan: true` whenever a search ran, and `webSearchFailed: true` when it threw. The event stays.
  - `hooks/chat-modes/chatModePipeline.ts` (`:888`, `:910`, `:1351-1358`, `:1450`): put `metadataExtra.webSearchRan`, `webSearchFailed` and `interactiveRequested` (when `dynamicUIRequest` is set) on the answer's variant and in `saveMessageOnSuccess`.
  - `PlaygroundForm.tsx:1387-1400`: the toast body becomes "This answer doesn't use web results. Check Manage web search in Settings › Preferences." on the same key.
- Test: `hooks/chat-modes/__tests__/answer-notes-metadata.test.ts`

- [ ] **Step 1: Write the failing tests.**
  - "marks the answer when web search fails". With the search throwing, the saved message has `metadataExtra.webSearchFailed === true`, and `WEB_SEARCH_FAILED_EVENT` still fires.
  - "marks the answer when web search ran with no results". With an empty result list, `webSearchRan` is true and there are no web sources.
  - "marks the answer when an interactive view was asked for". With `dynamicUIRequest: { renderer: "openui" }`, `metadataExtra.interactiveRequested` is true.
- [ ] **Step 2: Run them and watch them fail.**
  - Run: `bunx vitest run src/hooks/chat-modes/__tests__/answer-notes-metadata.test.ts`
  - Expected: FAIL.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run them plus `src/hooks/chat-modes`.** Expected: PASS.
- [ ] **Step 5: Commit** with `feat(chat): answers remember whether web search and interactive views happened`.

### Task 21: Each answer says what happened

**Files:**
- Create: `apps/packages/ui/src/components/Common/Playground/AnswerNotes.tsx`
- Modify:
  - `Message.tsx`: after the actions bar, before `message-sources` (`:3311-3431`). New optional props `showAnswerNotes?: boolean`, `onRetryWithWebSearch?: () => void` and `regenerateBlockedReason?: string | null`. The last disables Regenerate with that tooltip.
  - `CompactMessage.tsx:536-565`: the same notes behind the same prop.
  - `PlaygroundChat.tsx:1619`:
    - pass `showAnswerNotes`;
    - pass `onRetryWithWebSearch` only to the last answer whose search failed;
    - pass `regenerateBlockedReason` while web search is on.
  - **Retry with search (call 14, user-approved):** it sends the preceding question again as a new message with `requestOverrides: { webSearch: true }`, through the same `onSubmit` the composer's Send uses (`useChatActions.ts:3454`).
- Test:
  - `components/Common/Playground/__tests__/AnswerNotes.test.tsx`
  - `components/Option/Playground/__tests__/PlaygroundChat.answer-notes.test.tsx`

**Interfaces:**
- Produces:
  ```ts
  export const AnswerNotes: React.FC<{ sources?: Array<{ mode?: string }>; metadataExtra?: Record<string, unknown>;
    onShowSources?: () => void; onRetryWithWebSearch?: () => void }>
  ```
- It renders nothing unless there is a web result (`mode === "web_search"`), `webSearchRan`, `webSearchFailed`, or `interactiveRequested` without `metadataExtra.dynamic_ui`.
- "Show sources" calls `setSourcesExpanded(true)` and scrolls `message-sources` into view.

**Copy:**

| Key | English |
|---|---|
| `answerNotes.searched` | "Searched the web · {{count}} results" |
| `answerNotes.searchedNone` | "Searched the web · no results" |
| `answerNotes.showSources` | "Show sources" |
| `answerNotes.searchFailed` | "Web search failed, answered without it" |
| `answerNotes.retry` | "Retry with search" |
| `answerNotes.interactiveFallback` | "Asked for an interactive view; this answer is plain text." |
| `answerNotes.regenerateBlocked` | "Turn web search off to regenerate. Regenerating can't search the web." |

- [ ] **Step 1: Write the failing tests.**
  - "says how many web results the answer used". Five `web_search` sources and two `rag` sources give "Searched the web · 5 results". "Show sources" calls `onShowSources`.
  - "says a search ran with no results".
  - "says when web search failed and offers a retry".
  - "offers no retry without a handler".
  - "says an interactive request came back as plain text". `interactiveRequested` without `dynamic_ui` shows the fallback line, and with `dynamic_ui` it doesn't.
  - "shows nothing for an ordinary answer".
  - PlaygroundChat:
    - "asks the question again with web search from Retry". The last answer's retry calls `onSubmit` with the preceding question and `requestOverrides.webSearch === true`.
    - "says why Regenerate is unavailable while web search is on".
    - "shows no answer notes unless asked". `Message` without `showAnswerNotes` renders none, which is the side panel case.
- [ ] **Step 2: Run them and watch them fail.**
  - Run: `bunx vitest run src/components/Common/Playground/__tests__/AnswerNotes.test.tsx src/components/Option/Playground/__tests__/PlaygroundChat.answer-notes.test.tsx`
  - Expected: FAIL.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run them plus `src/components/Common/Playground src/components/Sidepanel/Chat src/components/Option/Playground/__tests__/PlaygroundChat*`.** Expected: PASS.
- [ ] **Step 5: Commit** with `feat(chat): every answer says whether it searched the web or fell back to text`.

## Part H: Proof and finish

### Task 22: Character & scene through the real form (finding 9)

**Files:**
- Test: `__tests__/PlaygroundForm.character-scene.integration.test.tsx`. Base it on `PlaygroundForm.role-play-starter.integration.test.tsx`'s harness, with antd's real `Modal`.

- [ ] **Step 1: Write the tests.**
  - "replaces the chat when a pick labelled Starts a new chat is applied" (9a):
    - in a saved character chat, open the Character row;
    - pick a character whose row says "Starts a new chat", then Apply;
    - the route replacement `applyAssistantSelection` uses is called once with the new selection.
  - "stacks Avatar settings above the sheet" (9b). After Avatar "Change", the avatar dialog's `.ant-modal-root` comes after the sheet's in `document.body`, and its `z-index` is not lower.
  - "reaches Avatar from Tools on a phone" (9c). At a 390 px viewport (`matchMedia` mocked as the mobile suites do):
    - Tools → Character row → sheet;
    - Avatar "Change" opens the avatar settings.
- [ ] **Step 2: Run them.**
  - Run: `bunx vitest run src/components/Option/Playground/__tests__/PlaygroundForm.character-scene.integration.test.tsx`
  - Expected: PASS. These pin behaviour that already exists.
  - If one fails, the behaviour is broken: debug it as a finding, fix it, and ledger the cause.
  - Before trusting a pass, make each test fail once by breaking its precondition: skip Apply, render the avatar Modal first, or hide the Character row on mobile.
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
  - `src/tutorials/definitions/playground.ts`:
    - the More tools step (`:90-96`) says what that button holds;
    - the MCP step (`:127`) is titled "Model tools";
    - the customize step (`:52-60`) names the Tools rows.
- Modify: the spec. Mark Stage 4 shipped, and correct anything this plan changed, by pointing at its calls 1-19.

- [ ] **Step 1: Update every locator and tutorial string to the new names.**
  - "Context setup", "Prompts & people" and "Response & tools" become the groups "This chat" and "Next message only".
  - "Chat settings" and "Current Chat Model Settings" become "Advanced model settings".
  - "On until you turn it off." becomes "On for this chat.".
  - The compare chip keeps its "Compare · 2 models" text.
  - Kept test ids stay. Keep each spec's intent; delete no test.
- [ ] **Step 2: Run the e2e unit tests and the tutorial contracts.**
  - Run: `bunx vitest run src/tutorials` from `apps/packages/ui`, and the `e2e/utils/__tests__` suite from `apps/tldw-frontend`.
  - Expected: PASS.
- [ ] **Step 3: Run the whole-branch gates and compare each with base `87d0062b66`.**
  - The wide Vitest suite over Option/Playground, Option/Prompt, Option/Settings, Common, models, hooks, db, libs, Layouts, Sidepanel and tutorials: the failing names must equal the base list.
  - `tsc --noEmit`: no errors beyond the base's.
  - ESLint on every changed file: clean.
  - `node scripts/check-chat-notes-copy.mjs origin/dev`: exit 0.
  - `wc -l PlaygroundForm.tsx`: at most 7845.
- [ ] **Step 4: Commit** with `test(e2e): follow Stage 4's names and homes` and `docs(chat): mark Stage 4 shipped and record its calls`.
