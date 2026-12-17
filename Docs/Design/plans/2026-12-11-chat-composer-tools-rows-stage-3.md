# Chat composer Tools, Stage 3: Character & scene sheet

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** One "Character & scene" sheet replaces the Role-play setup drawer. It holds the character, the scene, the avatar, and a link to Instructions. The Avatar button leaves Tools.

**Architecture:**
- The sheet is the existing `RolePlaySetupDrawer.tsx`, reshaped. It keeps its tested apply machinery: guards, scene compare-and-swap, and destination receipts.
- The rule that decides whether a character switch starts a new chat moves out of `PlaygroundForm.applyAssistantSelection` into a pure module. Apply uses it to route, and the sheet uses it to say so before you pick.
- The avatar session publishes "ready" and the current avatar's name to its existing zustand store. The sheet shows Avatar exactly when Change would work.
- Behavior shows the same source line as the Instructions sheet, through a hook exported from `PlaygroundInstructions.tsx`.

**Tech Stack:** React 18, antd 6.2, zustand, i18next, Vitest + Testing Library, Playwright (e2e locators only).

**Spec:** `Docs/Design/2026-12-11-chat-composer-tools-rows-design.md`. The relevant parts are:
- "Character & scene sheet (mockup 4)"
- "Resolved during the builder review" 3-4
- "Stages" 3

Mockup: `Docs/Design/assets/chat-composer-tools-rows/4-character.png`.

## Global Constraints

- **Copy** goes through the i18next catalog (`apps/packages/ui/src/assets/locale/en/*.json`, nested keys) **and** the extension catalog (`apps/packages/ui/src/public/_locales/en/*.json`, flat `section_key: {message}` keys). `node scripts/check-chat-notes-copy.mjs origin/dev`, run from `apps/packages/ui`, must exit 0.
- **CC-08** (`components/Option/Playground/__tests__/composer-one-name-one-home.test.tsx`) gets a case for each home this stage moves, in the task that moves it.
- **The extension side panel must keep working unchanged.** `AssistantSelect` and the avatar store are shared, so every new prop is optional, and omitting it gives today's behaviour.
- **No backend changes.**
- **Spec anti-goals:**
  - losing typed instructions, saved prompts or settings while moving controls;
  - two controls for one setting.
- **No user-facing "this chat" for instructions.** Instructions are stored per model and selected globally until Stage 4 (Stage 2, plan call 2).
- **`PlaygroundForm.tsx` sits at its max-lines ratchet** and must not grow overall. This stage removes more from it than it adds.
- **Tests:** `bunx vitest run <file>` from `apps/packages/ui`.
- **ESLint**, from `apps/`: `tldw-frontend/node_modules/.bin/eslint --quiet --config tldw-frontend/eslint.config.mjs --suppressions-location tldw-frontend/eslint-suppressions.packages-ui.json <absolute files>`.
- **Known failures:** compare every red test against the base commit `10dbfd7f16` (Stage 2's head). A failure is pre-existing only if it also fails there.
- **Commits** end with `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`. Never use `--no-verify`.
- **The PR is opened, not armed.** It lands after #4729.

## Calls made for this stage (beyond the spec)

1. **The sheet is an antd `Modal`, like Instructions.**
   - It replaces the right-hand `Drawer`, so Instructions, the Scene Director and Avatar settings stack cleanly over it.
   - It sets `maskClosable={false}`, which is the Stage 2 lesson: a stray click must not drop edits.
   - The file, the component and the type names keep `RolePlaySetup*`, and the `composer-role-play-setup` test id stays. Renaming them is churn with no user effect.
2. **Generation style leaves the sheet.** The spec says Style is not repeated there.
   - It stays in Tools › Generation style until Stage 4's inline Style row.
   - The apply payload loses `generationPresetKey` and `resetGenerationStyle`, and `PlaygroundForm`'s branches for them go.
   - Saved setups still store and apply a generation style. Saving from the sheet records the chat's current one.
   - The "Generation: <preset>" status chip opens this drawer today (`usePlaygroundContextItems.ts:331`). It would land on a sheet with no Generation style, so it opens the Generation style window instead (Task 4).
3. **Controls that are replaced or dropped:**
   - "Clear identity" becomes the "No character" row.
   - "Reset generation" goes with Generation style.
   - "Preview changes" is dropped. The mockup has none, and Apply now applies only a character and a scene.
4. **Scene keeps its switch, notes, Clear scene and Reset scene.**
   - The aspect fields leave the sheet; the Scene Director (`ActorPopout`) already edits them.
   - "Open Scene Director" closes the sheet first, asking if there are unsaved changes, because the Director writes the same scene.
5. **Avatar is decoration and a server attachment, so Change is not staged with Apply.**
   - Change opens today's Avatar settings window over the sheet, which applies immediately.
   - The section is shown only while the avatar host is live (connected, not demo), which is exactly when Change works.
   - It shows the avatar's name. A thumbnail would need the authenticated asset pipeline, so it is skipped.
6. **Modes › "Character / Scene" becomes "Character & scene" and opens the sheet.** The other Scene Director entry points stay as they are until Stage 4 reworks the chips:
   - the cockpit's Scene Director button;
   - the chips;
   - the composer notices;
   - the pickers' "open actor settings" event.
7. **The Tools character picker stays** until Stage 4's Character row replaces it.
8. **What the Instructions sheet says about a character:**
   - **Saved (tracked) character chat:**
     - The note says the instructions replace the character's own prompt.
     - The "Also sent first: your default instructions" line is hidden, because that path sends only the typed text and never the default (`native-history-character-send.ts:645-650`).
     - The server uses the request's system message instead of the character card's prompt (`chat_service.py:3557-3561`).
   - **Overlay chat:** the note says the character's prompt is sent after these instructions (`normalChatMode.ts:692-727`).
   - **Tracked persona:** no note.
9. **Row labels use the selection a pick would apply,** including its tracked or overlay mode.
   - The row already selected is never labelled.
   - The note under the picker shows when picking another character would start a new chat.
10. **The spec is wrong about saved character chats; the plan follows the code.**
    - "Resolved during the builder review" 3 says the Instructions sheet notes "Sent after Ada's character prompt".
    - In fact, typed instructions are sent as the request's system message, and the server then skips the character card's prompt. So they replace it (call 8).
    - Making them truly "sent after" would change what every saved character chat sends today, so it is not done here. Task 9 corrects the spec line.
11. **Saved prompts in a saved character chat.**
    - Sending refuses a selected saved prompt there (`useChatActions.ts:4285` gives `native_history_explicit_context_unsupported`), so picking one in Instructions makes the chat unsendable.
    - There, Save writes the saved prompt's text as typed instructions, and the sheet says so. A saved prompt that is already selected shows the same line.
12. **With nothing typed in a saved character chat, the character's own prompt is what's sent.** Instructions and Behavior say "{{name}}'s own prompt", not "Default" or "None", because the default isn't sent there.

## Review Focus

1. **The label and the apply must agree.** A row labelled "Starts a new chat" must start one on Apply, and an unlabelled row must not.
   - Task 5: "applies the same selection it labelled".
2. **Leaving the sheet with unsaved changes:**
   - "Open Scene Director" asks first.
   - Avatar's Change and "Edit in Instructions" open over the sheet and keep its draft.
   - Task 6: "asks before discarding when leaving for the Scene Director".
   - Task 7: "opens Avatar settings over the sheet and keeps the draft".
3. **Offline or demo mode.** Avatar is hidden, and losing the connection while the sheet is open hides it.
   - Task 3: "keeps the host not ready offline and in demo mode".
   - Task 7: "hides Avatar while the avatar host isn't ready".
4. **"No character":**
   - In a saved character chat it is labelled and starts a new chat.
   - In a plain chat it only clears the character.
   - Task 5: "labels No character in a saved character chat" and "offers No character first and stages clearing the character".
5. **Instructions in a saved character chat say what is actually sent:**
   - the replace note;
   - "{{name}}'s own prompt" when nothing is typed;
   - a saved prompt kept as typed text instead of blocking the send.
   - Task 9: "says the character's own prompt is sent when nothing is typed" and "saves a saved prompt as typed text in a saved character chat".

---

### Task 1: One rule for "this pick starts a new chat"

**Files:**
- Create: `apps/packages/ui/src/components/Option/Playground/character-switch.ts`
- Modify: `apps/packages/ui/src/components/Option/Playground/PlaygroundForm.tsx:1897-1923` (`matchesActiveChat`, `nativeCharacter`, `replacing` inside `applyAssistantSelection`)
- Test: `apps/packages/ui/src/components/Option/Playground/__tests__/character-switch.test.ts`

**Interfaces:**
- Produces:
  ```ts
  import type { State } from "@/store/option/types"
  export type SwitchChat = Pick<State, "serverChatId" | "historyId" | "temporaryChat" |
    "serverChatMetaLoaded" | "serverChatAssistantKind" | "serverChatAssistantId" | "serverChatCharacterId">
  export type SwitchHistory = { present: boolean; ownerKind: HistoryOwnerV1["kind"] | null }
  export function assistantSelectionMatchesChat(selection: AssistantSelection | null, chat: SwitchChat): boolean
  export function isNativeCharacterSwitch(selection: AssistantSelection | null, history: SwitchHistory, savedSettingsOnly?: boolean): boolean
  export function assistantSwitchStartsNewChat(selection: AssistantSelection | null, chat: SwitchChat, history: SwitchHistory,
    options?: { savedSettingsOnly?: boolean; freshCharacterRoute?: boolean }): boolean
  ```
  The bodies are today's three expressions moved verbatim. `history.present` stands for `Boolean(historySelection)`, and `history.ownerKind` for `historySelection?.getCurrent().owner?.kind ?? null`. Every `HistoryOwnerV1` (`services/chat-history-selection.ts:54`) has a kind, so `null` means no owner, exactly as today's truthiness check does.

- [ ] **Step 1: Write the failing tests.**
  - Fixtures:
    - **`saved`:** `{ serverChatId: "c1", historyId: "h1", temporaryChat: false, serverChatMetaLoaded: true, serverChatAssistantKind: "character", serverChatAssistantId: null, serverChatCharacterId: 7 }`
    - **`fresh`:** every field `null` or `false`, and `serverChatMetaLoaded: false`
    - **`history`:** `{ present: true, ownerKind: "native" }`
    - **`pick(id, mode)`:** `{ kind: "character", id, name: id, metadata: { selectionMode: mode } }`
  - Cases:
    - "keeps the chat when the pick is the saved chat's own character": `assistantSwitchStartsNewChat(pick("7","tracked"), saved, history)` is `false`.
    - "starts a new chat for another tracked character in a saved chat": `pick("8","tracked")` gives `true`.
    - "keeps the chat for an overlay pick": `pick("8","overlay")` gives `false`.
    - "starts a new chat for No character in a saved character chat": `null` gives `true`.
    - "keeps a fresh unsaved chat": `pick("8","tracked")` with `fresh` and `{ present: true, ownerKind: null }` gives `false`.
    - "starts a new chat in a temporary chat": `fresh` with `temporaryChat: true` gives `true`.
    - "starts a new chat when the chat lives only on this device": `fresh` with `{ present: true, ownerKind: "local" }` gives `true`.
    - "never starts a new chat for saved settings only": `pick("8","tracked")`, `saved`, `history`, `{ savedSettingsOnly: true }` gives `false`.
- [ ] **Step 2: Run the tests and watch them fail.**
  - Run: `bunx vitest run src/components/Option/Playground/__tests__/character-switch.test.ts`
  - Expected: FAIL, module not found.
- [ ] **Step 3: Implement `character-switch.ts`.** Then replace the three locals in `applyAssistantSelection` with calls to it. Keep `nativeCharacter` as a local from `isNativeCharacterSwitch`, because later code in that function reads it.
- [ ] **Step 4: Run the tests and watch them pass.**
  - Run: `bunx vitest run src/components/Option/Playground/__tests__/character-switch.test.ts src/components/Option/Playground/__tests__/PlaygroundForm.role-play-starter.integration.test.tsx`
  - Expected: PASS. The second file is the regression net for the moved rule.
- [ ] **Step 5: Commit** with `refactor(chat): one rule for when a character switch starts a new chat`.

### Task 2: AssistantSelect: an optional "No character" row and row notes

**Files:**
- Modify: `apps/packages/ui/src/components/Common/AssistantSelect.tsx` (props at `:30-50`, `handleSelect` at `:604`, rows at `:900-990`)
- Test: `apps/packages/ui/src/components/Common/__tests__/AssistantSelect.behavior.test.tsx`

**Interfaces:**
- Produces two optional props:
  ```ts
  noneOption?: { label: string; selected: boolean; note?: string | null; onSelect: () => void }
  /** Called with the selection a click would apply, mode included. */
  entryNote?: (candidate: AssistantSelection) => string | null
  ```
  - **The candidate:** `handleSelect` already builds the selection as `{ ...entry, metadata: { ...(entry.metadata ?? {}), selectionMode: nextMode } }`. Extract that into one `toCandidate(entry)` and use it for both the pick and `entryNote`.
  - **The none row:**
    - comes first on every tab;
    - has an `X` icon and `aria-label={label}`;
    - shows a check when `selected`;
    - on click it calls `onSelect`, then closes the menu and restores focus, exactly like a pick.
  - **A note** renders as `<span className="text-xs text-text-subtle">` before the kind label. The selected row never gets one.

- [ ] **Step 1: Write the failing tests.** Each one mocks `listAllCharacters.mockResolvedValueOnce([{ id: "7", name: "Mira" }, { id: "8", name: "Captain Reyes" }])`, the way the file's existing tests do.
  - **"lists No character first and picks it":** the first button in `assistant-select-menu` is named "No character". Clicking it calls `onSelect` once, and the menu closes.
  - **"labels each row with the note for the selection it would apply":**
    - `entryNote = vi.fn((c) => c.id === "8" ? "Starts a new chat" : null)`.
    - The row "Captain Reyes" contains "Starts a new chat".
    - `entryNote` was called with `expect.objectContaining({ id: "8", metadata: expect.objectContaining({ selectionMode: "tracked" }) })`.
  - **"never labels the selected row":** with `selection` set to id `"8"`, the "Captain Reyes" row has no note.
  - **"adds nothing without the new props":** there is no "No character" button and no note.
- [ ] **Step 2: Run them and watch them fail.**
  - Run: `bunx vitest run src/components/Common/__tests__/AssistantSelect.behavior.test.tsx`
  - Expected: the first three FAIL; the fourth PASSES.
- [ ] **Step 3: Implement the props.**
- [ ] **Step 4: Run them, plus the side panel's users, and watch them pass.**
  - Run: `bunx vitest run src/components/Common/__tests__/AssistantSelect.behavior.test.tsx src/components/Common/__tests__/AssistantSelect.tabs.test.tsx src/components/Sidepanel`
  - Expected: PASS.
- [ ] **Step 5: Commit** with `feat(chat): AssistantSelect can offer No character and say what a pick does`.

### Task 3: The avatar store says when Avatar can work, and which avatar is current

**Files:**
- Modify: `apps/packages/ui/src/store/buddy-management.ts`
- Modify: `apps/packages/ui/src/components/Common/PersonaBuddy/IndependentBuddyHost.tsx` (`IndependentBuddySession`, from `:50`)
- Test: `apps/packages/ui/src/components/Common/PersonaBuddy/__tests__/IndependentBuddyHost.test.tsx`

**Interfaces:**
- Produces:
  - store fields `hostReady: boolean` (default `false`) and `currentName: string | null` (default `null`);
  - setters `setHostReady(ready: boolean)` and `setCurrentName(name: string | null)`.
- `IndependentBuddySession`:
  - sets `hostReady` to `true` on mount;
  - sets `false` and `currentName = null` on unmount;
  - publishes `profiles.find((p) => p.id === attachment.attachment?.buddy_id)?.name ?? null` whenever `profiles` or `attachment` change.
- `IndependentBuddyHost` already returns `null` when offline, in demo mode or unconfigured (`:692-696`). So "not ready" needs no new condition.

- [ ] **Step 1: Write the failing tests.**
  - **"marks the avatar host ready only while a session runs":** with a connected render, `useBuddyManagementStore.getState().hostReady` is `true`. After unmount it is `false`.
  - **"keeps the host not ready offline and in demo mode":** with demo mode on, `hostReady` is `false`. With the connection not connected, it is also `false`.
  - **"publishes the attached avatar's name":** an attachment whose `buddy_id` matches a profile named "Clockwork owl" makes `currentName` "Clockwork owl".
- [ ] **Step 2: Run them and watch them fail.**
  - Run: `bunx vitest run src/components/Common/PersonaBuddy/__tests__/IndependentBuddyHost.test.tsx`
  - Expected: FAIL on `hostReady` and `currentName`.
- [ ] **Step 3: Implement the store fields and the two effects.**
- [ ] **Step 4: Run the PersonaBuddy tests and watch them pass.**
  - Run: `bunx vitest run src/components/Common/PersonaBuddy`
  - Expected: PASS.
- [ ] **Step 5: Commit** with `feat(avatar): publish when the avatar host is live and the current avatar`.

### Task 4: The drawer becomes the Character & scene sheet

**Files:**
- Modify: `apps/packages/ui/src/components/Option/Playground/RolePlaySetupDrawer.tsx`:
  - payload `:41-47`;
  - generation and preview state;
  - JSX `:1098-1396`.
- Modify: `apps/packages/ui/src/components/Option/Playground/PlaygroundForm.tsx`:
  - `handleApplyRolePlaySetup` at `:3046-3125`: drop `preset`, `settings` and both generation branches;
  - stop passing `settings`.
- Modify: `ComposerToolbar.tsx:489-493` (`resolvedClick`). The `rolePlayGenerationStyle` chip opens the Generation style window (`setGenerationStyleOpen(true)`) instead of the sheet.
- Modify: both en catalogs (`playground` namespace).
- Test:
  - `__tests__/RolePlaySetupDrawer.test.tsx`
  - `__tests__/RolePlaySetupDrawer.identity.test.tsx`
  - `__tests__/RolePlaySetupDrawer.scene-ownership.test.tsx`
  - `__tests__/PlaygroundForm.role-play-starter.integration.test.tsx`
  - `__tests__/ComposerToolbar.test.tsx`

**Interfaces:**
- Produces: `RolePlaySetupApplyPayload = { identitySelection?: AssistantSelection; clearIdentity?: boolean; sceneSettings?: ActorSettings }`.
- The sheet:
  - `Modal`, `width={600}`, `maskClosable={false}`, `keyboard={!saving}`, `onCancel={requestClose}`;
  - title `composer.characterScene` "Character & scene";
  - returns focus in `afterClose`, which replaces the Drawer's `afterOpenChange`.
- **Footer:**
  - on the left, a "Saved setups" button (`composer.savedSetups`) with `aria-expanded` and `aria-controls`;
  - on the right, today's Review saved scene, Retry, Cancel and Apply, with the status lines above them.
- **Saved setups:** the button toggles a `<section aria-label="Saved setups">` that holds `SavedRolePlaySetupsPanel`, as the body's last block. It is collapsed on open.
- **Removed:**
  - the Generation style section;
  - Clear identity and Reset generation;
  - Preview changes. Only the sheet's use goes: `RolePlaySetupPreview` stays, because Saved setups and the startup template window use it;
  - the `<details>`/"Scene details" wrapper.
  The Scene section is finished in Task 6, and Avatar and Behavior in Task 7.
- **Discard dialog copy:**
  - `composer.discardSetupTitle` becomes "Discard unsaved changes?"
  - `composer.discardSetupHelp` becomes "Your character and scene changes will be discarded."

- [ ] **Step 1: Write the failing tests.**
  - **`ComposerToolbar.test.tsx`, "opens Generation style from the generation chip":**
    - Use a context item `{ id: "rolePlayGenerationStyle", label: "Generation", value: "Precise", onClick }` and `rolePlayActions.onOpenRolePlaySetup`.
    - Click the chip. The "Generation style" dialog opens.
    - Neither `onOpenRolePlaySetup` nor `onClick` is called.
  - The rest go in `RolePlaySetupDrawer.test.tsx`.
  - **"is the Character & scene sheet":**
    - `getByRole("dialog", { name: "Character & scene" })` is found.
    - None of these texts are present: "Generation style", "Reset generation", "Clear identity", "Preview changes".
  - **"opens Saved setups from the footer":**
    - "Saved setups" starts with `aria-expanded="false"`.
    - After a click it is `"true"`, and `getByRole("region", { name: "Saved setups" })` is found.
  - **"saves the current setup with the chat's generation style":**
    - `beforeState.generationStyle = { key: "precise", label: "Precise" }`.
    - Save the current setup from the panel.
    - `onSaveRolePlaySetup` receives `rolePlay.generation.presetKey === "precise"`.
  - **"keeps edits when the backdrop is clicked":** after a scene notes edit, a backdrop click doesn't call `onClose`. Click the backdrop the way `InstructionsSheet.test.tsx`'s "keeps the draft when the backdrop is clicked" does.
- [ ] **Step 2: Run them and watch them fail.**
  - Run: `bunx vitest run src/components/Option/Playground/__tests__/RolePlaySetupDrawer.test.tsx`
  - Expected: FAIL, because the dialog is named "Role-play setup".
- [ ] **Step 3: Implement the sheet shell and the removals.** Then update the other tests:
  - **Every existing test** that finds the dialog by "Role-play setup" now finds "Character & scene".
  - **Tests of removed controls** (Generation style, Clear identity, Reset generation, Preview changes) are deleted with them.
  - **In `role-play-starter`:**
    - the stub buttons drop `generationPresetKey`;
    - "Form role-play continuation fences generation and leaves instructions alone after %s" (`:3593`) drops its `"generation settings setter"` boundary;
    - "Form manual Scene CAS preserves its original selected-model lease after a generation change settles (%s)" (`:2939`) is re-targeted to a scene-only apply. If it only exercised the generation write, delete it with the code (a ruling).
- [ ] **Step 4: Run them and watch them pass.**
  - Run: `bunx vitest run src/components/Option/Playground/__tests__/RolePlaySetupDrawer.test.tsx src/components/Option/Playground/__tests__/RolePlaySetupDrawer.identity.test.tsx src/components/Option/Playground/__tests__/RolePlaySetupDrawer.scene-ownership.test.tsx src/components/Option/Playground/__tests__/PlaygroundForm.role-play-starter.integration.test.tsx src/components/Option/Playground/__tests__/saved-role-play-setups.test.ts src/components/Option/Playground/__tests__/ComposerToolbar.test.tsx`
  - Expected: PASS.
- [ ] **Step 5: Commit** with `feat(chat): the Role-play setup drawer becomes the Character & scene sheet`.

### Task 5: Character: "No character", and "Starts a new chat" before you pick

**Files:**
- Modify: `RolePlaySetupDrawer.tsx` (the Character block, `:1201-1220` today)
- Modify: both en catalogs
- Test:
  - `__tests__/RolePlaySetupDrawer.identity.test.tsx`. Its picker lists "Ada" (`char-ada`); the current character is "Mira" (`char-mira`).
  - `__tests__/PlaygroundForm.role-play-starter.integration.test.tsx`

**Interfaces:**
- Consumes `assistantSwitchStartsNewChat` from Task 1, with:
  - `useStoreMessageOption`, using a selector so it re-renders if the chat changes;
  - `{ present: Boolean(historySelection), ownerKind: historySelection?.getCurrent().owner?.kind ?? null }`, from the `useHistorySelectionContext()` that the sheet already reads.
- Consumes `noneOption` and `entryNote` from Task 2.
- **Behaviour:**
  - **`noneOption`:**
    - label `composer.noCharacter` "No character";
    - `selected` when `afterState.identity` is `null`;
    - `onSelect` stages `setStagedIdentity(null)` and `setClearIdentity(Boolean(beforeState.identity))`;
    - `note`: "Starts a new chat" when the rule says so for `null`.
  - **`entryNote`:** `(c) => rule(c) ? t("playground:composer.startsNewChat", "Starts a new chat") : null`.
  - **The note under the picker:** `composer.switchStartsNewChat`, "Switching character starts a new chat. This one stays in History, and your draft comes with you." It shows when the rule holds for `{ kind: "character", id: "", name: "", metadata: { selectionMode: "tracked" } }`.
    - The probe is tracked because the sheet passes `AssistantSelect` no `selectionModePreference`, so every character pick there applies as tracked (`AssistantSelect.tsx:130`), even when the current character is an overlay.
    - Copying the current character's mode would hide the note while the rows say "Starts a new chat".

- [ ] **Step 1: Write the failing tests:**
  - **"offers No character first and stages clearing the character":** with a character in `beforeState`, pick "No character" and Apply. `onApply` gets `expect.objectContaining({ clearIdentity: true })`.
  - **"labels characters that would start a new chat in a saved chat":**
    - The message store holds Task 1's `saved` fields, and history is present.
    - The "Ada" row says "Starts a new chat".
    - The note is shown.
  - **"labels No character in a saved character chat":** the "No character" row says "Starts a new chat".
  - **"labels nothing in a fresh chat":** the store is fresh. There is no "Starts a new chat" and no note.
  - **"applies the same selection it labelled":**
    - In the saved chat, pick "Ada" and Apply.
    - `payload.identitySelection.metadata.selectionMode` is `"tracked"`.
    - `assistantSwitchStartsNewChat(payload.identitySelection, saved, history)` is `true`.
  - **Integration, "carries the draft into the new chat when a character switch starts one":**
    - In a saved chat, type "half a thought" in the composer.
    - Apply another character through the drawer stub.
    - The new chat's composer still holds "half a thought".
    - This pins the note's promise and may pass before any change. If it fails and carrying the draft over isn't a small fix, drop ", and your draft comes with you" from the note and record a ruling. Don't build carry-over in this stage.
- [ ] **Step 2: Run them and watch them fail.**
  - Run: `bunx vitest run src/components/Option/Playground/__tests__/RolePlaySetupDrawer.identity.test.tsx src/components/Option/Playground/__tests__/PlaygroundForm.role-play-starter.integration.test.tsx -t "No character|new chat|labelled|draft into"`
  - Expected: the drawer cases FAIL, because there is no "No character" row.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run them and watch them pass** (same command). Expected: PASS.
- [ ] **Step 5: Commit** with `feat(chat): No character, and say a switch starts a new chat before it happens`.

### Task 6: Scene: switch, notes and a way to the Scene Director

**Files:**
- Modify: `RolePlaySetupDrawer.tsx` (the Scene section, and `requestClose` at `:267-310`)
- Modify: both en catalogs
- Test: `__tests__/RolePlaySetupDrawer.scene-ownership.test.tsx`

**Interfaces:**
- Consumes `openActorSettings` from `playground-cockpit-actions.ts:81`.
- **`requestClose`** gains an optional `then?: () => void`.
  - It runs after the close on both the clean path and the confirmed-discard path, and never after "Keep editing".
  - When `then` is given, focus is not returned to the opener, because the Scene Director takes it. `closeAndReturnFocus` gains `returnFocus = true`, and `afterClose` honours the same flag.
- **The section:**
  - the heading "Scene" with the `Switch` ("Scene enabled");
  - the "Scene notes" text area, always visible;
  - Clear scene and Reset scene;
  - a link button `composer.openSceneDirector` "Open Scene Director" that calls `requestClose(openActorSettings)`.
- The aspect inputs are removed.

- [ ] **Step 1: Write the failing tests:**
  - **"keeps scene aspects in the Scene Director, not the sheet":** with a scene that has an aspect named "Mood", there is no textbox named "Mood".
  - **"opens the Scene Director after closing":** with no edits, click "Open Scene Director".
    - `onClose` is called, then one `tldw:open-actor-settings` event is dispatched.
    - After animation frames flush, `returnFocusRef.current.focus` was not called.
  - **"asks before discarding when leaving for the Scene Director":**
    - Edit the notes, then click "Open Scene Director".
    - "Discard unsaved changes?" appears.
    - "Keep editing" dispatches nothing.
    - Clicking again and choosing "Discard" closes the sheet and dispatches once.
- [ ] **Step 2: Run them and watch them fail.**
  - Run: `bunx vitest run src/components/Option/Playground/__tests__/RolePlaySetupDrawer.scene-ownership.test.tsx`
  - Expected: FAIL.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run them and watch them pass** (same command). Expected: PASS.
- [ ] **Step 5: Commit** with `feat(chat): Scene in the sheet links to the Scene Director`.

### Task 7: Avatar and Behavior sections

**Files:**
- Modify: `RolePlaySetupDrawer.tsx`
- Modify: `PlaygroundInstructions.tsx`, adding `useInstructionsSummary`
- Modify: `InstructionsSheet.tsx`, exporting the source-label map
- Modify: both en catalogs
- Test: `__tests__/RolePlaySetupDrawer.test.tsx`

**Interfaces:**
- Consumes `hostReady` and `currentName` from Task 3.
- Produces from `PlaygroundInstructions.tsx`: `export function useInstructionsSummary(): InstructionsSummary | null`.
  - It reads `useStoreMessageOption` `selectedSystemPrompt`, `useStoreChatModelSettings` `systemPrompt` and `systemPromptTemplateId`, and finds the template with `getPromptTemplateById`, as `InstructionsSheet.tsx:118` does.
  - It uses the existing `useInstructionsSources` and `describeInstructions`.
  - It returns `null` while the sources resolve.
- Produces from `InstructionsSheet.tsx`: `export function instructionsSourceLabel(summary: InstructionsSummary, t: TFunction): string`.
  - This is today's `sourceLabel` map (`InstructionsSheet.tsx:210-217`). It returns the source only; "(edited)" stays a separate span using `playground:instructions.edited`, as the sheet renders it at `:244`.
  - The sheet's own source line uses it too.
- **Avatar section:**
  - rendered only when `hostReady`;
  - heading `composer.avatar` "Avatar";
  - shows `currentName`, or `composer.avatarNone` "No avatar";
  - note `composer.avatarDecoration` "Decoration only; doesn't change the conversation";
  - button `composer.avatarChange` "Change", which calls `useBuddyManagementStore.getState().show(serverChatId ? { scope_type: "conversation", scope_id: serverChatId } : null, null)`.
- **Behavior row:**
  - It shows `instructionsSourceLabel(summary, t)`, then the "(edited)" span when `summary.edited`, then "Edit in Instructions". It shows nothing while `summary` is `null`.
  - It keeps `data-testid="role-play-behavior"` and stays the row's only button, because `openInstructionsFromRolePlaySetup` returns focus to `[data-testid='role-play-behavior'] button`.
  - Task 9 adds the character argument.

- [ ] **Step 1: Write the failing tests:**
  - **"hides Avatar while the avatar host isn't ready":** with `hostReady: false`, no heading "Avatar" is shown.
  - **"opens Avatar settings over the sheet and keeps the draft":**
    - Set `hostReady: true` and `currentName: "Clockwork owl"`.
    - The sheet shows "Clockwork owl" and "Decoration only; doesn't change the conversation".
    - Edit the scene notes, then click "Change".
    - `show` is called with `{ scope_type: "conversation", scope_id: "chat-1" }` and `null`.
    - The dialog "Character & scene" is still open, with the edited notes.
  - **"names the behavior as the Instructions sheet does":**
    - With `systemPromptTemplateId` set to `PROMPT_TEMPLATES[0].id` and a typed prompt of `PROMPT_TEMPLATES[0].content + " Be terse."`, the row's text contains "Template · <title>" and "(edited)".
    - With only typed text, it reads "Typed".
    - With nothing and no default, it reads "None".
- [ ] **Step 2: Run them and watch them fail.**
  - Run: `bunx vitest run src/components/Option/Playground/__tests__/RolePlaySetupDrawer.test.tsx src/components/Option/Playground/__tests__/InstructionsSheet.test.tsx`
  - Expected: the three new cases FAIL; `InstructionsSheet` stays green.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run them and watch them pass** (same command). Expected: PASS.
- [ ] **Step 5: Commit** with `feat(chat): Avatar moves into Character & scene; Behavior reads like Instructions`.

### Task 8: One name for the sheet in Tools, the overflow and Modes; Avatar leaves Tools

**Files:**
- Modify: `ComposerToolbar.tsx:715-745`:
  - the label becomes `composer.characterScene`;
  - remove the `BuddyManagementButton` and its capture wrapper;
  - remove the `onRolePlayTriggerCapture` prop. Its only use is the Avatar wrapper, so also remove the line that passes it in `PlaygroundForm.tsx:7258`. `rolePlaySetupReturnFocusRef` stays; `openRolePlaySetup` uses it.
- Modify: `ComposerToolbarOverflow.tsx`:
  - the label at `:145`;
  - remove the narrow-screen Avatar item (`key="buddy-persona"`, `:97-116`), the overflow's own second Avatar home.
- Modify: `PlaygroundModeLauncher.tsx`: `onOpenActorSettings` becomes `onOpenCharacterScene`. Rename it in the five tests that pass it:
  - `PlaygroundModeLauncher.voice-availability.test.tsx`
  - `PlaygroundModeLauncher.compare-availability.test.tsx`
  - `ComposerToolbar.customize.test.tsx`
  - `composer-one-name-one-home.test.tsx`
  - `composer-toolbar-size-tokens.guard.test.tsx`
- Modify: the other user-facing "role-play setup" strings. Today most are code fallbacks only; each renamed key goes into both catalogs:
  - `PlaygroundForm.tsx:3319` and `usePromptTemplates.ts:658`, "Role-play setup applied.", become "Character & scene applied." and "Setup applied.";
  - `usePromptTemplates.ts:390`, "Role-play setup saved.", becomes "Setup saved.";
  - `RolePlaySetupDrawer.tsx:131`, "New role-play setup", becomes "New setup";
  - in `SavedRolePlaySetupsPanel.tsx:84-146`:
    - "Saved role-play setups" becomes "Saved setups";
    - "No saved role-play setups yet." becomes "No saved setups yet.";
    - "Saved role-play setup list" becomes "Saved setup list";
    - "{{name}} role-play setup" becomes "{{name}} setup";
  - `PlaygroundEmpty.tsx:115`, "Pick a character and keep role-play setup visible while you chat.", becomes "Pick a character and set the scene in Character & scene.".
  - the comment at `PlaygroundInstructions.tsx:31` says "Character & scene", because the name scan below reads comments too.
- Modify: `PlaygroundForm.tsx:5586-5596`: pass `openRolePlaySetup`.
- Modify: both en catalogs:
  - `composer.rolePlaySetup` is removed;
  - `composer.characterScene` is "Character & scene";
  - `composer.modeCharacter` is "Character & scene";
  - `composer.modeCharacterNotice` is "Character & scene opened.";
  - `characterChatSessions.resumeDetail` is "Recent character conversations stay separate from saved setups."
- Test:
  - `__tests__/composer-one-name-one-home.test.tsx`
  - `__tests__/ComposerToolbar.customize.test.tsx`
  - `__tests__/ComposerToolbar.role-play-mobile.test.tsx`
  - `__tests__/ComposerToolbar.test.tsx`

- [ ] **Step 1: Write the failing CC-08 cases:**
  - **"opens Character & scene from Modes"** replaces "keeps Character / Scene in Modes and announces it":
    - render `PlaygroundModeLauncher`;
    - click the button named /Character & scene/;
    - `onOpenCharacterScene` is called once.
  - **"keeps character, scene and avatar in one Character & scene home":**
    - `ComposerToolbar.tsx` source doesn't match `/BuddyManagementButton/`;
    - `playground.composer.characterScene` is "Character & scene";
    - no string in the English `playground.json` matches `/role-play setup/i`;
    - no non-test `.ts`/`.tsx` file under `components/Option/Playground` matches `/role-play setup/i`;
    - `ComposerToolbarOverflow.tsx` source doesn't contain `buddyManagement.entry`.
- [ ] **Step 2: Run them and watch them fail.**
  - Run: `bunx vitest run src/components/Option/Playground/__tests__/composer-one-name-one-home.test.tsx`
  - Expected: FAIL.
- [ ] **Step 3: Implement.** Then:
  - update the three ComposerToolbar tests' labels and remove their Avatar expectations;
  - update every test that asserts an old string. Find them with `grep -rln -i "role-play setup" src --include='*.test.ts' --include='*.test.tsx'`, and add any file it finds to Step 4's run.
- [ ] **Step 4: Run them and watch them pass.**
  - Run: `bunx vitest run src/components/Option/Playground/__tests__/composer-one-name-one-home.test.tsx src/components/Option/Playground/__tests__/ComposerToolbar.customize.test.tsx src/components/Option/Playground/__tests__/ComposerToolbar.role-play-mobile.test.tsx src/components/Option/Playground/__tests__/ComposerToolbar.test.tsx src/components/Option/Playground/__tests__/PlaygroundModeLauncher.voice-availability.test.tsx src/components/Option/Playground/__tests__/PlaygroundModeLauncher.compare-availability.test.tsx src/components/Option/Playground/__tests__/composer-toolbar-size-tokens.guard.test.tsx src/components/Option/Playground/__tests__/saved-role-play-setups.test.ts`
  - Expected: PASS.
- [ ] **Step 5: Commit** with `feat(chat): Character & scene is one name; Avatar leaves Tools`.

### Task 9: Instructions and Behavior tell the truth about a character

**Files:**
- Modify:
  - `instructions-state.ts` (`resolveInstructionsSave`)
  - `InstructionsSheet.tsx`
  - `PlaygroundInstructions.tsx`
  - `RolePlaySetupDrawer.tsx` (the Behavior row)
  - `PlaygroundForm.tsx`, where `<PlaygroundInstructions>` and `<LazyRolePlaySetupDrawer>` are mounted
  - both en catalogs
  - `Docs/Design/2026-12-11-chat-composer-tools-rows-design.md:136`: replace "In saved character chats the sheet notes "Sent after Ada's character prompt"." with "In saved character chats the instructions replace the character's own prompt, and the sheet says so (Stage 3, plan call 10)."
- Test:
  - `__tests__/instructions-state.test.ts`
  - `__tests__/InstructionsSheet.test.tsx`
  - `__tests__/RolePlaySetupDrawer.test.tsx`
  - `__tests__/PlaygroundForm.role-play-starter.integration.test.tsx`

**Interfaces:**
- **One value, computed once.** `PlaygroundForm` computes `instructionsCharacter: { name: string; saved: boolean } | null`:
  - `{ name: activeAssistantSelection?.name ?? selectedCharacter?.name ?? "", saved: true }` when `effectiveAssistantState?.mode === "tracked_character"`;
  - `saved: false` when the mode is `"overlay"`;
  - otherwise `null`.
  It is passed as `character` to `PlaygroundInstructions`, which forwards it to `InstructionsSheet` as `characterNote`, and as `instructionsCharacter` to the drawer.
- **`instructionsSourceLabel(summary, t, character?)`** gains the optional third argument. When `character?.saved` and `summary.kind` is `"default"` or `"none"`, it returns `instructions.characterOwnPrompt`: "{{name}}'s own prompt". The Behavior row passes `instructionsCharacter`.
- **`resolveInstructionsSave(draft, library, options?: { savedCharacterChat?: boolean })`.** When `savedCharacterChat` is set and the draft is a library prompt, it returns `{ selectedSystemPrompt: null, systemPrompt: draft.text, systemPromptTemplateId: null }`. The sheet passes `characterNote?.saved`.
- **The sheet:**
  - **Saved:**
    - The note is `instructions.characterReplaces`: "In a saved character chat, these instructions replace {{name}}'s own prompt. Leave the box empty to keep it."
    - The "Also sent first" line is not rendered.
    - When the draft's source is a saved prompt, it adds `instructions.savedPromptAsTyped`: "A saved character chat can't send a saved prompt, so Save keeps its text as typed instructions."
  - **Not saved:** the note is `instructions.characterAfter`: "{{name}}'s prompt is sent after these instructions."

- [ ] **Step 1: Write the failing tests:**
  - **`instructions-state.test.ts`, "keeps a saved prompt as typed text in a saved character chat":** for a library draft with `{ savedCharacterChat: true }`, the result is `selectedSystemPrompt: null` and `systemPrompt` set to the draft text. Without the option the result is unchanged.
  - **"says a saved character chat's prompt is replaced":** with `characterNote = { name: "Ada", saved: true }` and `defaultText: "Be kind."`:
    - the note text is shown;
    - "Also sent first" is absent.
  - **"says the character's own prompt is sent when nothing is typed":** with the same props and an empty box, the source line reads "Ada's own prompt".
  - **"saves a saved prompt as typed text in a saved character chat":**
    - Pick a saved prompt in the sheet. The `savedPromptAsTyped` line is shown.
    - Save writes `selectedSystemPrompt: null` and the prompt's text as `systemPrompt`.
  - **"says the character's prompt follows in other chats":** `{ name: "Ada", saved: false }` shows "Ada's prompt is sent after these instructions."
  - **"says nothing about a character when there is none":** neither note is shown.
  - **`RolePlaySetupDrawer.test.tsx`, "names the character's own prompt in a saved character chat":** with `instructionsCharacter = { name: "Mira", saved: true }` and nothing typed, the Behavior row reads "Mira's own prompt".
  - **Integration, "tells Instructions when a saved character chat replaces the character's prompt":** with a tracked character fixture, open Instructions, and the replace note names the character.
- [ ] **Step 2: Run them and watch them fail.**
  - Run: `bunx vitest run src/components/Option/Playground/__tests__/instructions-state.test.ts src/components/Option/Playground/__tests__/InstructionsSheet.test.tsx src/components/Option/Playground/__tests__/RolePlaySetupDrawer.test.tsx src/components/Option/Playground/__tests__/PlaygroundForm.role-play-starter.integration.test.tsx -t "character"`
  - Expected: the new cases FAIL.
- [ ] **Step 3: Implement,** and correct the spec line.
- [ ] **Step 4: Run them and watch them pass** (same command, without `-t`). Expected: PASS.
- [ ] **Step 5: Commit** with `feat(chat): Instructions and Behavior say what a character chat really sends`.

### Task 10: Remove the dead System prompts window and enhanced toolbar

**Files:**
- Delete: `PlaygroundEnhancedToolbar.tsx`
- Modify:
  - `playground-features.ts`: drop its re-exports;
  - `SystemPromptTemplates.tsx`: remove `SystemPromptTemplatesModal` and `SystemPromptTemplatesButton`, and keep `PROMPT_TEMPLATES` and its types;
  - `hooks/usePromptTemplates.ts`: remove `handleTemplateSelect` and its return field.
- Delete: `__tests__/SystemPromptTemplates.test.tsx`. Its only describe is the modal.
- Modify: drop the stale `SystemPromptTemplatesModal` and `SystemPromptTemplatesButton` keys from the `vi.mock` factories in these tests:
  - `ComposerToolbar.test.tsx`
  - `ComposerToolbar.customize.test.tsx`
  - `ComposerToolbar.role-play-mobile.test.tsx`
  - `RolePlaySetupDrawer.identity.test.tsx`
  - `RolePlaySetupDrawer.scene-ownership.test.tsx`
  - `PlaygroundForm.role-play-starter.integration.test.tsx`

- [ ] **Step 1: Confirm nothing references them.**
  - Run: `grep -rn "PlaygroundEnhancedToolbar\|SystemPromptTemplatesModal\|SystemPromptTemplatesButton\|handleTemplateSelect" apps/packages/ui/src --include='*.ts' --include='*.tsx' | grep -v "WritingPlayground"`
  - Expected: only the definitions, the re-exports and the test mocks listed above.
- [ ] **Step 2: Delete them.**
- [ ] **Step 3: Check the deletion.**
  - Run the grep again. Expected: no output.
  - Run `tsc --noEmit`, from `apps/packages/ui` with an 8 GB heap. Expected: no error that isn't also at `10dbfd7f16`.
- [ ] **Step 4: Run the touched test files.**
  - Run: `bunx vitest run src/components/Option/Playground/__tests__/ComposerToolbar.test.tsx src/components/Option/Playground/__tests__/ComposerToolbar.customize.test.tsx src/components/Option/Playground/__tests__/ComposerToolbar.role-play-mobile.test.tsx src/components/Option/Playground/__tests__/InstructionsSheet.test.tsx`
  - Expected: PASS.
- [ ] **Step 5: Commit** with `chore(chat): remove the unmounted System prompts window and enhanced toolbar`.

### Task 11: Close the stage

**Files:**
- Modify these e2e specs:
  - `apps/tldw-frontend/e2e/workflows/journeys/character-chat-phase6.spec.ts:36-70`
  - `apps/tldw-frontend/e2e/workflows/chat-cockpit.real-server.spec.ts:3682-3700`
  - `apps/tldw-frontend/e2e/workflows/journeys/character-chat-phase7-readiness.spec.ts` and `apps/tldw-frontend/e2e/smoke/composer-calm.spec.ts`, which the spec's Constraints name, if the grep finds hits there
- Modify any other spec that the step 1 grep finds.

- [ ] **Step 1: Find the e2e specs that use the old names.**
  - Run: `grep -rn "Role-play setup\|Character / Scene\|Clear identity\|Saved role-play setups\|composer.*Avatar" apps/tldw-frontend/e2e`
  - Update each hit to the new names and dialog. The `composer-role-play-setup` test id stays.
  - Playwright can't run locally, so record a ruling that the specs were read but not run.
- [ ] **Step 2: Run the wide suite against the base, then compare the failures.**
  - Run Option/Playground, Option/Prompt, Common, models, hooks, Layouts, Sidepanel and tutorials at `10dbfd7f16` and on the branch.
  - Expected: no test fails on the branch that doesn't also fail at the base.
- [ ] **Step 3: Run the other checks.**
  - **tsc** (8 GB heap): no new errors.
  - **ESLint:** clean on every changed `.ts`/`.tsx`.
  - **Copy check:** exits 0.
- [ ] **Step 4: Push and open the PR.**
  - Push `feat/chat-composer-tools-character`.
  - Open a PR to `dev` titled "feat(chat): Character & scene sheet (stage 3)".
  - The body says it lands after #4729, links the spec and this plan, and lists "Calls made".
  - Do not arm it.
