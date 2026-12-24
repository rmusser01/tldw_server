# Chat composer Tools: rows that show value and lifetime

Date: 2026-12-11. Status: all four stages built (Stage 4 on `feat/chat-composer-tools-stage4`); more iteration is expected after it ships.

Mockups: `assets/chat-composer-tools-rows/` (`mockup.html` is the source; the PNGs are its renders, and `0-today.png` is the panel as it ships today).

## Why

A behaviour review of every option in the /chat Tools panel (see `chat-composer-calm.md`, "Tools panel review follow-up") found five problems that labels and colours cannot fix:

1. **Lifetimes are invisible and inconsistent.** Interactive response lasts one message, Compare lasts the chat, Web search survives New chat but resets when a saved chat opens, MCP tool choice survives chat switches but not a reload, Generation style resets on New chat, the system prompt follows the model into new chats, and Formatting guide stays on in every chat for good. Nothing says which.
2. **Five controls write the system prompt and overwrite each other**: the Prompt picker, System prompts, Chat settings' "Model default system prompt", Role-play setup's Behavior and the persona overlay. Typed text silently outranks a library prompt, a library prompt is shown as "Custom", and the System prompts box is empty while a library prompt is in use.
3. **Names don't match behaviour.** `/search` and the palette's "Toggle Search & Context" switch answer mode instead of opening the panel of that name; "MCP None" reads as "no server" but is the tool choice; "Tools" names four things; the scene has five entry points under three names.
4. **Chips go to the wrong place.** The Preset and Compare chips open Chat settings, the Web search chip opens Search & Context, two chips have no way to turn their option off, and the Prompt and Character chips can never appear.
5. **Silent failures.** A failed web search is swallowed; Avatar does nothing offline; Interactive response falls back to plain text unannounced; saved per-model settings silently beat Generation style.

## Goals

- Every control in Tools shows its current value without being opened.
- Every control in Tools has one of two stated lifetimes: **This chat** or **Next message only**. Anything longer is a default for new chats and lives in Settings.
- One name and one home per feature. CC-08 (`composer-one-name-one-home.test.tsx`) still holds; the homes it records change.
- Nothing fails silently: web search, avatar and interactive response say when they didn't happen.
- Fix the bugs listed below.

## Non-goals

- Final visual polish. This is a stepping stone.
- Backend changes. In particular, "is a web search provider configured" needs a new capability field and is deferred; Web search keeps using `hasWebSearch`.
- Redesigning the cockpit rail or the nextgen composer; they only get the copy fixes below so they don't contradict the panel.
- The extension side panel. Shared components must keep working there unchanged.

## Anti-goals

- Losing typed instructions, saved prompts or settings while moving controls.
- Two controls for one setting.
- A row whose value is wrong, such as Style showing "Balanced" while saved model settings send another temperature.

## Approaches considered

1. **Rows inside the existing inline panel (chosen).** It keeps the Tools button, the expand and collapse behaviour, the `composer-options-panel` region and its tests, and changes what is inside. It gives room for a value line under every label.
2. **A popover settings sheet anchored to the Tools button.** It pushes the transcript around less, but loses the inline panel's mobile behaviour and tests, and a popover cannot host the nested sheets (Instructions, Character) cleanly. Rejected for now.
3. **Keep the three columns and only rename and move buttons.** This is what the quick-wins PR (#4560) did. It cannot show values or lifetimes. Rejected.

## Decisions

### Lifetimes

| Lifetime | Controls | Storage |
|---|---|---|
| Next message only (off after a successful send) | Interactive response; inserting a saved prompt; Improve | In memory, as Interactive response does today |
| This chat | Sources, Web search, Instructions, Character & scene, Style, Model tools, Compare | With the conversation, following Compare's per-history pattern (`hooks/chat/useCompareMode.ts`). A new, unsaved chat holds them in session state and keeps them when it is saved |
| Default for new chats | Markdown formatting guide; web search on by default; simple search mode | Settings |

Changes from today:
- Web search moves from the browser-session store to per chat. It stops resetting when a saved chat opens, and New chat starts from the Settings default.
- MCP tool choice moves from in memory to per chat.
- Whether the Search & Context panel is open stops being stored (`PlaygroundForm.tsx` `playgroundKnowledgeSearchOpen`: `useStorage` becomes `useState`).

### Tools panel (mockup 1)

Two groups with their lifetime stated in the header: **This chat** ("Saved with this conversation") and **Next message only** ("Turns off after you send"). Each row has an icon, a name, a value line and one control.

| Row | Value line | Control | Action |
|---|---|---|---|
| Sources | "2 files pinned", "3 tabs", "Nothing pinned"; adds "· answers only from sources" when that switch is on | chevron | Opens the Search & Context panel |
| Web search | "Searches the web before each answer" or "Off" | switch | Disabled while "Answer only from my sources" is on, with that reason |
| Instructions | The source of the prompt in use: "Template: Research assistant (edited)", "Library: X", "Typed", "Default" | chevron | Opens the Instructions sheet |
| Character | "Ada Lovelace · scene on" or "None" | chevron | Opens the Character & scene sheet |
| Style | The values actually sent: "Temperature 0.7 · top-p 0.9". When they match no preset, no segment is selected and the line reads "Model default · temperature 0.7 · top-p 1" | Creative / Balanced / Precise | Inline. No window |
| Model tools | "12 MCP tools available", or the reason it is unavailable | Off / Auto / Always menu | Same request values (`none` / `auto` / `required`); the tool count loads when the menu opens |
| Interactive response | "Answer with an interactive view (OpenUI)" | switch | Disabled with the reason in saved role-play chats |

Footer links: **Advanced model settings** (the existing `CurrentChatModelSettings`, renamed) and **Defaults for new chats** (Settings › Chat).

Removed from the panel:
- **Modes** is deleted. Compare moves to the model picker and Scene to the Character sheet; Alt+Shift+C still toggles Compare.
- **Prompt** and **System prompts** become the Instructions sheet. The fill-in-the-message half of Prompt moves to the paperclip menu.
- **Avatar** and **Role-play setup** become the Character & scene sheet.
- The **Generation style** window and the pro-mode **ParameterPresets** duplicate become the inline Style row. "Custom" is dropped as a choice and shown only as a value ("Custom: temperature 0.4").
- **Formatting guide** becomes the Settings default "Ask models to format answers in Markdown", on the same storage key so existing users keep their choice. It is skipped in saved character chats instead of blocking Send.
- **Compare** becomes "Compare with another model…" in the model picker, still behind `ff_compareMode`.
- **Readouts** go. The token meter keeps tokens and context, and cost moves into its tooltip in pro mode.
- **Improve** moves to the bottom bar next to Send, shown only when the draft has text.

### Status chips

Every chip's body opens Tools with its row focused (Compare opens the model picker).
- **Option chips have an × that turns the option off:** Web search, Interactive response, Model tools, Compare, and Style (× returns to the model default). Style shows only after the user picks a preset.
- **Content chips have no × that deletes anything:** Sources and Instructions open their row; unpinning and editing happen there. Character keeps today's ×, which only clears the selection. Today's prompt chip × clears every kind of prompt, which breaks the "no lost instructions" anti-goal, so it goes.
- **Warning and status chips stay as they are:** budget, truncation, JSON mode, compatibility and session status.
- **Removed:** the Knowledge "Open" chip, the text summary line above the panel (MCP, Formatting guide, Interactive response), and the unreachable Prompt and Character chips (`usePlaygroundContextItems.ts`, gated on `!hasRolePlayState`). The role-play Behavior and Scene chips fold into the Instructions and Character chips.

### Instructions sheet (mockup 2)

- One text box holding the prompt actually sent. Above it, the source and a "Revert to template" or "Revert to library prompt" link when edited.
- "Also sent: Markdown formatting guide · change in Settings" when that default is on.
- Tabs: **Templates** (the 16 built-ins from `SystemPromptTemplates.tsx`) and **My library** (system-type saved prompts). Search covers both. "Use" is always visible, and the one in use shows "In use".
- Footer: **Improve instructions** (the existing `target: "system"` prompt assist), Cancel, Save.
- Replaces the System prompts window, the system half of the Prompt picker, Chat settings' "Model default system prompt" field (now a link here) and Role-play setup's Behavior list (now a link here).

### Moved out of the panel (mockup 3)

- Paperclip menu: **Insert saved prompt…** (also `/prompt`). It fills the draft using today's Overwrite / Append review and never touches instructions.
- Model picker: **Compare with another model…**.
- Every answer produced with web search on ends with "Searched the web · N results · Show sources", or "Web search failed, answered without it · Retry with search".

### Character & scene sheet (mockup 4)

Sections, applied together, with Saved setups in the footer:
- **Character:** the existing picker with a **No character** entry first. Rows that would start a new chat say "Starts a new chat", with the note "Switching character starts a new chat. This one stays in History, and your draft comes with you."
- **Scene:** the on/off switch and scene notes (the Scene Director data). The advanced Scene Director stays reachable from this section.
- **Avatar:** the current avatar, "Decoration only; doesn't change the conversation", and Change. Hidden when offline or in demo mode.
- **Behavior:** the instructions source and "Edit in Instructions". No second copy of the templates.
- Style is not repeated; it is the inline row in Tools.

### Bugs fixed first

1. A fill-in-the-message prompt wipes the instructions. `PromptSelect.tsx` calls `setSelectedSystemPrompt(undefined)` for a non-system prompt; the store starts at `null`, so the guard in `PlaygroundForm.tsx` `setSelectedSystemPromptForComposer` passes and clears `systemPrompt` and `systemPromptTemplateId`.
2. Saved per-model settings beat the chosen Style. `models/index.ts` sends `modelSettings?.temperature || temperature` (likewise topK, topP, numCtx, numGpu). The saved value wins, and because of `||` a saved 0 is ignored.
3. A failed web search is swallowed (`normalChatMode.ts`, `console.error`).
4. A library system prompt is labelled "Custom" (`role-play-state.ts`).
5. The cockpit says web search is "Selected for the next message" (`Playground.tsx`).
6. The command palette advertises Alt+W for web search, which is not bound on /chat (`Layout.tsx`).

## Constraints

- CC-08 encodes today's homes, for example "keeps Character / Scene in Modes" and "keeps web search settings in More tools". Each stage rewrites the CC-08 cases for the homes it moves, in the same PR.
- Copy goes through the i18next catalog (`assets/locale/en`) and the extension catalog (`public/_locales/en`), and passes `scripts/check-chat-notes-copy.mjs`.
- Playwright specs refer to today's labels: `e2e/smoke/composer-calm.spec.ts`, `e2e/workflows/chat-cockpit.real-server.spec.ts` and `e2e/workflows/journeys/character-chat-phase7-readiness.spec.ts`.
- `dev` lands through the merge queue. One PR per stage.

## Resolved during the builder review

1. **Which values are sent.** Order becomes: this chat's value, then saved per-model settings (`modelSettings:<id>`), then device defaults, then built-in defaults, all with `??`. Saved per-model settings act as the starting point, not an override, so the "override" value line is not needed. In saved character chats the Style row writes the chat's existing generation override (`chatGenerationOverride`), so it stays one setting.
2. **A new chat's Style.** No preset is applied. Users who never touch Style send exactly what they send today; the row shows "Model default" and no chip.
3. **Instructions are per chat.** A new chat starts from the existing default prompt (`systemPromptForNonRagOption`), shown as "Default" and edited under Defaults for new chats. Save in the sheet writes only to this chat. Today's typed prompt lives in an in-memory, per-model store, so nothing saved is lost. Other Advanced fields keep their current scopes, which that window already labels. In saved character chats the instructions replace the character's own prompt, and the sheet says so (Stage 3, plan call 10).
4. **Stage order.** The sheets ship before the panel rows. Each sheet replaces today's window behind today's button, so nothing is half-moved between PRs, and CC-08 and the Playwright specs change once per home.
5. **Chips.** See "Status chips".
6. **Web search note.** The result count comes from each message's stored sources, so it survives a reload. The failure flag is stored with the message locally; server-synced copies don't carry it.

## Stages

1. Bugs 1 to 6. Shipped in PR #4636.
2. Instructions sheet and Insert saved prompt. The sheet replaces the System prompts window, and the Prompt picker leaves the panel. Shipped in PR #4729.
3. Character & scene sheet. It replaces the Role-play setup drawer, and Avatar moves into it. Shipped in PR #4821.
4. Panel rows, lifetimes, chips, Modes removal, inline Style, and the remaining moves. Built on `feat/chat-composer-tools-stage4`, together with Stage 3's ten deferred review findings. Plan: `plans/2026-12-11-chat-composer-tools-rows-stage-4.md`.

### Stage 4 as built: where it differs from this document

The plan's "Calls made for this stage" (calls 1 to 19) settle what this document left open. The ones that change or sharpen a decision above:

- **Per-chat values** (calls 1 to 5). Web search, Model tools and Style are kept per chat in a local `chatToolStates` table, keyed like Compare's. They don't sync, so another device opens that chat with defaults. Chats saved before Stage 4 open with web search off, Model tools Off and Style at the model default.
- **Style** (call 6). A segment shows as selected only when this chat's values match a preset. Saved character chats write the chat's generation override, and read "Character default" while it is off.
- **Sources** (call 7). "Answer only from my sources" is the existing answer mode (`chatMode === "rag"`). While it is on, Web search can't be turned on and its chip hides.
- **Blocked options** (call 8). An option that Send would refuse in this chat is disabled where it is turned on, with the reason. One that is already on can always be turned off.
- **Moves** (calls 9 to 12, 18). The token meter sits in the bottom bar. Markdown formatting and Default instructions join Settings › Chat, which gets a Default instructions editor. Compare starts from the model picker's footer. /chat titles the Advanced window "Advanced model settings"; the side panel keeps its title.
- **Answer notes and Retry with search** (calls 13 and 14). Retry asks the question again as a new message with web search on (the user chose this on 2026-12-12). While web search is on, Regenerate is disabled and says why. The notes show only in /chat.
- **Copy** (call 15 and the repo's copy check). The tool choices read Off, Auto and Always. Labels can't say "MCP", so the Model tools line reads "12 tools available" and the chip reads "Model tools · Auto".
- **Model tools menu.** It keeps the old popover's "Tool run: …" line (pending approval, running, done), so /chat still says when a tool call waits for approval.
- **Unchanged storage** (call 17). Sources, Character & scene and Compare keep their current storage.

## Left to the builder

Component boundaries, focus management when a chip opens a row, how per-chat values carry over when an unsaved chat is first saved, and the single-column layout below the `md` breakpoint.

## Calls made without explicit sign-off

- Compare moves to the model picker, Formatting guide to Settings, and Avatar into the Character sheet.
- "Custom" is no longer a choice, and the Generation style window is deleted.
- Everything under "Resolved during the builder review".
