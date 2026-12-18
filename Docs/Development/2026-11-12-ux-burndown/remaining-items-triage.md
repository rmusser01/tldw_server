# /notes and /chat burn-down: remaining items (triage, 2026-12-11)

Tracking issue #3101. Code checked read-only in `.worktrees/bd8-lane-c`, detached at dev `7afe0a73fc` (it contains #4529, Wave 10's backend, merged as `3f285a9087`). Wave 12 (#3182, Sync v2 outbox) is out of scope; overlaps with its area are flagged.

**Paths:** `UI/` = `apps/packages/ui/src/`, `N/` = `UI/components/Notes/`, `BE/` = `tldw_Server_API/app/`.

**Tests run (single files only):**
- `UI/components/Review/__tests__/ViewMediaPage.permalink.test.tsx`, Node 20.19.5: 1 failed, 34 passed. The failure is #4271's test.
- `UI/components/Common/Playground/__tests__/MessageActionsBar.real-popover.test.tsx`, Node 20.19.5: 10 of 10 passed when run alone.
- The worktree's `node_modules` dates from 11-23. The only dependency change since then is katex 0.16 → 0.19 (`bebcac72d1`), which these tests don't use.

**GitHub API calls:** 17 in total: 7 issue views, 5 `pr diff --name-only`, the #4240 file list (3 pages, because its diff is too large for `pr diff`), 1 GraphQL metadata call, and 1 page of #4240 patches.

## Counts (unique items; duplicates counted once)

| Status | Count |
|---|---|
| Open | 40 |
| Partly fixed | 7 |
| Fixed | 4 |
| No action (accepted, by design, out of scope, not reproduced or unverified) | 7 |
| **Total** | **58** |

Duplicates:
- The Wave 5 "backlink resolving state" item is XP-14 in 10D.
- The Wave 7 graph recency item is #3558.
- The Wave 8 #3608–#3610 items are the issues of the same numbers.
- The Wave 9 unread-count and permalink items are #4270 and #4271.
- Wave 10's "frontend lanes" item is the 10C–10E entries.
- Wave 10's "conversations.pinned_at unused" item is XP-18 in Wave 11.

---

## The five #3132 drafts (all draft, base `dev`)

| PR | Title | Size | Files that matter here |
|---|---|---|---|
| #4446 | Announce Notes and Chat toast outcomes | +334/−75, 20 files | `Common/Playground/Message.tsx`, `saved-answer-note-toast.tsx`, `N/NotesEditorHeader.tsx`, `N/NotesEditorPane.tsx`, `N/NotesManagerPage.tsx`, `N/NotesSaveStatus.tsx`, `N/hooks/useNotesEditorState.tsx`, `N/notes-restore-toast.tsx`, `Common/InlineUndo/useInlineUndo.ts`, `a11y/LiveAnnouncer.tsx`, `hooks/useAnnounce.ts`, `hooks/useAntdMessage.ts` |
| #4444 | Shared action menus in Notes and side-panel Chat | +147/−42, 5 files | `N/NotesEditorHeader.tsx` and its `stage2.touch-layout` test, `Sidepanel/Chat/ConversationMenuButton.tsx` |
| #4240 | Improve Notes and Chat request recovery | **+9869/−2952, 205 files** | See below |
| #4332 | Keyboard navigation in the side-panel transcript | +314/−12, 9 files | `Common/Playground/Message.tsx`, `PlaygroundUserMessage.tsx`, `Sidepanel/Chat/body.tsx`, `routes/sidepanel-chat.tsx` |
| #4202 | Actionable side-panel history errors | +92/−17, 3 files | `routes/sidepanel-chat.tsx` and its open-server-chat-tabs test |

**#4240** touches most of Notes and Chat.

Notes files:
- `NotesManagerPage.tsx`: 31 hunks across the whole file, including the move-to-Trash and purge region around lines 1471–1560.
- `useNotesListManagement.tsx`: 12 hunks at lines 520–950, the list and Trash queries.
- `useNotesEditorState.tsx`: 8 hunks.
- `NotesCollectionControls.tsx`.
- `useNotesKeywords.tsx`, `useNotesExport.tsx`, `useNotesImport.tsx`, `useNotesWikilinkRename.tsx`.

Chat send path:
- `native-history-character-send.ts`, `native-character-preflight.ts`, `native-history-continue.ts`, `roleplay-resume-send.ts`.
- `useChatActions.ts`, `useMessage.tsx`, `useServerChatLoader.ts`.
- `useComposerText.ts`, `PlaygroundForm.tsx`, `usePlaygroundPersistence.tsx`, `usePlaygroundSubmit.ts`.

Side panel and chat list:
- `Sidepanel/Chat/Sidebar.tsx` (+186/−131), `form.tsx`, `SidepanelHeaderSimple.tsx`.
- Folder and tag pickers, `ConversationContextMenu` and `ConversationContextPopover`.
- `ServerChatList.tsx`: 37 hunks.
- `Layouts/Header.tsx`, `routes/sidepanel-chat.tsx`.

Export and undo:
- `chat-transcript-export.ts`, `utils/chat-transcript.ts`, `utils/conversation-export.ts`, `chat-export-action.ts`.
- `useUndoNotification.tsx` and its Flashcards, Watchlists, Items and ReadingList callers.

Palette, locales and the rest:
- `command-palette-content.ts`.
- All four English locale namespaces, in both `assets/locale/en` and `public/_locales/en`.
- The OpenAPI fingerprint and `BE/api/v1/endpoints/notes.py` (+4).

#4240 changes some files only lightly; I read the patches:
- `NotesSidebar.tsx` (+14/−6): only moodboard error props at lines 98, 281, 458, 1266 and 1283.
- `NotesEditorHeader.tsx` (+17): one Organize menu item.
- `NotesEditorPane.tsx` (+3): one prop.
- `CommandPalette.tsx` (+3/−4): the failure line near 983.
- `Message.tsx` (+12/−6): save-failure copy.

Which drafts block what:
- **Notes lanes:** #4240, #4446 and #4444.
- **Side-panel chat lanes** (`sidepanel-chat.tsx`, `body.tsx`): #4332, #4202 and #4240.
- **AX-11 and the chat side of G08** (`Message.tsx`): #4446, #4332 and #4240.

## Wave 12's area

Wave 12 covers:
- ChaChaNotes: `BE/core/DB_Management/ChaChaNotes_DB.py` and `chacha/*`, including the migrations, `message_store.py`, `conversation_store.py` and `note_store.py`.
- Sync v2: `BE/core/Sync/v2/*`.
- Chat message persistence in `/chat/completions`: `chat.py`, `chat_service.py` and `history_selection.py`.

Any backend item below that touches these is flagged. Every backend lane also regenerates the OpenAPI fingerprint. That conflicts with Wave 12 when the queue rebases, and since #3722 the queue falls back to a merge update.

---

## 1. Follow-ups from Wave 5

### W5-1 Full-page pending-bubble Stop: **FIXED**
`UI/components/Option/Playground/PlaygroundChat.tsx:248-251`: "the reply bubble a request is filling offers Stop before streaming starts", using `useExplicitStopFocus`. The test is `PlaygroundChat.pending-stop.test.tsx`.

### W5-2 Note backlinks have no "resolving" state: **PARTLY FIXED** (the same item as 10D XP-14, counted there)

### W5-3 Chatbooks import detects conflicts by title: **OPEN**
- **Evidence:** `BE/core/Chatbooks/chatbook_service.py:6831-6889` (`_resolve_conversation_import_conflict`). A canonical-id match is checked only when the id exists locally and the manifest version supports it (`:7109`). Otherwise `_get_conversation_by_name(conv_name)` (`:6883`) decides. A server-titled chat or a voice fallback title from another device is then skipped or renamed as a "conflict".
- **Layer and size:** backend, S–M. Files: `chatbook_service.py` and the `tests/Chatbooks/` import tests.
- **Drafts:** none.
- **Wave 12:** low to medium. It uses the conversation and message stores, and Wave 12 may change message persistence APIs.
- **Decision:** Q4.
- **Verify:** pytest `tldw_Server_API/tests/Chatbooks/test_chatbook_import_selection.py` plus a new case: same title, different id, both imported.

### W5-4 Advance a note's semantic record without re-embedding when only its version moved: **OPEN**
- **Evidence:**
  - `BE/core/DB_Management/chacha/note_store.py:2715-2722`: `bump_note_version` always calls `_mark_note_semantic_dirty`.
  - `chacha/note_semantic_store.py:2824` onwards (`record_note_dirty`) always sets `state='pending'`, `dirty_generation+1`, and queues work, even when the fingerprint is unchanged.
- **Layer and size:** backend, S–M. Files: `note_store.py` and `note_semantic_store.py`, with tests in `tests/Notes/` and `tests/ChaChaNotesDB/`.
- **Drafts:** none.
- **Wave 12:** medium. Same package (`chacha/`), different files from the chat outbox. Confirm that Wave 12 doesn't edit `note_store.py`.
- **Decision:** none.
- **Verify:** pytest on SQLite and Postgres, using the pgserver recipe from memory.

### W5-5 `update_note` metadata-only bumps don't mark the note semantic-dirty: **OPEN**
- **Evidence:** `note_store.py:2551-2554, 2631-2647`. `content_changed` covers only content and title, so a version bump that changes neither leaves the semantic record at the old version.
- **Fix:** pair this with W5-4 as one helper that "advances `content_version` and keeps vectors when the fingerprint is equal".
- **Layer, size, overlap and verification:** the same as W5-4.

### W5-6 The keyword link and unlink endpoints don't bump the version: **OPEN**
- **Evidence:**
  - `BE/api/v1/endpoints/notes.py:9041` (`db.link_note_to_keyword`) and `:9105` (`unlink_note_from_keyword`) don't advance the version.
  - Tag edits through PATCH do (#3157, `bump_note_version` at `notes.py:2064`).
  - Neither route accepts `expected-version`.
- **Layer and size:** backend, S. Files: `notes.py`, plus a `tests/Notes/test_note_relink_version_backends.py` case.
- **Drafts:** #4240 adds 4 lines to `notes.py`, in a different place. That's slight.
- **Wave 12:** low. It calls `note_store.bump_note_version`.
- **Decision:** none. The default is to bump from the current version when the link set actually changes, with no precondition, as Wave 5 decided for tag edits.
- **Verify:** pytest.

### W5-7 Light status text on /15 and /20 tints is below 4.5:1: **OPEN**
- **Evidence:**
  - The derivation targets only the 10% tint: `UI/themes/text-on-tint.ts:5` (`TEXT_TINT_ALPHA = 0.1`), with its comment at `:20-31`.
  - The guard test checks only `/10`: `UI/themes/__tests__/text-on-tint-contrast.test.ts:42-77`.
  - About 66 class strings pair `text-<kind>` with `bg-<kind>/15` or `/20`. There are 58 `bg-(success|warn|danger|info)/(15|20)` uses in `.tsx` files.
- **Layer and size:** frontend, S. Files: `text-on-tint.ts`, its test, `assets/tailwind-shared.css:92-94` (the stylesheet defaults are checked against the derivation) and possibly `themes/presets.ts`.
- **Drafts:** none.
- **Wave 12:** none.
- **Decision:** Q3.
- **Verify:** the Vitest contrast test, which can be extended to /15 and /20. Visual sign-off with screenshots of light status chips is **manual**.

### W5-8 The light `text-primary` shade is darker than the primary fills: **OPEN (manual sign-off only)**
- No code change is pending.
- **Verify:** **manual.** Take light-theme screenshots of the primary links and text beside primary buttons on /chat, /notes and the side panel for the owner. This can be done on this laptop with Playwright or Chrome against `next dev`. Do it together with W5-7.

### W5-9 The side panel's Ctrl+E and the full page's Mod+E share a help label: **PARTLY FIXED**
- **Fixed:** the help sheet is split by scope. `UI/components/Common/PageHelpModal.tsx:344-384` shows "Toggle chat with current page" in the side panel and "Switch model, Mod+E" on the full page.
- **Open:** the global palette's "Toggle Search & Context" still advertises `configuredShortcuts.toggleChatMode`, which is Ctrl+E (`UI/components/Common/CommandPalette.tsx:572`; the default is in `hooks/keyboard/useShortcutConfig.ts:43-46`). On the full page Ctrl+E is Switch model, and `useChatModeShortcuts` is mounted only in the side panel (`routes/sidepanel-chat.tsx:1323`).
- **Fix:** show the shortcut only when `isSidepanel`.
- **Layer and size:** frontend, S. File: `CommandPalette.tsx`.
- **Drafts:** #4240 touches `CommandPalette.tsx` only near line 983, so build now and let #4240 rebase.
- **Wave 12:** none.
- **Verify:** Vitest (the palette tests).

## 2. Follow-ups from Wave 6

### W6-1 AX-11: keep the per-message chrome out of the announced text: **OPEN**
- **Evidence:**
  - The full page's log is `role: "log"` on the timeline (`UI/components/Option/Playground/VirtualChatTimeline.tsx:136`).
  - Each message article still contains the name, time and `MessageActionsBar` (`Common/Playground/Message.tsx:3311`). Only icons are `aria-hidden`.
  - The side panel's log is at `Sidepanel/Chat/body.tsx:495`.
- **Layer and size:** frontend, M. Files: `Message.tsx`, `VirtualChatTimeline.tsx`, `body.tsx`, `PlaygroundUserMessage.tsx`.
- **Drafts:** **high.** #4332 (`Message.tsx`, `body.tsx`, `PlaygroundUserMessage.tsx`), #4446 (`Message.tsx`) and #4240 (`Message.tsx`). Blocked.
- **Wave 12:** none.
- **Decision:** none. Wave 6 tried `aria-hidden` and reverted it because it duplicated the reply text. The approach needs a design spike: for example, put `aria-describedby` chrome outside the log, or use an `aria-label` on the article.
- **Verify:** Vitest DOM assertions, plus **manual** screen-reader checks (W6-2).

### W6-2 Verify the log, busy handling and textbox autocomplete with NVDA+Chrome and VoiceOver+Safari: **OPEN (manual only)**
- **On this laptop:** VoiceOver+Safari can be done against `next dev` or a built WebUI. **NVDA+Chrome can't be done** on macOS; it needs a Windows machine or VM. The owner should say whether VoiceOver alone is enough (part of Q8's list of manual checks).
- **When:** after W6-1 and #4332 land, because both change the log.

### W6-3 XP-06 slice 2: **OPEN**
- **Evidence:**
  - An empty query shows no recent items: `UI/components/Common/CommandPalette.tsx:824` says "recent is reserved for future MRU", and `:683-694` fills it only in the side panel.
  - There's no "Create note <q>" entry.
  - Enter in the note title doesn't move to the body: `N/NotesEditorPane.tsx:1050-1077` has no `onPressEnter` and no `onKeyDown` on the title input.
  - The extension's options layout passes no `contentProviders`: `UI/components/Layouts/Layout.tsx:283-292`. The web passes them (`apps/tldw-frontend/components/layout/WebLayout.tsx:435-438`).
- **Layer and size:** frontend, M. Files: `CommandPalette.tsx`, `command-palette-content.ts`, `command-palette-content-providers.tsx`, `Layouts/Layout.tsx`, `NotesEditorPane.tsx`.
- **Drafts:** #4240 makes medium changes to `command-palette-content.ts` (+33/−26) and small ones to `CommandPalette.tsx`. `NotesEditorPane.tsx` has small changes in #4446 and #4240. Build after #4240.
- **Wave 12:** none.
- **Decision:** none.
- **Verify:** Vitest (`CommandPalette.xp06*` tests).

### W6-4 Chat export: offer images (`include_images`): **OPEN**
- **Evidence:**
  - `UI/services/chat-transcript-export.ts:82-93` only marks `imagesOmitted`.
  - `utils/chat-transcript.ts:41-42, 92-98` writes `images_omitted`.
  - The server already supports it: `BE/api/v1/endpoints/character_messages.py:753` (`include_images`).
- **Layer and size:** frontend, S–M. Files: `chat-transcript-export.ts`, `chat-transcript.ts`, `chat-export-action.ts`, and the export menu.
- **Drafts:** **high.** #4240 changes all three files. Blocked.
- **Wave 12:** none.
- **Decision:** none. The default is an "Include images" checkbox for JSON only, off by default.
- **Verify:** Vitest (`chat-transcript*.test.ts`).

### W6-5 `MessageActionsBar.real-popover.test.tsx` is flaky locally under load: **NOT REPRODUCED**
It passes 10 of 10 alone on Node 20. Its flakiness under load can't be tested cheaply, so keep watching for it.

### W6-6 Items waiting on owner decisions 8, 15 and 16: **FIXED** (built in Wave 7)
- Decision 15 (NL-11):
  - `BE/core/Notes_Graph/graph_service.py:75` sets `NOTES_GRAPH_ALL_NOTES_NOTE_CAP` to 500.
  - The graph filters are in `N/NotesGraphToolbar.tsx:50-51, 344`.
- Decision 16: search sits above Views (`N/NotesSidebar.tsx:580`).
- Decision 8: bulk-delete Undo (`N/NotesManagerPage.tsx:273, 1818-1826`).
- What's left of those areas:
  - NL-12's segmented control and View select (W7-3);
  - the graph recency filter (#3558).

## 3. Follow-ups from Wave 7

### W7-1 Graph recency filter: **OPEN** (#3558)
- **Evidence:**
  - `BE/api/v1/endpoints/notes_graph.py:480-481` still takes `req: Annotated[NoteGraphRequest, Query()]`, so the nested `time_range` can't be passed.
  - `graph_service` applies the time range after the capped gather.
- **Fix** (from the issue):
  - flat `time_start` and `time_end` parameters;
  - a database seed query for libraries over the cap;
  - tests;
  - then the toolbar's recency filter.
- **Layer and size:** backend and frontend, M. Files: `notes_graph.py`, `core/Notes_Graph/graph_service.py`, `graph_models.py`, the OpenAPI fingerprint and `paths.d.ts`, `N/NotesGraphToolbar.tsx`, `N/hooks/useNotesGraphWorkspace.tsx`, `N/NotesGraphWorkspace.tsx`.
- **Drafts:** none. No graph file is in any draft.
- **Wave 12:** low. A seed query may add a `note_store` read.
- **Decision:** none.
- **Verify:** pytest (`tests/Notes_Graph/`) and Vitest (graph workspace tests).

### W7-2 `generate_graph` runs on the event loop: **OPEN**
- **Evidence:** `notes_graph.py:506` (`get_notes_graph`, async) and `:667` (`get_note_neighbors`, async) call `service.generate_graph(req)` synchronously. The pattern to copy is `notes_graph_suggestions.py:143` (`run_in_threadpool`), plus `release_context_connection`.
- **Layer and size:** backend, S. File: `notes_graph.py`, the same file as #3558, so do them in the same lane.
- **Drafts:** none.
- **Wave 12:** none.
- **Verify:** pytest, with a test that the route awaits a threadpool call.

### W7-3 NL-12: the segmented Notes/Trash control and the View select: **PARTLY FIXED**
- **Fixed in Wave 7:** Inbox is kept, the Captured chip is dropped, and the tag match counts correctly.
- **Open:**
  - Notes/Trash is still a two-button grid (`N/NotesSidebar.tsx:687-715`, `grid grid-cols-2` with `type=primary` buttons).
  - The views are a button grid (`:717-760`), with no View select and no per-option descriptions.
  - The list header doesn't name the active view.
- **Layer and size:** frontend, S–M. Files: `NotesSidebar.tsx` (the Views block), possibly the list header in `NotesListPanel.tsx`, and the locale strings.
- **Drafts:** #4240 changes `NotesSidebar.tsx` only in the moodboard-error hunks, not the Views block, so build now and let it rebase. `NotesListPanel.tsx` isn't in any draft.
- **Wave 12:** none.
- **Decision:** none; decision 16 covers it.
- **Verify:** Vitest (the `NotesSidebar` and `NotesManagerPage` view tests). A visual check is optional.

### W7-4 Saved filters allow 25 tags, but the server caps each token list at 20 (a 400): **OPEN**
- **Evidence:**
  - Client caps:
    - `N/notes-manager-utils.ts:1453` and `:1506`: `if (deduped.length >= 25) break`;
    - `UI/services/settings/ui-settings.ts:1081`: the same cap when saved filters load.
  - Server: `BE/api/v1/endpoints/notes.py:2092` sets `_NOTES_KEYWORD_TOKEN_MAX_COUNT = 20`, and `:2122-2125` raises the 400.
  - Worse, `N/hooks/useNotesListManagement.tsx:287-299` merges the Inbox token, the picked tags and the saved-filter tags into one `tokens` list. So 15 saved tags plus 6 picked tags also fail, even though each is under 20.
- **Fix:** one shared `NOTES_MAX_FILTER_TOKENS = 20`:
  - saved filters are capped at 20 when saved and when loaded;
  - the tag picker stops at a combined 20, with an inline reason;
  - the query never sends more than 20.
- **Layer and size:** frontend, S. Files: `notes-manager-utils.ts`, `ui-settings.ts`, the save-filter UI in `NotesSidebar.tsx`, and a small guard in `useNotesListManagement.tsx:287-312`. #4240 has no hunk there; its hunks start at line 520.
- **Drafts:** slight (#4240, in the files named above). Build now.
- **Wave 12:** none.
- **Decision:** Q2.
- **Verify:** Vitest (`notes-manager-utils` and `useNotesKeywords.nl08*` tests), plus pytest showing the server still caps at 20, which needs no change.

### W7-5 Older servers ignore `required_tokens`: **NO ACTION (accepted)**
The Wave 7 log documents it; it is no worse than before.

### W7-6 AX-06: an app-wide announcer for antd toasts: **OPEN (owned by draft #4446)**
- **Evidence:** on dev, `UI/hooks/useAntdMessage.ts` has no announcement. #4446 adds `a11y/LiveAnnouncer.tsx`, `hooks/useAnnounce.ts` and `hooks/useAntdMessage.ts`.
- **Plan:** no separate lane. Verify after #4446 lands, with Vitest and a **manual** VoiceOver check.

### W7-7 Undo toasts: Flashcards, WorldBooks, Watchlists and the Notes bulk-tag Undo still use the 8 s toast: **OPEN**
- **Evidence:**
  - `UI/hooks/useUndoNotification.tsx:12-13, 45` (8 s by default).
  - It's still called from:
    - Flashcards: `ManageTab`, `ImageOcclusionTransferPanel`, `ImportPanel`;
    - WorldBooks: `Manager`, `useWorldBookBulkActions`;
    - Watchlists: `SourcesTab`, `JobsTab`;
    - `Items/ItemsWorkspace`, `ReadingItemsList`;
    - three Dictionaries hooks, `Review/hooks/useMediaSelection`;
    - Notes: `NotesManagerPage.tsx:2030` (bulk-tag Undo) and `useNotesWikilinkRename`.
  - Inline Undo exists only in Notes deletes, `ServerChatList` and the side-panel `Sidebar`.
- **Layer and size:** frontend, M. Files: `useUndoNotification.tsx` and its callers.
- **Drafts:** **high.** #4240 changes `useUndoNotification.tsx` and most of these callers (Flashcards ×3, Watchlists ×2, Items, ReadingList, `useNotesWikilinkRename`, `NotesManagerPage`, `InlineUndoBanner`). Blocked.
- **Wave 12:** none.
- **Decision:** Q5.
- **Verify:** Vitest, plus keyboard reachability checked in tests.

### W7-8 XP-11: the Notes Dock icon, the "Quick note" label, and "Archive" → "Notes": **OPEN**
- **Evidence:**
  - The `/notes` header item uses `StickyNote` (`UI/components/Layouts/header-shortcut-items.ts:309`), and so does the Dock button (`Common/NotesDock/NotesDockButton.tsx:3, 72`).
  - The Dock column is labelled "Archive" (`Common/NotesDock/NotesDockPanel.tsx:1071-1116`, the `option:notesDock.archive` keys).
- **Layer and size:** frontend, S. Files: `NotesDockButton.tsx`, `NotesDockPanel.tsx`, the English `option.json` values.
- **Drafts:** the Dock files aren't in any draft. `assets/locale/en/option.json` gets +60 from #4240, so expect at most a JSON neighbour conflict. Edit only the existing `notesDock.*` values. Build now.
- **Wave 12:** none.
- **Decision:** none; decisions 6 and 7.
- **Verify:** Vitest (Dock tests) and the copy guard (`apps/packages/ui/scripts/check-chat-notes-copy.test.mjs`).

### W7-9a Carry a draft into a new Character or Persona chat: **OPEN**
- **Evidence:** `UI/components/Sidepanel/Chat/hooks/useSidepanelOpenFullPage.ts:11-13` and `:250-262`. "A new Character or Persona chat opens on its route without the copy, because a copy retires that route on arrival." The consumer is `Option/Playground/hooks/useSidepanelChatHandoffImport.ts`.
- **Layer and size:** frontend, S–M. Files: `useSidepanelOpenFullPage.ts`, `useSidepanelChatHandoffImport.ts`, `services/sidepanel-chat-handoff.ts`.
- **Drafts:** none.
- **Wave 12:** none.
- **Decision:** none.
- **Verify:** Vitest at hook level. An end-to-end check in the extension is **manual** (load an unpacked extension build).

### W7-9b A client-side Notes permission check for "@" and `/note`: **OPEN**
- **Evidence:**
  - The picker is gated only on `capabilities.hasNotes` (`UI/components/Option/Playground/ComposerTextarea.tsx:108`; `PlaygroundForm.tsx:7263`).
  - A 403 lands in a generic `error` state (`Option/Playground/hooks/useNoteMentions.ts:51-72`).
- **Layer and size:** frontend, S. Files: `useNoteMentions.ts`, `ComposerTextarea.tsx`, and a one-line change in `useSlashCommands.ts`.
- **Drafts:** `PlaygroundForm.tsx` is in #4240. Avoid it; gating in `ComposerTextarea` and the hook is enough.
- **Wave 12:** none.
- **Verify:** Vitest.

### W7-9c Trim the note list and search payloads (needs a backend content flag): **OPEN**
- **Evidence:** the notes list and search in `BE/api/v1/endpoints/notes.py` have no `include_content` or preview flag. The "@" picker reads full notes (`useNoteMentions.ts:101-103`).
- **Layer and size:**
  - Backend, S: `notes.py` list and search, `note_store` list and search, schemas, OpenAPI.
  - Frontend, S: `useNoteMentions.ts`, `useNotesListManagement.tsx`.
- **Drafts:** the backend has none. The frontend's `useNotesListManagement.tsx` is heavy in #4240, so build the backend now and the frontend after #4240.
- **Wave 12:** low to medium (`note_store` is in `chacha/`).
- **Decision:** none.
- **Verify:** pytest and Vitest.

### W7-10 The locale mirror drifts: **OPEN**
- **Evidence:** a key-level diff of `UI/public/_locales/en/*.json` against `UI/assets/locale/en/*.json`:

  | Namespace | Missing from the public copy | Only in the public copy | Values differ |
  |---|---|---|---|
  | sidepanel | 153 | 3 | 6 |
  | option | 116 | 74 | — |
  | playground | 7 | 17 | — |
  | common | — | 9 | — |

  The extension build regenerates the public copy (`apps/extension/package.json:56`, `locales:sync` = `scripts/sync-public-locales.js`), so only the tracked file and any other reader of it are stale.
- **Layer:** CI and process, S. Run `locales:sync` once and add a drift check, for example in `check:i18n`. This is code only, with no settings.
- **Drafts:** **high.** #4240 adds +414 lines to `public/_locales/en/common.json` and +170 to `option.json`. Do it **last**, after #4240, at the end of a wave.
- **Verify:** the script's own check, run locally.

### W7-11 `MessageActionsBar.real-popover` "opens a native button Popover…" fails alone: **FIXED / NOT REPRODUCED**
10 of 10 passed alone on dev `7afe0a73fc` under Node 20.

### W7-12 The advisory real-server /chat cockpit gate wasn't run locally: **OPEN (process; needs a live server)**
- `apps/tldw-frontend/package.json:29` (`e2e:chat-cockpit:real:focused`). CI runs it advisory in `.github/workflows/frontend-ux-gates.yml:346`.
- **Verify:** needs a running server and a model provider; it can run on this laptop. Run it once per chat wave, as Wave 8 did.

## 4. Follow-ups from Wave 8

### W8-1 #3608: plain native Retry, Regenerate and Continue use the character settings validator and drop the default prompt: **OPEN**
- **Evidence:**
  - `UI/hooks/chat/native-character-preflight.ts:39-59` still refuses numCtx, topK, seed, minP, thinking and historyMessageLimit.
  - `native-history-character-send.ts:647-648` sends only `settings.systemPrompt`; the default non-RAG prompt is absent.
- **Layer and size:** frontend, M. Files: `native-history-character-send.ts`, `native-character-preflight.ts`, and possibly `utils/saved-question-retry.ts` (reuse its instruction list).
- **Drafts:** medium. #4240 changes both files (+11/−6 and +15). Blocked by #4240.
- **Wave 12:** none (client), though it sends through server completions.
- **Verify:** Vitest (`native-history-character-send*`, Playground native integration tests).

### W8-2 #3609: "Server save unconfirmed" shows during every slow first send: **OPEN**
- **Evidence:** `UI/services/pending-chat-promotion.ts:482-490` writes `prepared`, then `unconfirmed`, and calls `notifyCreationRecovery()` before `params.create()` at `:495`. `ChatDraftRecovery` (`UI/components/Chat/composer/ChatDraftRecovery.tsx`) shows the panel.
- **Layer and size:** frontend, M. Files: `pending-chat-promotion.ts` (an in-flight set keyed by `operationId`), `ChatDraftRecovery.tsx`, `useComposerText.ts`, and the greeting picker's `blockedReason` in `PlaygroundForm.tsx`.
- **Drafts:** #4240 changes `useComposerText.ts` (+21/−13) and `PlaygroundForm.tsx` (+17/−7). The core fix can stay in `pending-chat-promotion.ts` and `ChatDraftRecovery.tsx`. Plan it after #4240, or build now and let #4240 rebase only if `useComposerText.ts` isn't needed.
- **Wave 12:** none.
- **Verify:** Vitest (`useComposerText.recovery`, `Playground.first-send.integration`). These are frozen P4 files, so the shared UI lint's ceilings apply.

### W8-3 #3610: Stop on a saved-question Retry before its first token shows "Aborted": **OPEN**
- **Evidence:** the issue is open. No commit references it, and nothing obvious changed the abort path. It wasn't reproduced here.
- **Layer and size:** frontend, S–M. Files: `native-history-character-send.ts`, and the callers `useChatActions.ts` and `useMessage.tsx` (frozen, with little headroom).
- **Drafts:** **high.** #4240 changes all three. Blocked by #4240.
- **Wave 12:** none.
- **Verify:** Vitest (`Playground.saved-question-retry.integration.test.tsx` plus a Stop case).

### W8-4 A Stop during the turn's selection read shows a raw `request_config_scope_changed`: **OPEN**
- **Evidence:** `UI/hooks/chat-modes/chatModePipeline.ts:681-682` and `:692-693` throw `request_config_scope_changed` when `signal.aborted`, so a user Stop is reported as a scope change.
- **Fix:** throw an `AbortError` when the signal is aborted, and keep the scope code for a lease loss.
- **Layer and size:** frontend, S. File: `chatModePipeline.ts`. The same pattern exists in `roleplay-resume-send.ts:242` and `useMessage.tsx:3054`, both in #4240; leave those until after it.
- **Drafts:** none for `chatModePipeline.ts`.
- **Wave 12:** none.
- **Verify:** Vitest.

### W8-5 After a successful Retry, the earlier "Reply not confirmed" card keeps its reload wording: **OPEN (not re-verified)**
- The wording comes from `UI/components/Common/Playground/HistorySelectionReview.tsx:829-860`. No commit since 11-30 is about this, though the file changed in Horizon 4 (#4396).
- **Layer and size:** frontend, S. File: `HistorySelectionReview.tsx`, which isn't in any draft.
- **Verify:** a Vitest integration (Retry, then assert the card is gone or reworded).

### W8-6 CM-04 (3): sources at server settlement: **OPEN**
- **Layer and size:** M. Backend (settlement metadata) and frontend. It needs a design note first.
- **Wave 12:** **high** (chat persistence at settlement in `chat_service.py`). Schedule it after Wave 12.
- **Decision:** a design note, then owner approval (Q7).

### W8-7 Saved system and error rows in the server's model context: **OPEN**
- **Layer and size:** M, backend (`history_selection.py`, `chat_service.py`).
- **Wave 12:** **high.** Schedule it after Wave 12.
- **Decision:** Q7.

### W8-8 The test harness: make `nativeCompletion: true` the default: **OPEN**
- **Evidence:** `UI/components/Option/Playground/__tests__/harness/fake-tldw-server.ts:223` sets `nativeCompletion = false`.
- **Layer and size:** test-only, S–M (test churn).
- **Drafts:** the harness isn't in #4240, but #4240 edits about 10 Playground integration tests. Flip it after #4240.
- **Verify:** Vitest over `Option/Playground/__tests__`.

### W8-9 In the side panel, a plain Retry refusal shows only the inline alert, with no toast: **NO ACTION**
Character Retry behaves the same; this is consistent. Revisit only if the owner wants toast parity.

### W8-10 In the side panel, switching tabs during a first send: **UNVERIFIED**
It touches the tab snapshots. Fold it into Wave 11 (P7) as a hook test.

## 5. Follow-ups from Wave 9

### W9-1 `bgRequest`'s single-user coalescing scope doesn't separate API keys: **OPEN**
- **Evidence:**
  - `UI/services/background-proxy.ts:533-546` builds the scope from server, auth mode, org and principal.
  - The principal is the constant `"user:single-user"` in single-user mode (`UI/utils/media-navigation-scope.ts:156-157`).
- **Fix:** add a non-reversible key fingerprint to the scope, never the key itself.
- **Layer and size:** frontend, S. File: `background-proxy.ts`.
- **Drafts:** none.
- **Wave 12:** none.
- **Verify:** Vitest (two keys, two requests).

### W9-2 The StrictMode-only request-budget baseline entries: **OPEN**
- **Evidence:** `apps/tldw-frontend/e2e/ux-regression/baselines/request-budget.json` still lists the `persona/profiles`, `buddies` and `buddies/attachment` duplicate entries for both pages, with "StrictMode" notes.
- **Layer and size:** CI and process, S. Do it with #4270, in the same file.
- **Verify:** the ratchet needs a **running single-user server** plus `next dev`. It can run on this laptop.

### W9-3 Multi-user /chat auth/me was measured by code reading only: **OPEN (manual)**
- **Verify:** a manual measurement against a multi-user server (`AUTH_MODE=multi_user`). It can run locally; the ratchet runs single-user only.

### W9-4 The extension composer's auth/me is +1 on a multi-user mount: **OPEN**
- **Evidence:** the Wave 9 log. The extension binds no stored-auth generation, so nothing is reused there; that was a deliberate choice.
- **Layer and size:** extension, M.
- **Decision:** Q8 (recommend accepting and documenting it).

### W9-5 #4270: /notes and /chat request `notifications/unread-count` twice on first load: **OPEN**
- **Evidence:**
  - `UI/entries/shared/notification-subscription.ts:183` reads at subscription start and `:250` on `notifications_coalesced`.
  - Not bisected. The suspects, from the issue, are `1c50e2b79e`, `f1651dbe37` and `b784b57234` (the last one touches this file).
  - The advisory ratchet is red on dev.
- **Layer and size:** frontend, S–M. Files: `notification-subscription.ts`, and possibly `apps/tldw-frontend` `AppShell.tsx` and `AppProviders.tsx` (if a second subscription start is the cause), plus the baseline.
- **Drafts:** none.
- **Wave 12:** none.
- **Verify:** a Vitest unit for the cause (for example, start twice, read once). Confirm end to end with `bun run uat:live-tiers -- --projects=ux-regression --grep="Request budget ratchet"`, which needs a **running server**.

### W9-6 #4271: `ViewMediaPage.permalink` fails on dev: **OPEN (confirmed)**
- **Evidence:** today, on `7afe0a73fc` under Node 20: "shows failed permalink recovery before any record is selected" fails with `Unable to find [data-testid="media-detail-fetch-error"]`. The notice renders at `UI/components/Review/ViewMediaPage.tsx:2206`, and the test is at `__tests__/ViewMediaPage.permalink.test.tsx:436`. The last changes were the ADR-143 media remediation (`fff70990c7`, `e486e0265b`, `d24f5db99b`).
- **Layer and size:** frontend, S, either the page or the test.
- **Drafts:** none.
- **Verify:** that single Vitest file under Node 20.

## 6. Follow-ups from Wave 10 (backend)

- **W10-1 the frontend lanes:** see §8 (10C–10E).
- **W10-2 known limits: NO ACTION (accepted)**:
  - (a) a change outside the Sync log;
  - (b) the per-host grace marker, which needs hard links;
  - (d) indefinite deferral while a dataset stays blocked (it warns at twice the window).
  - (c) "On Postgres the job opens owners who have no notes" is optional, S (`BE/services/notes_trash_purge_service.py`). Wave 12 overlap is medium, because Sync v2 tombstones are nearby. Leave it unless the owner asks.
- **W10-3a note import ignores an exported `pinned_at`: BY DESIGN.** `BE/api/v1/endpoints/notes.py:1739-1741` says "A row's `pinned_at` is ignored on purpose (NL-10) … pins move between devices through POST /notes/pins/import". Close it.
- **W10-3b the Sync v2 pin domain: OUT OF SCOPE** (Wave 12, decision 29).
- **W10-3c `conversations.pinned_at` is unused:** OPEN; see XP-18 in §9.

## 7. Re-triage note: an empty notes list shows "Loading…" on every refetch: **FIXED**
`N/NotesListPanel.tsx:209-214`: `isLoadingRows = isFetching && !isRefreshingRows && (isPlaceholderData || !listLoaded)`, with the `listLoaded` prop documented at `:101-106`. "A refresh of a loaded empty list keeps its empty state." The tests are `NotesListPanel.stage46.list-states` and `nl16.loading-error`.

## 8. Wave 10 frontend lanes (10C–10E)

### 10C NL-10 pins UI: **OPEN**
- **Evidence:**
  - Pins are still a local setting: `UI/services/settings/ui-settings.ts:1040-1045` (`tldw:notesPinnedIds`), passed as `ed.pinnedNoteIds` (`N/NotesManagerPage.tsx:3162`).
  - No client method for `PUT`/`DELETE /notes/{id}/pin` or `POST /notes/pins/import` exists under `UI/services`.
  - Nothing reads `pinned_at` or sends `pinned_first`.
  - The saved-filter label is still `(N)` with no noun (`N/NotesSidebar.tsx:867`).
  - Collections say "Auto-matched" without the rule (`N/NotesSidebar.tsx:1355-1357`).
  - The server side is on dev: `notes.py:7892-7955` (pin, unpin, import) and `pinned_first` at `:2755` and `:3273`.
- **Layer and size:** frontend, M. Files:
  - the notes domain client;
  - `NotesManagerPage.tsx`, `hooks/useNotesEditorState.tsx` (where pinned ids live), `hooks/useNotesListManagement.tsx` (`pinned_first`);
  - `NotesSidebar.tsx`, `NotesCollectionControls.tsx`, `ui-settings.ts`.
  - It detects support from the `pinned_at` key and imports the local pins once per device.
- **Drafts:** **high.** #4240 (`NotesManagerPage` with 31 hunks, `useNotesListManagement` with 12 at 520–950, `useNotesEditorState`, `NotesCollectionControls`, `NotesSidebar`) and #4446 (`NotesManagerPage`, `useNotesEditorState`).
- **Wave 12:** none. The Sync pin domain is Wave 12's, so REST is enough here.
- **Decision:** none; decisions 13, 18 and 29.
- **Verify:** Vitest, plus pytest for the existing pins API. A **manual** check on a live server is optional.

### Trash notice and confirm copy (`sync_tombstone_published`, `trash_retention_days`): **OPEN**
- **Evidence:**
  - The purge toast still says "Removed from device; cloud backup retained per sync policy." (`N/NotesManagerPage.tsx:1584`). That contradicts decision 28.
  - No client reads `trash_retention_days` (`BE/api/v1/schemas/notes_schemas.py:642`) or `sync_tombstone_published` (`notes.py:2896, 2925`).
  - The confirm titles are at `NotesManagerPage.tsx:1560-1611`.
- **Layer and size:** frontend, S. Files: `NotesManagerPage.tsx` (the confirms and toasts), and the Trash header notice in `NotesSidebar.tsx` or `NotesListPanel.tsx`.
- **Drafts:** **high.** #4240's hunks at 1471–1560 sit on these lines, and #4446 changes `NotesManagerPage` too.
- **Wave 12:** none.
- **Verify:** Vitest (`NotesManagerPage.stage8.trash-restore` and the purge tests).

### 10D G08

#### XP-03 provenance: **PARTLY FIXED**
- **Fixed:** the "Open note" toast (`Common/Playground/saved-answer-note-toast.tsx`). The `from-chat` tag exists only for temporary-chat saves (`Common/Playground/chat-answer-note.ts:13, 82`).
- **Open:**
  - `Message.tsx:1462-1474` (`saveChatKnowledge`) sends no tags.
  - The transcript-selection save sends neither the tag nor a link.
  - The header backlink is a plain span (`N/NotesEditorHeader.tsx:505-515`), and `openingLinkedChat` is unused.
- **Layer and size:** frontend, S–M.
- **Drafts:** `Message.tsx` is in #4446, #4332 and #4240 (the save-failure copy lines 1434–1497 overlap #4240 directly). `NotesEditorHeader.tsx` is in #4444, #4446 and #4240.
- **Verify:** Vitest.

#### XP-14 resolving states, and W5-2's backlink resolving: **PARTLY FIXED**
- Raw ids are gone.
- `useNotesConversationLabels` reports labels only (`N/notes-manager-utils.ts:250-265`, per the 12-10 scope), so the header and list can't tell resolving, missing and untitled apart.
- **Layer and size:** frontend, S–M. Files: `notes-manager-utils.ts`, `NotesEditorHeader.tsx`, `NotesListPanel.tsx` (the "From chat" row at `:876`).
- **Drafts:** `NotesEditorHeader.tsx` (#4444, #4446, #4240).
- **Verify:** Vitest (`stage26.backlink-labels`).

#### XS-13 slice 1: **PARTLY FIXED**
- Still a fixed `keywords: [CAPTURED_NOTE_KEYWORD]` (`UI/routes/sidepanel-chat.tsx:1000`).
- `NoteQuickSaveModal.tsx` has no tags field.
- The origin reads "Manual" (`useNotesEditorState.tsx`).
- **Layer and size:** frontend, S–M.
- **Drafts:** `sidepanel-chat.tsx` (#4332, #4202, #4240) and `useNotesEditorState.tsx` (#4446, #4240).
- **Verify:** Vitest. The extension check is **manual** if wanted.

#### XP-04 note side: **OPEN (broken)**
- `N/NotesManagerPage.tsx:2685-2691` still navigates to `/chat?noteId=<id>&prompt=<1,500 chars of note>`. Nothing reads either parameter, and the note text lands in the address bar and the browser history.
- **Fix** (decision 31): a new chat with the note attached through decision 4's chip (`noteToPinnedResult`, `AttachedNoteChips`, `appendPinnedContext`), with only the id in the address.
- **Layer and size:** frontend, M. Notes side: `NotesManagerPage.tsx`. Chat side: the attach intake in `PlaygroundForm.tsx` or a hook, and `useNoteMentions.ts`.
- **Drafts:** `NotesManagerPage.tsx` (#4446, #4240) and `PlaygroundForm.tsx` (#4240).
- **Verify:** Vitest (Notes to Chat integration), plus a check that the address carries no note text.

### 10E NO-03 responsive widths: **PARTLY FIXED**
- **Fixed by ADR-142:** the sidebar search row and sort.
- **Open:**
  - Between 768 and 1279 px, Save & new and Study pack stay inline. The header has only `useMobile` (<768) (`N/NotesEditorHeader.tsx:5, 132-160`).
  - `NotesEditorPane.tsx` has no `max-w`/`mx-auto`.
  - Nothing gates on `pointer: coarse` for the keyboard tips (`NotesEditorPane.tsx`, `NotesSidebar.tsx`).
  - There's no phone Details disclosure.
- **Layer and size:** frontend, M. Files: `NotesEditorHeader.tsx` (and its `stage2.touch-layout` test), `NotesEditorPane.tsx`, the `NotesSidebar.tsx` tip.
- **Drafts:** **high.** #4444 rewrites the header menu and the touch-layout test; #4446 and #4240 change the header and pane.
- **Wave 12:** none.
- **Verify:** Vitest (touch-layout, breakpoints with a matchMedia mock). The breakpoint screenshots (768, 1024, 1280 and phone) for the owner are **visual sign-off, manual**.

## 9. Wave 11: D7 P7 and XP-18

### P7 side-panel tabs become views (snapshot v3): **OPEN (not started)**
- **Evidence:**
  - The key is still `sidepanelChatTabsState:v2:` (`UI/routes/sidepanel-chat-resume.ts:32`).
  - The snapshot still holds `history` and `messages` (`UI/store/sidepanel-chat-tabs.tsx:61-62`).
  - `recoverCompletedSnapshotReplies` remains (`sidepanel-chat-resume.ts:118, 174`).
  - The spec is in `Docs/Design/2026-10-04-d7-conversation-model.md`: the P7 row at `:501`, the v2 → v3 migration at `:584-593`, the side-panel tests at `:707`, and Q3 (temporary tabs keep their messages) at `:676`.
- **Layer and size:** frontend, M–L. Files: `sidepanel-chat-resume.ts`, `store/sidepanel-chat-tabs.tsx`, `routes/sidepanel-chat.tsx` (3,398 lines) and its migration fixtures.
- **Drafts:** **high.** `sidepanel-chat.tsx` is in #4332, #4202 and #4240.
- **Wave 12:** low (frontend), but #3182 changes how server chats persist, which P7's "load from the server" relies on.
- **Decision:** none new; Q3 of D7 was answered.
- **Verify:** Vitest migration fixtures (a temporary tab, a server tab, a failed-save tab), plus W8-10. The extension end to end is **manual** (an unpacked build, a reload, tabs).

### XP-18 conversation pins and side-panel tab pins: **OPEN** (the server column exists; no API)
- **Evidence:**
  - The `conversations.pinned_at` column exists (`BE/core/DB_Management/chacha/migrations/sqlite_steps.py:2542-2543`, Postgres too).
  - **No API exposes it:** `pinned_at` appears only in `note_store.py`, `notes.py`, `notes_schemas.py` and the migration files. No conversation store, schema or chat endpoint reads it.
  - Chat pins are local: `UI/components/Common/ChatSidebar/ServerChatList.tsx:139` and `UI/components/Option/Sidebar.tsx:91` (`tldw:server-chat-pins`).
  - Tab pins are local: `Sidepanel/Chat/Sidebar.tsx:866-877, 1056`.
  - D7 `:595`: the local pins upload once when server pins land.
- **Layer and size:** backend, M, plus frontend, M.
  - Backend: `PUT`/`DELETE /chats/{id}/pin`, `POST /chats/pins/import`, `pinned_first` on the chat list and search, and `pinned_at` on responses. Files: `chacha/conversation_store.py`, the chat session endpoints (`character_chat_sessions.py`), schemas, OpenAPI.
  - Frontend: `ServerChatList.tsx`, `Option/Sidebar.tsx`, `Sidepanel/Chat/Sidebar.tsx` (mapping tab pins), and a one-time upload.
- **Drafts:** **high.** `ServerChatList.tsx` has 37 hunks in #4240, and `Sidebar.tsx` +186/−131 in #4240.
- **Wave 12:** **medium–high.** It's `conversation_store` in ChaChaNotes, and decision 29 puts the Sync v2 pin domain in #3182.
- **Decision:** Q9.
- **Verify:** pytest (SQLite and Postgres) and Vitest.

## 10. Open issues

| Issue | Status | Entry |
|---|---|---|
| #3558 | OPEN | W7-1 |
| #3608 | OPEN | W8-1 |
| #3609 | OPEN | W8-2 |
| #3610 | OPEN | W8-3 |
| #4270 | OPEN | W9-5 |
| #4271 | OPEN, confirmed failing | W9-6 |

### #3705 merge queue: **PARTLY FIXED** (CI and process)
- **Fixed by PR #3722** (`0b6322459e`, merged 12-06):
  - The queue tries a pinned MERGE update when the REBASE is refused (`Helper_Scripts/ci/merge_queue.py:456-459`, `:1277`).
  - Eviction comments explain how to regenerate the fingerprint (`:985-994`).
  - `CLAUDE.md`, `AGENTS.md` and `CI_REQUIRED_GATES.md` say that with the queue on, every PR lands through it (`CI_REQUIRED_GATES.md:464`).
- **Left** (both optional in the issue):
  - (a) the queue comments on the front PR when dev moves by a merge the queue didn't make. This is S: `merge_queue.py` and `tests/CI/test_merge_queue_actions.py`. **It's code only, with no repo settings, rulesets or variables.**
  - (b) regenerate the generated OpenAPI files in the queue job. This is heavy: it needs the app's Python dependencies in the workflow, which is a workflow-file change but not a setting. Not recommended.
- **Decision:** Q6.
- **Verify:** pytest `tldw_Server_API/tests/CI/test_merge_queue_actions.py`. The Wave 5 log notes that `test_merge_queue_gate_workflows.py` needs a `python` on PATH with `defusedxml`.

---

## Proposed plan

Each lane's files must be disjoint from the other lanes in its wave. Each wave is one integration PR, landed by arming it while `MERGE_QUEUE` is on.

### Wave 13: now, alongside Wave 12 (frontend, small and high value, no draft conflicts)

| Lane | Items | Files |
|---|---|---|
| **13A Dev reds and request budget** | #4270 (W9-5), #4271 (W9-6), W9-2 baseline cleanup, W9-1 coalescing key | `entries/shared/notification-subscription.ts` (+ possibly `tldw-frontend` `AppShell`/`AppProviders`), `Review/ViewMediaPage.tsx` or its test, `e2e/ux-regression/baselines/request-budget.json`, `services/background-proxy.ts` |
| **13B Notes filters and views** | W7-4 saved-filter cap (Q2), W7-3 NL-12 segmented Notes/Trash + View select + header names the view | `N/notes-manager-utils.ts`, `services/settings/ui-settings.ts`, `N/NotesSidebar.tsx` (Views and save-filter blocks), `N/hooks/useNotesListManagement.tsx:287-312` (token guard only), `N/NotesListPanel.tsx` (header) |
| **13C Chat small fixes** | W8-4 Stop → raw scope code, W8-5 "Reply not confirmed" after Retry, W7-9a draft into a new Character/Persona chat, W7-9b Notes permission check | `hooks/chat-modes/chatModePipeline.ts`, `Common/Playground/HistorySelectionReview.tsx`, `Sidepanel/Chat/hooks/useSidepanelOpenFullPage.ts`, `Option/Playground/hooks/useSidepanelChatHandoffImport.ts`, `services/sidepanel-chat-handoff.ts`, `Option/Playground/hooks/useNoteMentions.ts`, `Option/Playground/ComposerTextarea.tsx` |
| **13D Chrome and contrast** | W5-9 palette shortcut hint, W7-8 Dock icon and labels, W5-7 /15 and /20 contrast (Q3) + W5-8 screenshots | `Common/CommandPalette.tsx:572`, `Common/NotesDock/NotesDock{Button,Panel}.tsx`, `assets/locale/en/option.json` (`notesDock.*` values only), `themes/text-on-tint.ts` + test, `assets/tailwind-shared.css`, `themes/presets.ts` |

- **Slight draft overlaps** (build now and let the draft rebase; the hunks don't touch):
  - 13B's `NotesSidebar.tsx` and `useNotesListManagement.tsx` against #4240;
  - 13D's `CommandPalette.tsx` and `option.json` against #4240.

  This is reasonable: #4240 is +9.8k lines and will need a rebase onto dev in any case.
- **Order:** 13A first (it turns the advisory check green), then 13B (it fixes the 400).
- **Separate CI PR, any time:** #3705 (a), if Q6 says build it.

### Wave 14: now, alongside Wave 12 (backend-led; check Wave 12's file list first)

| Lane | Items | Files |
|---|---|---|
| **14A Graph** | W7-2 threadpool, #3558 flat time parameters + seed query, then the toolbar recency filter | `BE/api/v1/endpoints/notes_graph.py`, `BE/core/Notes_Graph/graph_service.py`, `graph_models.py`, `N/NotesGraphToolbar.tsx`, `N/hooks/useNotesGraphWorkspace.tsx`, `N/NotesGraphWorkspace.tsx` |
| **14B Notes and Chatbooks data** | W5-4 + W5-5 semantic advance, W5-6 link/unlink version bump, W7-9c backend `include_content` flag, W5-3 Chatbooks id-first conflicts (Q4) | `chacha/note_store.py`, `chacha/note_semantic_store.py`, `BE/api/v1/endpoints/notes.py` (link/unlink, list/search), `schemas/notes_schemas.py`, `core/Chatbooks/chatbook_service.py` |

- **Wave 12 overlap:** 14B touches the ChaChaNotes package (`note_store.py`, `note_semantic_store.py`). If Wave 12's scope edits those files, run 14B after Wave 12. 14A is clear.
- **OpenAPI:** both lanes change the OpenAPI. Regenerate the fingerprint once on the wave branch.

### Wave 15: after #4240, #4446 and #4444 land (and #4332 and #4202 for lane 15B). This is Wave 10's frontend [30].

| Lane | Items | Files |
|---|---|---|
| **15A Notes list, pins and Trash** | 10C pins UI (server pins, optimistic toggle, a one-time local import, local fallback), saved-filter "(2 tags)", collections "Auto (tag: x)", the Trash notice and confirm copy, the XP-04 Notes-side handler (id only), the XS-13 origin line, NO-03 step 4's sidebar tip | `N/NotesManagerPage.tsx`, `N/hooks/useNotesEditorState.tsx`, `N/hooks/useNotesListManagement.tsx`, `N/NotesSidebar.tsx`, `N/NotesCollectionControls.tsx`, the notes domain client, `ui-settings.ts` |
| **15B Chat side of G08** | XP-03 `from-chat` tag + transcript-selection save, XP-04 chat-side chip intake (decision 31), XS-13 quick-save tags field + toast | `Common/Playground/Message.tsx`, `Option/Playground/Playground.tsx`, `PlaygroundForm.tsx` (or a new intake hook), `routes/sidepanel-chat.tsx`, `Sidepanel/Notes/NoteQuickSaveModal.tsx`, `services/notes-capture.ts` |
| **15C Notes editor** | NO-03 steps 2, 3 and 5, XP-14 resolving, missing and untitled states, a clickable header backlink | `N/NotesEditorHeader.tsx` (+ touch-layout test), `N/NotesEditorPane.tsx`, `N/notes-manager-utils.ts`, `N/NotesListPanel.tsx` |
| **15D Native send fixes** (needs only #4240) | #3608, #3610, W8-8 harness default | `hooks/chat/native-history-character-send.ts`, `native-character-preflight.ts`, `useChatActions.ts`, `useMessage.tsx`, `utils/saved-question-retry.ts`, `__tests__/harness/fake-tldw-server.ts` |

- **Contract between 15A and 15B:** the XP-04 address. Notes navigates with the note id only, and Chat reads it and attaches the chip.
- **If the drafts stall:** see Q10. Decision 30 says to build on the drafts.

### Wave 16: after #4240 and Wave 15

| Lane | Items | Files |
|---|---|---|
| **16A Creation recovery** | #3609 | `services/pending-chat-promotion.ts`, `Chat/composer/ChatDraftRecovery.tsx`, `useComposerText.ts`, `PlaygroundForm.tsx` (greeting `blockedReason`) |
| **16B Export and palette** | W6-4 export images, W6-3 XP-06 slice 2 | `services/chat-transcript-export.ts`, `utils/chat-transcript.ts`, `Common/chat-export-action.ts`, `Common/CommandPalette.tsx`, `command-palette-content(-providers)`, `Layouts/Layout.tsx`, `N/NotesEditorPane.tsx` (title Enter) |
| **16C Undo** | W7-7 (Q5), then verify AX-06 after #4446 | `hooks/useUndoNotification.tsx` + the Flashcards, WorldBooks, Watchlists, Items and ReadingList callers, `N/NotesManagerPage.tsx` (bulk-tag Undo) |
| **16D Transcript a11y** | W6-1 AX-11 (needs #4332), then the W6-2 manual pass | `Common/Playground/Message.tsx`, `Option/Playground/VirtualChatTimeline.tsx`, `Sidepanel/Chat/body.tsx`, `PlaygroundUserMessage.tsx` |
| **16E Payload trim (frontend)** | W7-9c (after 14B) | `Option/Playground/hooks/useNoteMentions.ts`, `N/hooks/useNotesListManagement.tsx` |

- **Wave end:** W7-10. Run `locales:sync` and add the drift check, after every locale change has landed.

### Wave 11: after Wave 12 and after #4240, #4332 and #4202

| Lane | Items | Files |
|---|---|---|
| **11A** | XP-18 conversation pins, REST (Q9) | `chacha/conversation_store.py`, the chat session endpoints and schemas, OpenAPI |
| **11B** | P7 snapshot v3 + v2 migration + W8-10 | `routes/sidepanel-chat-resume.ts`, `store/sidepanel-chat-tabs.tsx`, `routes/sidepanel-chat.tsx` |
| **11C** | Chat and tab pins UI + one-time upload (after 11A) | `Common/ChatSidebar/ServerChatList.tsx`, `Option/Sidebar.tsx`, `Sidepanel/Chat/Sidebar.tsx` |

### After Wave 12 (backend, chat persistence)

- W8-6 CM-04 (3), sources at settlement: a design note first.
- W8-7, saved system and error rows: Q7.

### What is blocked by the drafts

| Draft | Blocks |
|---|---|
| #4240 | Waves 15 and 16, Wave 11's frontend, W8-1 to W8-3, W6-3, W6-4, W7-7, W7-10, W8-8, W7-9c's frontend |
| #4446 | 15A, 15B, 15C, 16D; AX-06 is its own |
| #4444 | 15C (header menu, touch-layout test) |
| #4332 | 15B (`sidepanel-chat.tsx`), 16D, 11B |
| #4202 | 15B, 11B |

Waves 13 and 14 aren't blocked.

---

## Owner questions (each with a recommendation)

**Answered 2026-12-11:** the owner accepted Q1 to Q9 as recommended
(decisions 39 to 47 in the plan). For Q10 the owner chose to build
everything the drafts don't block first, then look at the drafts again
(decision 38).

### Q1. Build lanes that overlap a draft only slightly now, and let the draft rebase?
- **The lanes:** 13B (`NotesSidebar` Views block, `useNotesListManagement` near lines 287–312) and 13D (`CommandPalette:572`, `notesDock` locale values). #4240 has no hunk in any of those places.
- **Options:**
  - (a) yes;
  - (b) wait for #4240.
- **Recommend (a).**

### Q2. The saved-filter tag cap
- **Options:**
  - (a) the client enforces the server's 20 on the combined token list (Inbox + picked + saved filter), with an inline reason, and older filters with more than 20 tags get trimmed when loaded, with a notice;
  - (b) raise the server's `_NOTES_KEYWORD_TOKEN_MAX_COUNT` to 25 or more.
- **Recommend (a).** The server cap bounds the SQL, and (b) still fails once picked tags are combined with a saved filter.

### Q3. Light status text on /15 and /20 tints
- **Options:**
  - (a) derive `--color-<kind>-text` against the strongest tint in use (/20), aiming for about 4.6:1. The light status text darkens slightly everywhere; one file plus a test.
  - (b) move about 66 class strings to `/10`.
- **Recommend (a)**, with screenshots for sign-off (bundled with W5-8).

### Q4. How Chatbooks import detects a conflicting chat
- **Options:**
  - (a) when the incoming chat has an id, conflicts are decided by id only, and a same-title chat with a different id imports alongside it; title matching stays only for manifests without ids;
  - (b) keep matching by title.
- **Recommend (a).**

### Q5. The 8 s Undo toasts outside Notes and Chat (Flashcards, WorldBooks, Watchlists, Dictionaries, Items, Media)
- **Options:**
  - (a) extend decision 8's inline Undo to every surface;
  - (b) Notes' bulk-tag Undo moves to inline Undo (in scope). The shared toast pauses on hover and focus, its Undo is keyboard-reachable, and the other surfaces keep the toast.
- **Recommend (b)**, as one change to `useUndoNotification` after #4240.

### Q6. #3705
- **Options:**
  - (a) build the small out-of-queue-merge notice (code only), then close;
  - (b) close now as fixed by #3722.
- **Recommend (a).** Skip regenerating the fingerprint in the queue job.

### Q7. CM-04 (3) and saved system and error rows in the server's model context (after Wave 12)
- **Recommend:**
  - saved system rows go into the model context, and error rows never do;
  - sources at settlement get a short design note before any work.

### Q8. The extension composer's extra auth/me on multi-user (W9-4)
- **Options:**
  - (a) accept it and document it, since Wave 9 chose not to reuse a verification in the extension for security;
  - (b) bind a stored-auth generation in the extension.
- **Recommend (a).**
- **Also:** is VoiceOver+Safari enough for W6-2, given that NVDA+Chrome needs a Windows machine? **Recommend** VoiceOver now, and NVDA only if a Windows VM is available.

### Q9. Conversation pins (XP-18)
- **Options:**
  - (a) REST pins for conversations, mirroring the notes pins, built after Wave 12 lands;
  - (b) build them now, alongside Wave 12.
- **Recommend (a).** Both touch the ChaChaNotes conversation code, and decision 29 puts the Sync pin domain in #3182.

### Q10. The drafts' timing
Decision 30 holds 10C–10E for all five drafts, but only #4240, #4446 and #4444 touch Notes. #4240 is +9.8k lines over 205 files.
- **Options:**
  - (a) Wave 15A and 15C wait for #4240, #4446 and #4444 only;
  - (b) also wait for #4332 and #4202;
  - (c) set a date after which Wave 15 builds on dev and the drafts rebase.
- **Recommend (a)**, and add (c) as a fallback date.

## Manual-only checks

On this laptop: Node 20.19.5 is available through nvm, the bun workspace is in `apps/`, and Python is the given venv. A single-user server and `next dev` can run.

| Check | What it needs | Possible here? |
|---|---|---|
| W5-8 + W5-7 contrast visual sign-off | Light-theme screenshots for the owner | Yes |
| NO-03 breakpoint screenshots (768, 1024, 1280, phone) | Visual sign-off, manual | Yes |
| W6-2 screen-reader pass | VoiceOver+Safari | VoiceOver yes; **NVDA+Chrome no** (needs Windows) |
| AX-06 after #4446 | VoiceOver | Yes |
| W7-12 real-server cockpit gate | A live server and a model provider | Yes |
| #4270 confirmation through the request-budget ratchet | A single-user server + `next dev` | Yes |
| W9-3 multi-user /chat auth/me measurement | A multi-user server | Yes |
| W7-9a, XS-13, P7 end to end in the extension | An unpacked extension build | Optional |
