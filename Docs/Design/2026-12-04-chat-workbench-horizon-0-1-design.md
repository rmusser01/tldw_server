# WebUI `/chat` 3-Zone Workbench Consolidation & Horizon 0–1 Design Specification

**Date:** 2026-12-04  
**Mode:** Operate (with Read typography for assistant prose)  
**Governing ADR:** [ADR-097](../ADR/097-webui-chat-workbench-consolidation-and-offline-shell.md) (`Accepted`)  
**Co-Governing ADRs:** [ADR-049](../ADR/049-chat-history-selection-ownership.md), [ADR-050](../ADR/050-native-chat-fork-storage-lifecycle.md), `ADR-096` (Home Control Center & WebUI/Sidepanel divergence)  
**Related Backlog Tasks:** `TASK-15990` (ADR & Spec), `TASK-15991` (Horizon 0A), `TASK-15992` (Horizon 0B), `TASK-15993` (Horizon 0C), `TASK-15994` (Horizon 0D), `TASK-15995` (Horizon 0E)  
**Parity Baseline:** [2026-09-16 Chatbook Console Parity Matrix](2026-09-16-chatbook-console-parity-matrix.md) (`F`, `C`, `B`, `X`, `A`, `W`, `M`, `R`, `D`) + `09-16` Closure (`D1–D6`) + `09-17` / `09-23` Refreshes

---

## 1. Design Thesis & Problem Statement

`/chat` must preserve its **calm writing space with progressive disclosure** (`DESIGN.md`, `PRODUCT.md`, and the five calm-chat redesign slices) while scaling cleanly to incremental, user-observable parity with `tldw_chatbook`'s Console workbench adapted to browser ergonomics.

The 2026-12-04 HCI/UX audit proved that the incumbent **4-panel topology** (`ChatSidebar` + Left `Context` rail + Right `Runtime` rail + separate `ArtifactsPanel`) has already exhausted horizontal viewport budgets at `1024px–1440px`, suffers from competing control surfaces and `Casual / Pro` split-brain semantics, breaks dark-mode AntD v6 popups and undefined Tailwind tokens, and locks offline/unauthenticated self-hosted users out of `ChatHeader` and `ChatSidebar`.

This spec defines:
1. The **canonical 3-Zone Adaptive Workbench spatial architecture** (`ADR-097`).
2. The **Horizon 0 remediation contract** (`TASK-15991..TASK-15995`) that fixes immediate `P0`/`P1` defects and prepares clean code seams without a big-bang rewrite.
3. The **Horizon 1 Workbench & Everyday Console Ergonomics specification** ready for immediate follow-on tasking (`PlaygroundWorkbenchSlot`, 3-View Conversation Inspector, Sidebar `Needs Attention` + non-synced local manual unread, Temporary→Durable promotion, Archive/Unarchive, Non-Destructive Rewind, Branch Pagers, Exact-Message Fork gate, and Transcript Selection Side-Chat).

---

## 2. Target 3-Zone Adaptive Spatial Architecture

```text
+---------------------------------------------------------------------------------------------------+
| ZONE 2A: TOP CONVERSATION HEADER (1 row, 52px; ALWAYS mounted in self-hosted offline/online)      |
| [≡]  Conversation Title ✎  [Persistence/Sync Pill ▾]  [Workspace / Character Chip]  [⌘K][Share][+][⋯] |
+---------------------+-----------------------------------------------+-----------------------------+
| ZONE 1: LEFT NAV    | ZONE 2B: SLIM VIEW & DOCK BAR (40px, flat)    | ZONE 4: SINGLE RIGHT        |
| (260px | 48px rail  | [Transcript ▾]   [Focus] [🔍]                 | WORKBENCH SLOT              |
|  | drawer <1024px)  |    Dock → [Inspect] [Canvas •] [Side-Chat]    | (340–480px; CLOSED default) |
|                     +-----------------------------------------------+-----------------------------+
| [+ New chat ▾]      | ZONE 3: CENTER CONVERSATION STAGE             | Active Workbench View:      |
| [Search chats...]   | (GUARANTEED >= 520px desktop floor)           | • Inspect (3-view):         |
|                     |                                               |   [Context|Usage|Exchanges] |
| ▸ NEEDS ATTENTION   |  [Optional Pinned Bar: 409 / Plan / Rewind]   | • Canvas (H2 revisions)     |
|   ● Approval · api  |                                               | • Side-Chat (selection)     |
|   ◐ Running · docs  |  ┌─────────────────────────────────────────┐  | • Changes / Diffs (H3)      |
|   • Unread · notes  |  │ Readable Transcript (65–75ch default)   │  | • Terminal PTY (H3)         |
|                     |  │  - Sibling pager ‹ 2/3 › on branches    │  | • Fleet Monitor (H3)        |
| [All|Srv|Dev|Fld]   |  │  - Inline compaction rule (H2)          │  |                             |
|   Pinned / Recent   |  │  - Selection floating pill → Side-Chat  │  | (<1024px: single-mount      |
|   [Archived filter] |  └─────────────────────────────────────────┘  |  overlay sheet w/ Esc+trap) |
|                     |                                               |                             |
| ▸ Navigation        |  [Pinned Decision Slot: Ask-User / Approval]  |                             |
| ─────────────────   |  ┌─────────────────────────────────────────┐  |                             |
| [Settings] [Notes]  |  │ [Active Context Chips (click=edit, ×)]  │  |                             |
| (NO Casual/Pro!)    |  │ [Live Run Bar (H3: Queue|Steer|Redir)]  │  |                             |
|                     |  │ Write a message...                      │  |                             |
|                     |  │ [+][Tools ▾] [Mic] [Model ▾] [Send ▾]   │  |                             |
+---------------------+-----------------------------------------------+-----------------------------+
```

### Responsive Viewport Budget Contract

| Viewport Class | Left Nav (Zone 1) | Center Stage (Zone 3) | Right Workbench (Zone 4) | Mutual-Exclusion Rule |
|---|---|---|---|---|
| **Wide Desktop (`>= 1440px`)** | `260px` (or `48px` rail; persists across navigation) | `>= 640px` (`1fr`) | `360–480px` (expandable to `50%` for Canvas/Diff; closed by default) | Zone 1 + Zone 3 + 1 Zone 4 view fit simultaneously with generous reading measure. |
| **Compact Desktop (`1024–1439px`)** | `260px` when Zone 4 closed; **auto-collapses to `48px` rail** when Zone 4 opens | **`>= 520px` guaranteed floor** | `340–420px` (1 active view only) | At most 1 side drawer wide at a time; `1024 - 48 - 360 = 616px` center floor (zero model-picker crushing or toolbar collision). |
| **Tablet (`768–1023px`)** | `48px` collapsed icon rail (or overlay Drawer when expanded) | Full remaining width (`720–975px`) | Single-mount right overlay `<Drawer>` (Esc + focus trap + return) | Never stacks inline above transcript. |
| **Mobile (`< 768px`, e.g. `390×844`)** | Overlay left `<Drawer>` from `ChatHeader` hamburger (never trapped in Focus mode on first visit) | `100%` width inside `h-dvh` shell | Single-mount dismissible bottom/right sheet (`max-h-[68dvh]`) | Mobile Composer footer (`Attach`, `Tools`, `Mic`, `Model`, `Send`) stays pinned inside `100dvh` with `>= 44px` hit targets. |

### Progressive Disclosure Tiers

- **Tier 0 (At Rest / Everyday Writing):** `ChatHeader` (1 compact row), slim View Bar (`Transcript`, `Focus`, `Find`, `Inspect` toggle), readable `65–75ch` transcript, calm bordered Composer (`Attach`, `Tools`, `Mic`, `Persistence`, `Model`, `Send`). Zone 4 is **closed (`0px`)**. Zero floating vertical side-edge restore tabs colliding on the viewport edges (retired completely in Horizon 1; Artifacts edge tab removed immediately in Horizon 0).
- **Tier 1 (Contextual / Source-Grounded):** Surfaces quietly only when active: active Context chips above Composer (click = inspect/edit; explicit `×` = remove), unread/count badges on dock buttons, inline sibling pagers on branched turns, and the Transcript Selection pill on highlighted text.
- **Tier 2 (Workbench & Agentic):** Zone 4 opens only on user intent (button click, `⌘I` Inspector, `⌘.` Canvas, or clicking an attention badge). Inline Decision cards (Ask-User / Approval) and the Live Run Bar (`Queue / Steer / Redirect / Stop`) mount only during active agent runs (Horizon 3).

---

## 3. Horizon 0 Remediation Contract (`TASK-15991..TASK-15995`)

Horizon 0 ships all high-impact current `/chat` fixes cleanly without breaking existing Horizon 0/1 seams or Extension Sidepanel contracts:

### 3.1 Offline Self-Hosted Shell & `WebLayout` Stability (`TASK-15991`)
- **`apps/tldw-frontend/pages/_app.tsx`:** Keep `ChatHeader` and `ChatSidebar` mounted when `routePath === "/chat" && authResolved && !requiresLogin && !isHostedTldwDeployment()`, even when `!isAuthenticated`. Preserve strict hiding on `/login`, `/setup`, signed-out multi-user gates (`requiresLogin`), and unauthenticated hosted sessions.
- **`apps/tldw-frontend/components/layout/WebLayout.tsx`:**
  - Preserve desktop `chatSidebarCollapsed` across `location.pathname` transitions (only close `HEADER_SHORTCUTS_EXPANDED_SETTING`).
  - Mount `<HistorySelectionProvider>` stably at root (keyed `"chat"` vs. `"sidebar"`, matching `Layout.tsx`) so crossing `/` ↔ `/chat` never unmounts/remounts `Header`, `ChatSidebar`, or notifications.
  - Memoize `LayoutShellContext.Provider` value, fix leaked extension reload copy, switch viewport-constrained shell to `h-dvh`, pass `promptPaletteCommands` to `CommandPaletteHost`, and avoid eagerly mounting a second `<CurrentChatModelSettings useDrawer />` on `/chat` (dispatch `OPEN_MODEL_SETTINGS_EVENT` on `/chat` when `⌘K → Switch model` fires).

### 3.2 AntD v6 Dark-Mode Portals, Semantic Tokens & WCAG AA Contrast (`TASK-15992`)
- **`apps/packages/ui/src/themes/antd-theme.ts`:** Add `"Select"` to `FOCUS_OUTLINE_COMPONENTS` and define `components.Select` (`selectorBg`, `optionSelectedBg`, `optionSelectedColor`, `optionActiveBg`, `colorBgElevated`, `colorText`, `colorTextPlaceholder`).
- **`apps/packages/ui/src/assets/tailwind.css` & `tailwind-shared.css`:**
  - Import `@tailwind base;` before `tailwind-shared.css` so `@tailwindcss/forms` default `#fff` form fills never override dark semantic styles.
  - Set `color-scheme: light` on `:root` and `color-scheme: dark` on `.dark`.
  - Bridge `.ant-select-dropdown`, `.ant-select-item*`, `.ant-modal-confirm-title`, `.ant-modal-confirm-content`, `.ant-input-number-actions`, and AntD v6 Select classes (`.ant-select-input`, `.ant-select-content-value`, `.ant-select-placeholder`, `.ant-select-suffix`) while preserving transparent `variant="borderless"` selects (`.ant-select:not(.ant-select-borderless)`).
  - Fix `.ant-input::placeholder` fallback, fix all 20 invalid `rgba(var(--color-warn), ...)` declarations to `rgb(var(--color-warn) / ...)` (plus `chat-rich-text-style.ts:61`, `TableBlock.tsx:266–268`, and `ArtifactsPanel.tsx:327` `--font-family-mono`), and let `body` inherit `var(--font-family)`.
- **Undefined Tailwind token & contrast purge + regression guard:** Replace all undefined `destructive`→`danger`, `warning`→`warn`, `error`→`danger`, `info`→`primary`/`accent`, `bg-background`→`bg-bg`, `surface-hover`→`surface2`, `surface3`→`elevated`, and `bg-primary text-white`→`bg-primary text-primary-foreground` across `/chat` scope, backed by a Vitest guard test against `tailwind.config.js`.

### 3.3 `1024px`/Mobile Layout Safety, Touch Targets, Keyboard & ARIA (`TASK-15993`)
- **Responsive mutual exclusion (interim bridge before Horizon 1 Zone 4 merge):**
  - At `1024–1439px`, opening `Context` auto-closes `Runtime` (and vice versa); opening `Artifacts` auto-closes `Runtime`/`Context` and collapses `ChatSidebar` to `48px`. At `>=1440px`, opening `Artifacts` auto-collapses `Runtime`.
  - Remove the colliding floating right-edge `playground-artifacts-edge-expand` tab (`Playground.tsx:4201–4229`); keep `playground-artifacts-trigger` in the View Toolbar as the canonical toggle.
  - Single-mount mobile vs. desktop cockpit rails via viewport matching in `PlaygroundCockpitShell.tsx` (eliminating duplicate DOM subtrees & duplicate hooks).
- **Mobile (`390×844`) safety:** Default mobile `/chat` to `"cockpit"` with `mobileCockpitPanel = null` (Header + Sidebar hamburger always reachable on first load); render mobile `Context`/`Runtime` panels as a dismissible overlay bottom sheet (`max-h-[65dvh]`, Escape + focus return) so Composer `Tools` + footer never leave the viewport; scope Compare indent to `sm:ml-10 sm:pl-4`.
- **View Toolbar, A11y & Shortcuts:** Remove static `"Composer"` badge; upgrade Thread Search trigger to `min-h-11 min-w-11` flat button; compact `?` shortcuts button to icon-only `min-h-11 min-w-11`; add `aria-label` to Thread Search `<input>`; add `aria-expanded` to 6 popover triggers (`+Tools`, `Advanced`, MCP, Modes, Attach, Send options); wrap mobile Artifacts panel in focus-trapped AntD `<Drawer>`; remove non-existent `/chat` ghost shortcuts (`Ctrl+E`, `Alt+W`) from `PageHelpModal` outside sidepanel; set `ignoreIfEditable: true` on `Ctrl+Shift+U/H`; guard `Cmd/Ctrl+F` outside open modals; wrap `ChatSidebar` in `<aside aria-label="Chats">` with `h-dvh`, strict `"/"` active match, and hosted `/account` settings routing.

### 3.4 `Casual / Pro` Retirement on `/chat`, Composer Hygiene, State Honesty & `ArtifactsPanel` (`TASK-15994`)
- **Retire `Casual / Pro` on `/chat` (`ADR-097`):**
  - Add `CHAT_DEVELOPER_TOOLS_SETTING` (`chatDeveloperTools`, default `false`) in `ui-settings.ts`.
  - Remove `<ModeToggle />` from `ChatSidebar.tsx` and `Option/Sidebar.tsx`.
  - Replace `useUiModeStore` reads in `/chat` (`PlaygroundForm` and its children) with `CHAT_DEVELOPER_TOOLS_SETTING` + unified calm button geometry.
  - In shared message/block components (`Message`, `PlaygroundUserMessage`, `MessageActionsBar`, `CodeBlock`, `TableBlock`, `DocumentGeneratorDrawer`), prefer `messageView` + explicit `developerToolsEnabled` when passed by `/chat`, preserving `useUiModeStore` fallback strictly for Extension Sidepanel (`messageView === undefined`).
  - Replace `hidden group-hover:flex` (`display: none`) on message actions with `opacity-0 group-hover:opacity-100 group-focus-within:opacity-100 [@media(hover:none)]:opacity-100`.
- **Composer & scope clarity:** Keep `Dictation` 1-tap reachable in the Composer footer (not hidden behind `Tools`); make active Context Strip chips inspect/edit on click with an explicit `×` dismiss button; label per-chat vs. global scopes in `+Tools` and `CurrentChatModelSettings` (and stop `"Default on for new chats"` from mutating the active chat); rename `+Tools` footer `"Compare models"` link to `"Open Model Playground ↗"`.
- **State honesty:** Wire `useConversationContextComposition` into `Playground.tsx` (removing hardcoded `composition: null`); feed `resolveChatPersistenceKind` into `buildCockpitSessionSummary` so Header and Context Rail never disagree; deduplicate `"History linked"`; disable Context Rail temporary toggle under `privateChatLocked`; render Runtime status errors in semantic `text-danger`/`text-warn` and move idle-button excuses to `sr-only`/`title`; suppress `"Default settings for this provider:model"` when no model is selected; surface all active non-default model overrides; add active `aria-pressed` styling to Runtime MCP `Auto/Required/None` buttons.
- **`ArtifactsPanel` & turn guards:** Route `"Save to Data Tables"` to `/data-tables` in WebUI; add an artifact history switcher when `history.length > 1`; add copy confirmation toast + `aria-label`/`aria-pressed` + `min-h-11` on Pin/Close + calm flat action buttons; pre-disable/explain unsupported Temporary edits in `EditMessageForm`; pass `savedReplyActions.continue` into `PlaygroundCompareCluster`.

---

## 4. Horizon 1 Workbench & Everyday Console Ergonomics Spec

Horizon 1 delivers the full `ADR-097` spatial transition and daily Chatbook Console parity (`C04–C08`, `B01–B06`, `D01–D03`, `R04–R05`) in five reviewable slices:

### 4.1 Slice H1.1 — `PlaygroundWorkbenchSlot` (Single Zone 4 Dock)
- **Replaces:** Separate `PlaygroundContextRail` (left), `PlaygroundRuntimeInspector` (right), floating `left-rail-restore` / `right-rail-restore` tabs, and sibling `ArtifactsPanel` container.
- **Component:** `apps/packages/ui/src/components/Option/Playground/PlaygroundWorkbenchSlot.tsx`
- **State:** `workbenchTab: "inspect" | "canvas" | "side-chat" | null` persisted per device (`playgroundWorkbenchTab`, default `null` = closed), plus desktop width preference (`360px` default, `480px–50%` expanded for Canvas).
- **Dock Bar (Zone 2B):** Flat segmented buttons in the slim bar above the transcript:
  - `Inspect` (`⌘I`) — always shown; quiet dot indicator when runtime degraded/error or pending proposals exist.
  - `Canvas` (`⌘.`) — shown whenever the conversation has ≥1 artifact/Canvas doc (with unread count dot).
  - `Side-Chat` — shown while an ephemeral Selection Side-Chat session is active.
  - *(Future Horizon 2/3 tabs: `Changes`, `Terminal`, `Fleet` plug into the exact same slot registry without adding any new outer rail.)*
- **Responsive contract:** At `1024–1439px`, opening any `workbenchTab` dispatches `setChatSidebarCollapsed(true)` automatically; reopening `ChatSidebar` below `1440px` closes `workbenchTab` so Zone 3 never drops below `520px`. Below `1024px`, Zone 4 mounts inside a single AntD `<Drawer placement="right" | "bottom">` with native Escape and focus return to the invoking dock button.

### 4.2 Slice H1.2 — 3-View Conversation Inspector (`D01–D03`, `C07–C08`, `X01`)
Inside Zone 4's `Inspect` tab, a 3-segment switcher replaces the old split Context/Runtime rails and hidden modals (`PlaygroundContextWindowModal`, `PlaygroundRawRequestModal`):
1. **`Context` View:**
   - **Instructions & Identity:** Active prompt, persona/character (with memory mode), inline selector triggers anchored **inside** the Inspector (zero teleporting to Composer!).
   - **Sources & Composition:** Unified inventory (Attached files, Knowledge/RAG scopes, Web search, Research bundles, bounded Library excerpts `X01`) + live `useConversationContextComposition` footprint with explicit `Planned / Confirmed / Excluded / Unknown` provenance badges and context-window capacity provenance (`serving > model > provider > 32k fallback`, `C07`).
   - **Conversation Persistence:** Single canonical `resolveChatPersistenceKind` status + Temporary/Durable promotion CTA.
   - *(Horizon 2 extension slot: Personal Context snapshot + proposal review `X07–X08` and Project Instructions `X04` mount directly inside this view.)*
2. **`Usage & Cost` View (`D01`):**
   - Estimated next-send token & cost preview vs. actual reported turn/session usage (input, output, cached tokens, and child costs when present; unknown pricing displays `"Unknown"`, never `\$0.00`).
   - Interactive drill-in by exact native message ID; active model route, provider settings scope, and full non-default override list (`C08`) + direct `Edit model settings` & `MCP tools` controls.
3. **`Exchange History` View (`D02–D03`):**
   - Reverse-chronological turn list with lazy-loaded payload inspection (composed request JSON, response metadata, tool calls, retained provider thinking disclosures, and runtime stop/regenerate controls).
   - *(Horizon 2 extension slot: Safe/Full Semantic Trace Capture toggle with interactive Full confirmation modal `D04–D05` lives in this view header.)*

### 4.3 Slice H1.3 — Multi-Session Attention, Manual Unread, Temporary Promotion & Archive (`C04–C06`, `A04`)
- **Sidebar `Needs Attention / Active Runs` (`C04`, `A04`):**
  - Pinned collapsible group at the top of `ChatSidebar` (visible only when ≥1 chat requires attention or has an active background run).
  - Unified priority projection: `Needs approval` > `Blocked / Failed` > `Running` > `Unseen result` > `Manual unread` (icon + semantic label; never color-only, never steals focus when background work completes).
  - **Client-local Manual Unread:** Row menu action `"Mark as unread"` persists locally per browser profile/owner, is explicitly **excluded from Sync v2 (`H4`)**, and clears *only its captured revision* upon a deliberate painted visit (never cleared by background prefetch or automatic session restore).
- **Atomic Temporary → Durable Promotion (`C05`):**
  - Header persistence pill for populated Temporary chats exposes `"Save chat"` (promoting messages + eligible artifacts atomically to an independent durable root per `F5`/`ADR-049` without mutating or leaking prior temporary storage).
- **Distinct Archive / Unarchive Lifecycle (`C06`):**
  - Row menu gains `"Archive"` (with undo toast); sidebar gains an `"Archived"` filter pill distinct from Trash/Delete.

### 4.4 Slice H1.4 — Non-Destructive Tree: Rewind, Sibling Branch Pagers & Exact Fork Gate (`B01–B06`)
- **Linear Transcript, Never DAG Spaghetti:** Keep the main reading flow strictly linear along the active `ADR-049` cursor (`after_message(id)` / `before_message(id)` / `empty`).
- **Sibling Pagers (`B04–B05`):** Render compact `‹ 2 / 3 ›` pagers on *both* branched user turns (created via Edit & Resend) and assistant regenerations; switching a sibling updates the authoritative `ADR-049` cursor and loads that branch's continuation (updating provider request history, never display-only). Show a quiet branch-origin pill in Zone 2B when viewing a non-latest leaf.
- **Rewind (`B06`):** Message overflow menu on any user turn offers `"Rewind to here"` → selects `before_message(target.id)`, restores that turn's complete unsent draft (text + staged attachment refs) into the Composer, and keeps the prior downstream turns reachable via the sibling pager (non-destructive).
- **Strict Latest-Branch `409` Recovery (`D7 P1`):** Inline banner in Zone 3 top slot retaining exact user draft with two explicit non-auto-sending CTAs: `"Load latest messages"` or one-shot `"Branch here"`.
- **Exact-Message Fork (`B01–B03` — Gated):** Message menu `"Fork from here"` binds strictly to the frozen `ADR-049` cursor and clears summaries/compaction/prefill (`D2`). **Hard shipping gate:** Public native server Fork UI stays behind a readiness flag until `ADR-050` H2 physical asset lifecycle, schema version reconciliation (`v68`), and representation-aware multi-image cold reopen (`useServerChatLoader.ts`) are verified complete.

### 4.5 Slice H1.5 — Transcript Text Selection & Ephemeral Selection Side-Chat (`R04–R05`)
- **Selection Floating Pill:** Highlighting text inside any rendered message (or triggering the keyboard selection action) anchors a calm 3-action pill:
  1. `Quote` — inserts Markdown blockquote at the Composer caret (`R04`).
  2. `Save to Note` — creates a Note carrying conversation ID, message ID, revision, and selected excerpt provenance (`R04`).
  3. `Ask side-chat` (`More Details`) — opens Zone 4's `Side-Chat` tab seeded with the exact quote + surrounding turn context (`R05`).
- **Ephemeral Selection Side-Chat (`R05`):** Runs an isolated auxiliary/selected-model Q&A thread (supports Stop, Retry, Copy, Save to Note) **without** appending messages to the main conversation's `ADR-049` history; closing discards cleanly unless explicitly saved to Notes.

---

## 5. Route Consolidation & Cross-Surface Boundaries

| Route | Horizon 0–1 State | Horizon 2–3 Target |
|---|---|---|
| **`/chat`** | Canonical calm chat + Horizon 0 fixes → Horizon 1 3-Zone Workbench (`Inspect`, `Canvas`, `Side-Chat`) | Absorbs Workspace Source Staging, Chat Macros, Agent Runs, Approvals, Ask-User, Diff Review, Terminal, Fleet |
| **`/chat/agent`** | Frozen (no new shell investment; link deprecation notice) | Redirects to `/chat?mode=agent` once Horizon 3 Workspace + Diff + Terminal land |
| **`/chat-workspace`** | Frozen (no new shell investment) | Source staging & chat macros fold into `/chat`; `/chat-workspace` redirects to `/chat?workspace=<id>` |
| **`/acp-playground`** | Preserved; add to `stage4-axe-high-risk-routes.spec.ts` | Remains separate operator protocol/diagnostics console under Advanced Self-Hosted |
| **`/chat-workflows`** | Preserved; repair `Continue to Chat` handoff to create real persisted `/chat?chat=<id>` | Remains separate structured-dialogue authoring studio |
| **Extension Sidepanel** | Preserves `useUiModeStore` / `ModeToggle` & compact layout (`ADR-096`) | Retains bounded expansion into full-page `/chat` (`F01`) while sharing headless hooks |
| **Home Control Center (`ADR-096` branch)** | When merged, align `ContinueWorkingPanel` (`?chat=<id>`), `CompanionsPanel` (guarded `ownerScope`, no URL prompt fallback), and `WorkspaceHubPanel` (`tldw:open-command-palette`) | Lossless entry into `/chat` |

---

## 6. Verification & Acceptance Criteria

- **Horizon 0 Gate (`TASK-15995`):** Zero Vitest regressions across WebUI shell, shared `/chat`, and Extension Sidepanel suites; `bun run typecheck` and `bun run lint:ui` pass; `backlog-py task normalize --check` passes; live browser inspection at `1440×900`, `1024×768`, and `390×844` passes in **both Dark and Light themes** (including offline Header/Sidebar rendering, high-contrast AntD Select/Modal popups, `1024px` non-overlapping rails, and `390px` touch targets + in-viewport Composer footer).
- **Horizon 1 Gate (per slice):** Failing-first unit/integration tests for each slice (`PlaygroundWorkbenchSlot`, 3-view Inspector, Attention/Manual Unread exclusion from Sync, Temporary promotion, Rewind cursor & draft restore, Selection Side-Chat isolation), bundle budget check (`<= 600KB` shell / `<= 900KB` route), and desktop/mobile Dark/Light Playwright + axe audit.
