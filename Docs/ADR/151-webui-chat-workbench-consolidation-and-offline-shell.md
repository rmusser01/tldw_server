# ADR-151: WebUI `/chat` 3-Zone Workbench Consolidation, `Casual / Pro` Retirement, Route Boundaries, and Offline Self-Hosted Shell

**Status:** Accepted
**Date:** 2026-12-04
**Backfilled from:** not backfilled
**Decision owner:** User / WebUI `/chat` HCI/UX architecture review
**Related task:** [TASK-15990](https://github.com/rmusser01/tldw_server/blob/dev/backlog/tasks/task-15990%20-%20Draft-ADR-097-and-consolidated-Horizon-0-1-WebUI-chat-workbench-design-spec.md)
**Related spec/plan:** `Docs/Design/2026-12-04-chat-workbench-horizon-0-1-design.md` (`TASK-15990..TASK-15995`)

## Decision

Establish WebUI `/chat` as a **3-zone adaptive workbench** consisting of **1 Left Navigation Rail** (with a pinned `Needs Attention / Active Runs` section plus `⌘K` quick-switching as the canonical web multi-session pattern), a guaranteed-width **Center Conversation Stage**, and **1 Mutually-Exclusive Right Workbench Slot** (retiring the separate Left Context + Right Runtime dual-rail pattern from `TASK-13924` starting in Horizon 1); **retire the sidebar-footer `Casual / Pro` mode switch on `/chat`** in favor of `Message view` (`Transcript` / `Conversation` / `Research`), collapsible Workbench state, and an explicit developer-tools preference (`CHAT_DEVELOPER_TOOLS_SETTING`); **fold `/chat/agent` and `/chat-workspace` into `/chat`** (as workspace-bound Agent and Source-Staging modes across Horizons 2–3) while keeping `/acp-playground` as an operator protocol debugger and `/chat-workflows` as a structured-dialogue studio with a repaired `/chat` handoff; and **keep `ChatHeader` and `ChatSidebar` mounted on `/chat` when `!isAuthenticated` in self-hosted/offline states** so users retain read-only access to `"On this device"` history and theme controls, reserving shell hiding strictly for `/login`, `/setup`, signed-out multi-user gates (`requiresLogin`), and unauthenticated hosted sessions.

## Context

An independent HCI/UX and Chatbook Console parity audit of `/chat` (2026-12-04) identified structural collisions that prevent `/chat` from absorbing the 90-row Chatbook Console parity matrix (`F`, `C`, `B`, `X`, `A`, `W`, `M`, `R`, `D`) while preserving the calm writing space established by the five calm-chat redesign slices:

1. **Four-panel horizontal exhaustion:** Allowing `ChatSidebar` (`260px`), `PlaygroundContextRail` (`220–280px`), `PlaygroundRuntimeInspector` (`240–300px`), and `ArtifactsPanel` (`36%`, min `280px`) to open simultaneously crushes the center chat stage at `1024×768` (observed live: model picker compressed to `18px`, toolbar and composer controls overlapping) and leaves no collision-free home for Canvas revision graphs, the 3-view Conversation Inspector, per-turn diff review, persistent terminals, Selection Side-Chat, or subagent fleets.
2. **Split-brain `Casual / Pro` semantics:** Stranding a global `Mode: Casual | Pro` toggle at the bottom of `ChatSidebar` caused silent destructive clicks on active Composer context chips in Pro vs. drawer opens in Casual, `display: none` hover-only message actions in Casual, and diverging button shapes — duplicating density control already served cleanly by `Message view` and progressive disclosure.
3. **Fragmented adjacent chat routes:** `/chat/agent` (`SidepanelAgent`) is orphaned from navigation with broken diff/terminal capture and a dead Settings button; `/chat-workspace` shares `useStoreMessageOption` with `/chat` while omitting a model selector and conversation header controls.
4. **Offline shell lockout:** `apps/tldw-frontend/pages/_app.tsx` hid both `ChatHeader` and `ChatSidebar` whenever `!isAuthenticated`, locking self-hosted/offline users out of `"On this device"` local chat history (`D7 §8 Q1`, parity `F02`), theme controls, and the skip-to-main-content link.
5. **Multi-session vertical chrome budget:** Adding an always-on horizontal session tab bar above the transcript on top of browser tabs, `ChatHeader`, and the View Toolbar would erode the calm reading space.

## Alternatives considered

| Option | Why rejected |
| --- | --- |
| Keep separate Left Context + Right Runtime rails (`TASK-13924`) alongside `ArtifactsPanel` and add new drawers for Diffs/Terminals/Canvas | Already overflows at `1024px` (`18px` model picker live; `24px` center column with all 4 panels) and creates competing edge-restore handles (`Runtime` `z-50` covering `Artifacts` `z-40`). |
| Keep `Casual / Pro` globally on `/chat` and patch individual inconsistencies | Preserves six orthogonal mode axes (`Casual/Pro`, `Cockpit/Focus`, `Standard/Character`, `Transcript/Conversation/Research`, `Saved/Temporary`, `V1/V3/V5`), keeps a critical mode switch hidden inside a collapsible sidebar, and doubles composer/message testing surface. |
| Maintain `/chat/agent` and `/chat-workspace` as independent parallel chat shells | Splits engineering polish across 3 competing chat implementations sharing or duplicating state, leaving `/chat-workspace` without a model picker and forcing users to switch pages to move from discussion to workspace-bound agent execution. |
| Hide `ChatHeader` and `ChatSidebar` whenever `!isAuthenticated` on all routes | Violates D7 §8 Q1 offline read-only access to cached/local conversations and blocks local-only Chatbook Console parity (`F02`) and theme switching when a self-hosted server is unreachable or unconfigured. |
| Add an always-on horizontal in-app chat tab strip above the transcript | Duplicates native browser tabs (`?chat=<id>`) and consumes an additional `36–40px` chrome row above every conversation, undermining the calm writing direction. |

## Consequences

- **Spatial architecture (Horizon 0 → Horizon 1):**
  - Horizon 0 immediately enforces responsive mutual exclusion at `1024px` (`>= 520px` center-stage floor), removes the colliding right-edge Artifacts expand handle, single-mounts cockpit rails, and shifts mobile panels to dismissible bottom sheets.
  - Horizon 1 replaces the separate Context and Runtime rails plus standalone `ArtifactsPanel` with a single **Zone 4 Right Workbench Slot** (`340–480px`, closed by default, expandable up to `50%` on desktop, single-mount overlay sheet `<1024px`) hosting mutually exclusive tabs: `Inspect` (`Context` / `Usage & Cost` / `Exchange History`), `Canvas`, `Side-Chat`, and in Horizons 2–3 `Changes`, `Terminal`, and `Fleet`.
- **Mode simplification & Extension Sidepanel preservation:**
  - `ModeToggle` is removed from `ChatSidebar` and legacy `Option/Sidebar`; `/chat` components derive density and developer visibility from `Message view` (`CHAT_MESSAGE_VIEW_SETTING`) and `CHAT_DEVELOPER_TOOLS_SETTING` (`chatDeveloperTools`, default `false`).
  - `useUiModeStore` and `ModeToggle` remain intact for Extension Sidepanel (`Sidepanel/Chat/*`) until a dedicated sidepanel decision supersedes them, matching `ADR-096`'s deliberate WebUI/sidepanel divergence model.
- **Route consolidation:**
  - `/chat` is the single canonical conversation and workbench surface.
  - `/chat/agent` and `/chat-workspace` will be folded into `/chat` (workspace-bound Agent and Source-Staging/Macro modes across Horizons 2–3) and reduced to compatibility redirects once feature parity lands.
  - `/acp-playground` remains a separate operator protocol/diagnostics console under Advanced Self-Hosted tools; `/chat-workflows` remains a separate structured-dialogue authoring studio whose run completion hands off cleanly into persisted `/chat?chat=<id>` conversations.
- **Offline self-hosted shell contract:**
  - `pages/_app.tsx` mounts `ChatHeader` and `ChatSidebar` on `/chat` whenever `authResolved && !requiresLogin && !isHostedTldwDeployment()` even if `!isAuthenticated` (self-hosted offline/unconfigured). `/login`, `/setup`, `requiresLogin` (signed-out multi-user), and unauthenticated hosted deployments continue hiding shell navigation.
- **Multi-session attention default:**
  - `ChatSidebar` owns a pinned `Needs Attention / Active Runs` section (priority: `Needs approval` > `Blocked/Failed` > `Running` > `Unseen result` > profile-local non-synced `Manual unread`) paired with `⌘K` quick-switching.
- **Co-governing ADRs (unchanged):**
  - `ADR-049` continues to govern owner-bound history selection and independent local copies.
  - `ADR-050` continues to govern native fork receipts/tombstones and workspace close fences (public native fork UI stays gated on H2 asset lifecycle and multi-image reopen readiness).
  - `ADR-096` continues to govern the `/` Home Control Center, Quick-Ask non-clobbering handoff, single floating shell Buddy, and WebUI/sidepanel layout divergence.

## Follow-up

- Consolidated Horizon 0 + Horizon 1 Design Spec: `Docs/Design/2026-12-04-chat-workbench-horizon-0-1-design.md` (`TASK-15990`)
- Horizon 0A (Offline shell & `WebLayout` stability): `TASK-16075`
- Horizon 0B (AntD v6 dark portals, semantic Tailwind tokens & WCAG AA contrast): `TASK-15992`
- Horizon 0C (`1024px`/mobile layout safety, touch targets, keyboard & ARIA): `TASK-15993`
- Horizon 0D (`Casual / Pro` retirement on `/chat`, composer consolidation, state honesty & `ArtifactsPanel`): `TASK-15994`
- Horizon 0E (Automated verification & live multi-viewport Dark/Light audit): `TASK-15995`
