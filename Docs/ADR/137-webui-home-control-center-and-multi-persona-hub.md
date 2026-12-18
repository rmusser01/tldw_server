# ADR-137: WebUI Home Control Center, Multi-Persona Roster, and WebUI/Sidepanel Divergence

**Status:** Accepted
**Date:** 2026-12-04
**Backfilled from:** not backfilled
**Decision owner:** User / WebUI architecture session
**Related task:** [TASK-16074](https://github.com/rmusser01/tldw_server/blob/dev/backlog/tasks/task-16074%20-%20Draft-ADR-137-for-WebUI-Home-Control-Center-Multi-Persona-Roster-and-WebUI-Sidepanel-Divergence.md)
**Related work:** `TASK-16074`, `TASK-16033`..`TASK-16039`

## Decision

Establish `/` as the canonical full-screen WebUI **Home Control Center** with an asymmetric desktop layout that deliberately diverges from the browser-extension sidepanel layout while sharing headless data/mutation hooks and atomic primitives; restore `/companion` as the **Companion Memory & Goals** spoke; scope Personalization opt-in strictly to derived companion features (never blocking Notifications, Automations, Reading/Notes, or Personas on Home); and manage multi-persona defaults (1 Global Default Persona + pinned role/workspace Personas) plus a single active floating shell Buddy directly from the Home Companions module.

## Context

The previous Companion Homepage shared one flat `CompanionHomeShell` layout across both the full-screen WebUI (`surface="options"`) and the narrow browser-extension sidepanel (`surface="sidepanel"`), rendered read-only 4-item preview cards with circular links to `/companion` (which duplicated `/`), orphaned the actionable `CompanionPage` workspace, gated Notification Triage on backend Personalization opt-in, duplicated entities across `Needs Attention`, `Resume Work`, `Goals / Focus`, and `Reading Queue`, and omitted Personas and Buddies entirely from the landing surface.

## Alternatives considered

| Option | Why rejected |
| --- | --- |
| Keep strict layout parity between WebUI and extension sidepanel | Constrains desktop (`1024px–1440px+`) to a single stacked card column with wasted horizontal whitespace, buried app discovery, and excessive scroll while still producing mobile/sidepanel bloat. |
| Redirect `/companion` to `/` and delete `CompanionPage` | Drops existing Goals CRUD, manual check-ins, Knowledge Cards provenance, reflections review, and companion purge/rebuild controls that belong in a dedicated deep workspace rather than crowding the landing screen. |
| Allow multiple simultaneous floating shell Buddies on desktop | Violates `PRODUCT.md` anti-references ("decorative agent mascots") and creates viewport clutter; a single floating shell Buddy managed from a multi-persona Home roster preserves calm focus while supporting 1–5+ Personas. |
| Gate the entire Home Control Center behind Personalization opt-in | Strips `/api/v1/notifications`, scheduled-task results, Reading/Notes continuation, and Persona management from every user whose server has Personalization disabled or unopted. |

## Consequences

- **Route ownership:**
  - `/` (`OptionIndex`) is canonical **Home** (Instance Control Center: Command Strip, Priority Advisory Slot, Action Center, Continue Working, Companions Roster + Quick-Ask, Workspace Hub, System Health).
  - `/companion` (`OptionCompanion`) renders **Companion Memory & Goals** (`CompanionPage` refactored to `DESIGN.md` semantic tokens) supporting `?section=` and `?id=` deep links from Home.
  - `/companion/conversation` (`OptionCompanionConversation`) loads `/api/v1/persona/catalog` so users can choose and switch Personas cleanly.
- **WebUI vs. Extension Sidepanel boundary:**
  - Headless hooks (`useHomeTriageStream`, `useHomeCompanions`, `useCompanionHomeData`, `useScheduledTaskHomeSignals`) and atomic UI rows/badges remain shared in `apps/packages/ui`.
  - Layout shells diverge: `surface="options"` renders `WebControlCenterLayout` (`lg:grid-cols-[minmax(0,1fr)_360px]`); `surface="sidepanel"` retains a compact capture-first single-column stack (`SidepanelHomeLayout`).
- **Personalization boundary:**
  - Personalization opt-in gates *only* derived companion capabilities (Reflections, Derived Goals, Knowledge Cards, Proactive Nudges). Core Home triage, Automations, Reading/Notes resume, Workspace Hub, and Personas operate independently.
- **Multi-Persona & Buddy ownership:**
  - Users have 1 Global Default Persona plus optional pinned role/workspace Personas (up to 4 displayed on Home + `"View all N in Persona Garden"`).
  - At most 1 floating shell Buddy (`client_slot=default`) is active at a time, toggled directly from Home Companions rows (`Pin as floating Buddy`) while advanced artwork-only attachment stays in `BuddyManagementModal`.
  - Home Companions embeds a 1-line Quick-Ask composer that hands off prompt + chosen Persona cleanly into `/chat` without overwriting unsaved drafts.

## Follow-up

- Phase 1 quick wins & shell cohesion: `TASK-16033`, `TASK-16034`
- Phase 2 Action Center & WebUI Control Center IA: `TASK-16035`, `TASK-16036`
- Phase 3 Multi-Persona Companions & `/companion` spoke: `TASK-16037`, `TASK-16038`
- End-to-end verification & live Playwright visual/a11y re-audit: `TASK-16039`
