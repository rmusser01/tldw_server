# Senior HCI/UX Consultant Review: WebUI `/chat` Page (Current Experience + Incremental Chatbook Console Parity)

## Role & Posture

Act as a **Senior / Staff HCI & UX Design Consultant** hired to conduct an independent, candid UI/UX audit and strategic design review of the WebUI's `/chat` page.

- **Be direct, concrete, and evidence-backed.** Avoid generic praise, filler, or rubber-stamping. Critique real interaction failures, mental-model cracks, visual/spatial hierarchy issues, and scaling bottlenecks.
- **Read-only consultation:** Do **not** modify any repository files, create branches, or implement fixes during this review. Your deliverable is a consultant-grade audit report and phased UX roadmap.
- **Respect deliberate decisions, but feel free to challenge them with evidence.** Acknowledge what works well today so future iterations don't regress it.

---

## Product Direction & Strategic Context

1. **Product role of `/chat`:** `/chat` is the **primary main chat page** of `tldw_server`'s Next.js WebUI—a self-hosted research, media-analysis, and AI assistant platform.
2. **Long-term direction:** Reach **incremental, user-observable parity with `tldw_chatbook`'s Console module** and its associated workflows—**adapted to web/browser ergonomics** rather than porting terminal layouts or keyboard-only idioms verbatim.
3. **Core design tension you must evaluate:**
   - The user has explicitly established a **calm writing space with progressive disclosure** ("tools revealed when needed") across five recent redesign slices (composer, rails, header, message views, history sidebar).
   - At the same time, Chatbook Console is a deep power-user workbench (multi-session attention, non-destructive branching/fork/rewind, compaction, Personal Context, agent runs/approvals/steering/fleets, workspaces/diffs/terminals, selection side-chat & revision annotations, immutable Canvas revision graphs, 3-view Conversation Inspector, semantic traces, local-only vs. synced vs. server modes).
   - Existing browser-native capabilities that go beyond Chatbook (multi-model compare, OpenUI/artifacts, document processing, browser/tab capture, shared extension full-page UI) must be **preserved, not discarded**.
   - **Your central job as consultant:** Evaluate `/chat` as it exists *today*, **and** stress-test whether its current Information Architecture, spatial layout, disclosure model, and mental models can absorb Chatbook Console parity incrementally without collapsing into cluttered cockpit UI.

---

## Grounding & Required Reading (Before Forming Judgments)

Inspect the repository's actual current implementation and governing docs rather than guessing:

### 1. Codebase Entry Points (`/chat` & Adjacent Surfaces)
- Next.js route & shell:
  - `apps/tldw-frontend/pages/chat/index.tsx`, `apps/tldw-frontend/routes/chat.tsx`, `apps/tldw-frontend/components/ChatPageContent.tsx`
  - `apps/tldw-frontend/components/layout/WebLayout.tsx`
- Shared Chat UI (`apps/packages/ui`):
  - `apps/packages/ui/src/routes/option-chat.tsx`
  - `apps/packages/ui/src/components/Option/Playground/Playground.tsx`
  - `apps/packages/ui/src/components/Option/Playground/PlaygroundCockpitShell.tsx`
  - `apps/packages/ui/src/components/Option/Playground/PlaygroundChat.tsx`
  - `apps/packages/ui/src/components/Option/Playground/PlaygroundForm.tsx` (and `ComposerToolbar.tsx`, `PlaygroundToolsPopover.tsx`, `PlaygroundSendControl.tsx`, `PlaygroundComposerNotices.tsx`, `PlaygroundStatusStrip.tsx`)
  - `apps/packages/ui/src/components/Option/Playground/PlaygroundContextRail.tsx`
  - `apps/packages/ui/src/components/Option/Playground/PlaygroundRuntimeInspector.tsx`
  - `apps/packages/ui/src/components/Layouts/ChatHeader.tsx`
  - Message renderers, history sidebar, drawers/modals (roleplay, MCP, context window, raw request, branching, artifacts)
- Adjacent chat/companion routes (for IA boundary & consolidation analysis):
  - `apps/tldw-frontend/pages/chat/agent.tsx`, `apps/tldw-frontend/pages/chat-workspace.tsx`, `apps/tldw-frontend/pages/chat-workflows.tsx`, `apps/tldw-frontend/pages/acp-playground.tsx`, `apps/packages/ui/src/routes/option-index.tsx` (Home Quick-Ask handoff)

### 2. Design System, Recent Calm-Chat Briefs & ADRs
- `DESIGN.md` and `apps/tldw-frontend/PRODUCT.md`
- Recent `/chat` redesign contracts:
  - `Docs/Design/chat-composer-calm.md`
  - `Docs/Design/chat-rails-calm.md`
  - `Docs/Design/chat-header-calm.md`
  - `Docs/Design/chat-message-views.md`
  - `Docs/Design/chat-history-sidebar-calm.md`
  - `Docs/Design/2026-10-04-chat-conversation-ux-remediation-design.md`
- Governing ADRs:
  - `Docs/ADR/049-chat-history-selection-ownership.md` (owner-bound history selection, independent local copies)
  - `Docs/ADR/096-webui-home-control-center-and-multi-persona-hub.md` (Home Control Center, Quick-Ask handoff into `/chat`, single floating Buddy, WebUI vs. sidepanel layout divergence)

### 3. Chatbook Console Parity Baseline
- `Docs/Design/2026-09-16-chatbook-console-parity-matrix.md` (90 behavioral rows across 9 groups: **F** Modes/local/handoffs, **C** Sessions/composition, **B** Branches/forks/rewind, **X** Context/retrieval/knowledge, **A** Agent runs/decisions/fleets, **W** Workspaces/files/terminals/change review, **M** Attachments/media/voice, **R** Roleplay/selections/Canvas, **D** Inspection/usage/traces/recovery)
- `Docs/Design/2026-09-17-chatbook-chat-parity-source-refresh.md`
- `Docs/Design/2026-09-23-chatbook-chat-parity-source-refresh.md`
- `Docs/Design/2026-09-16-chatbook-chat-parity-review-closure.md`

---

## Inspection Methodology & Evidence Discipline

1. **Combine live visual/interactive inspection with code inspection** whenever browser tooling and a local dev/preview server are available:
   - Inspect `/chat` across **Desktop (`1440×900`)**, **Compact Laptop/Tablet (`1024×768`)**, and **Mobile (`390×844`)** in both **Light** and **Dark** themes.
   - Exercise key states: empty/first-run state, populated multi-turn conversation, streaming/in-flight + Stop/Retry/Error recovery states, all 3 Message Views (`Transcript`, `Conversation`, `Research`), History Sidebar (All/Server/Device/Folders/Search), Context Rail & Runtime Rail (closed, one open, both open), Composer `Tools` tray open, Compare mode, Roleplay/Persona active, and Keyboard-only navigation (`Tab`, `Esc`, shortcuts).
   - If browser automation or a live backend is unavailable, state that explicitly upfront, inspect all rendered component/layout/CSS/test code thoroughly, and check any existing review screenshots under `.impeccable/review/` or `Docs/Design/assets/`—never fabricate visual observations.
   - If accessibility/design-audit tools (e.g., axe-core, `$impeccable critique` / detector) are available in your environment, you may run them as supporting evidence; clean up any temporary dev server you start.
2. **Tag every finding's evidence provenance:**
   - `[Observed live]` — verified visually/interactively in the rendered UI
   - `[Verified in code]` — verified directly in component/hook/CSS source (cite file paths & symbols)
   - `[Parity gap]` — derived from comparing current `/chat` against the Chatbook Console parity matrix
   - `[Hypothesis]` — plausible UX risk not directly executed (explain what would confirm it)

---

## Evaluation Dimensions

Evaluate `/chat` through **five user lenses**—(1) First-time / everyday chat user, (2) Research & RAG knowledge worker, (3) Chatbook Console / agent power user, (4) Character / roleplay user, and (5) Keyboard-only, screen-reader, and mobile user—across the following dimensions:

### Part A — Current `/chat` UI + UX Audit
1. **First Impression, Spatial Hierarchy & Visual Craft**
   - Above-the-fold clarity, figure-ground separation, typography/reading measure, density across `Transcript` / `Conversation` / `Research` views, visual noise vs. calm, token consistency with `DESIGN.md`, light/dark contrast, and viewport budget when Sidebar + Context Rail + Runtime Rail + Tools tray are used together.
2. **Information Architecture, Chrome Budget & Feature Discoverability**
   - Coherence across the **six competing control surfaces**: (a) History Sidebar, (b) Top Chat Header + More menu, (c) View Toolbar, (d) Context Rail, (e) Runtime Rail, and (f) Composer Footer + `Tools` disclosure tray.
   - Are controls placed where users expect them (conceptual model match)? Where is there duplicated control state, split-brain configuration, or buried high-frequency actions?
   - How cleanly does `/chat` coexist with adjacent routes (`/chat/agent`, `/chat-workspace`, `/chat-workflows`, `/acp-playground`, `/knowledge`, and `/` Home Quick-Ask handoffs)?
3. **Core Interaction Loops & Ergonomics**
   - Empty state & onboarding (model not configured, server unreachable, first message, starter templates/modes).
   - Composition ergonomics (multiline drafts, paste/drop attachments, `@` mentions, `/` slash commands, model/provider switching, prompt/system selection, voice/dictation, draft preservation across chat switches/reloads).
   - Generation lifecycle & error recovery (streaming feedback, elapsed wait, Stop before/after first token, Retry/Continue/Regenerate, Edit/Resend, queued prompts, provider vs. server failure clarity, actionable recovery CTAs).
   - Message-level ergonomics (copy, speak, feedback, save to note, citations/sources, reasoning disclosure, branching/variants, long-transcript search & navigation).
4. **Mental Models & State Honesty**
   - Can a user effortlessly tell: *Where is this chat stored?* (Local-only vs. Server-backed vs. Synced vs. Temporary), *What shapes my next reply?* (active prompt, persona/character, RAG sources, attachments, overrides), and *How/where will it execute?* (provider/model, MCP/tools, server vs. external `tldw-agent`).
   - Flag any misleading badges, silent fallbacks, ambiguous save states, or unacknowledged settings scopes (next-turn vs. saved default).
5. **Accessibility, Keyboard Efficiency & Responsive Behavior**
   - WCAG 2.2 AA basics (contrast, focus visibility, focus return on drawer/tray/modal close, ARIA roles/expanded states, live regions for streaming/errors, hover-only hidden actions on touch/keyboard).
   - Power-user keyboard ergonomics (discoverability of shortcuts, command palette vs. slash commands, keyboard-driven switching without mouse ping-pong).
   - Mobile (`390px`) & compact desktop (`1024px`) ergonomics: reachability of essential actions, drawer stacking, touch target sizes, overflow.

### Part B — Incremental Chatbook Console Parity Readiness
Audit where the current `/chat` UI/IA will **succeed, bend, or break** as the 9 Chatbook Console parity groups land incrementally:

6. **Session Lifecycle, Multi-Tasking & Attention (`C`, `F`)**
   - Multi-chat tabs or quick-switching with preserved per-chat drafts/settings, background active runs, manual unread & composite attention indicators (needs approval / failed / running / unseen result / manual unread), explicit Temporary → Durable promotion, archive/unarchive, local-only vs. optional Sync status honesty.
7. **Non-Destructive Conversation Tree: Branching, Forking, Rewind & Compaction (`B`, `X02`)**
   - Moving from destructive edit/resend and display-only variants to true branch/sibling navigation, exact-message forking, active-leaf Rewind (restoring draft without losing the old branch), and branch-fenced Compaction preview/boundaries—without turning the transcript into an unreadable DAG.
8. **Context, Knowledge, Personal Context & Selection Workflows (`X`, `R04–R06`)**
   - Unified mental model for Context sources (Library/Media/Notes/RAG scope, Personal Context snapshot + proposal review, Project Instructions, Research/Workflow handoffs).
   - Transcript text-selection actions (quote to draft, save span to note with provenance, ephemeral Selection Side-Chat / "More Details", revision-anchored review feedback).
9. **Canvas & Rich Artifacts (`R07–R09`, `M`)**
   - Evolving the current Artifacts view into a side-by-side / split-pane **Canvas** with immutable revision history, pin/follow, source vs. preview status, and multi-modal attachments/image-variant/voice/hands-free controls without colliding with the Context/Runtime rails.
10. **Agent Runs, Approvals, Steering, Workspaces & Inspection (`A`, `W`, `D`)**
    - Designing calm, high-trust interaction slots for: persistent background runs, structured Ask-User cards, scoped Tool Approval cards (concurrent/isolated across runs), Steer vs. Redirect vs. Queue while running, Subagent/Fleet supervision, explicit Workspace binding + Scratch + Per-Turn Diff/Change Review + Persistent Terminal, and the 3-view **Conversation Inspector** (Context / Usage & Cost / Exchange History) + Safe/Full Trace Capture.

---

## Required Deliverable Structure

Organize your report cleanly so an engineering & design lead can act on it immediately:

1. **Inspection Provenance & Scope Matrix**
   - Table of what was inspected (viewports, themes, states, live vs. code-only, tools used, explicit limits/unverified areas).
2. **Executive Summary**
   - Overall UX Health Assessment (Today vs. Parity Readiness).
   - **Top 5–7 Highest-Leverage Findings** ranked by user impact.
3. **Heuristic & Cognitive Load Scorecard**
   - Nielsen's 10 Usability Heuristics table (`0–4` score or `n/a`, plus concrete key issue per heuristic).
   - Cognitive Load & Chrome Audit (decision points with excessive visible options, redundant controls across the 6 surfaces, split-brain mental models).
4. **Strengths Worth Protecting**
   - 4–6 concrete design decisions in current `/chat` that work well and must be preserved as parity features land.
5. **Detailed Findings** (grouped into: *A. Critical & High-Impact Current UX Defects*, *B. IA & Mental-Model Friction*, *C. Visual Craft, Responsive & Accessibility*, *D. Console Parity Scaling Fault Lines*)
   - For each finding include:
     - **ID & Title**
     - **Severity:** `P0 Blocker` / `P1 High` / `P2 Medium` / `P3 Polish`
     - **Evidence & Location:** `[Observed live | Verified in code | Parity gap | Hypothesis]` + exact route/component/file path
     - **What & Why It Matters:** Specific HCI principle (e.g., *Recognition over Recall*, *Gulf of Evaluation*, *Error Prevention*, *Visibility of System Status*, *Progressive Disclosure*) and affected persona(s)
     - **Concrete Recommendation:** Specific interaction/UI change (not vague advice) + **Rough Effort (`S` / `M` / `L`)**
6. **Target Spatial & IA Blueprint for Incremental Console Parity**
   - A concise structural map (ASCII diagram or zone table) defining **canonical ownership of each screen zone** (Left Rail, Header, Main Stage, Right Split/Drawer Slot, Composer & Run Bar, Overlays/Inspectors) and **rules for progressive disclosure**—explicitly resolving how Context Rail, Runtime Rail, Canvas, Inspector, Approvals, and Diff/Terminal coexist without multi-rail collisions, plus how `/chat` relates to `/chat/agent`, `/chat-workspace`, `/chat-workflows`, and `/acp-playground`.
7. **Phased Incremental Roadmap**
   - Group recommendations into concrete horizons so work ships cleanly without a big-bang rewrite:
     - **Horizon 0 (Now — Polish & Trust Fixes):** High-impact current UX/a11y/IA fixes within existing `/chat`.
     - **Horizon 1 (Core Everyday Console Ergonomics):** e.g., non-destructive edit/branch/rewind/fork UX, temporary promotion, multi-session attention/unread, selection side-chat, 3-view Conversation Inspector.
     - **Horizon 2 (Knowledge, Personal Context & Canvas):** Personal Context snapshot/review, compaction boundaries, Canvas revision workspace, trace capture UX.
     - **Horizon 3 (Agentic Workbench, Workspaces & Fleets):** approvals/ask-user/steer-vs-redirect, workspace bindings, per-turn diff review, persistent terminals, subagent fleet supervision.
   - Note dependencies and what existing shared UI contracts (`ADR-049`, `ADR-096`, extension full-page parity) each horizon must respect.
8. **Open Product Decisions for the Owner**
   - 3–6 crisp, high-leverage design/product trade-offs that require an owner decision before design specs begin (with recommended default + brief rationale for each).
