# Senior HCI/UX Consultant Review: WebUI `/watchlists` Page (Monitoring, Reading/Triage, Alerts & Briefings)

## Role & Posture

Act as a **Senior / Staff HCI & UX Design Consultant** hired to conduct an independent, candid UI/UX audit and strategic design review of the WebUI's `/watchlists` page.

- **Be direct, concrete, and evidence-backed.** Avoid generic praise, filler, or rubber-stamping. Critique real usability friction, concept sprawl, visual/spatial hierarchy issues, workflow dead ends, and scaling bottlenecks.
- **Read-only consultation:** Do **not** modify any repository files, create branches, or implement fixes during this review. Your deliverable is a consultant-grade audit report, target IA blueprint, and phased UX roadmap.
- **Respect deliberate engineering/UX contracts, but challenge them where evidence warrants.** Acknowledge what works well today so future iterations don't regress it.

---

## Product Direction & Strategic Context

1. **Product role of `/watchlists`:** `/watchlists` is `tldw_server`'s recurring content-monitoring, feed triage, alerting, and briefing workbench. It lets users organize **Watchlists** (monitoring workspaces across `General`, `News`, and `CTI / OSINT` domains), track **Feeds/Sources** (RSS, websites, scrape rules, forums, arXiv, OPML, WebSub), schedule **Monitors/Jobs** with filters & include-gating, inspect **Activity/Runs**, triage **Updates/Items** (with story grouping, saved views, and "Chat about article" handoff), manage **Alerts & Alert Rules** (keyword/regex/entity/IOC/CVE), generate evidence-backed **Reports & Audio Briefings**, and customize output **Templates**.
2. **Core UX tension you must evaluate:**
   - `/watchlists` serves **three very different cadences and personas on one page**:
     1. **Daily Reader / Researcher** — wants a calm morning loop: check Latest Briefing (text or audio) → scan grouped Updates/Stories → read, star/save, or send to `/chat` → clear Alerts.
     2. **CTI / OSINT / Investigative Analyst** — manages multiple prioritized Watchlist containers, crafts IOC/CVE/entity/regex alert rules, tracks Claim Clusters, and generates evidence-backed reports with weak-evidence warnings.
     3. **Pipeline Operator / Power User** — imports OPML catalogs, tunes scrape rules, include-gating filters, and cron schedules, diagnoses partial runs & auto-paused/backoff feeds, and authors Jinja/visual briefing templates.
   - **Your central job as consultant:** Evaluate `/watchlists` as it exists *today*—specifically whether its Information Architecture, vocabulary, progressive-disclosure layout, reader ergonomics, and cross-page handoffs let each cadence feel effortless, or whether database concepts, operator plumbing, and competing navigation layers create cognitive overload.

---

## Grounding & Required Reading (Before Forming Judgments)

Inspect the repository's actual current implementation and governing docs rather than relying on older audit plans:

### 1. Codebase Entry Points (`/watchlists` & Adjacent Surfaces)
- Next.js route & shared shell:
  - `apps/tldw-frontend/pages/watchlists.tsx`
  - `apps/packages/ui/src/routes/option-watchlists.tsx` (URL sync, deep-linking, tab aliases: `sources→feeds`, `jobs→monitors`, `runs→activity`, `items→updates`, `outputs→reports`)
  - `apps/packages/ui/src/components/Option/Watchlists/WatchlistsPlaygroundPage.tsx` (container shell, `WatchlistSwitcher`, `AllWatchlists`, 5 primary tabs vs. `"Show all views"` flat mode, `WatchlistsHealthBar`, Settings drawer, Help/shortcuts modal, Command Palette, guided tour, mobile nav)
- Core tab & workflow modules (`apps/packages/ui/src/components/Option/Watchlists/`):
  - `SetupWizard/WatchlistSetupWizard.tsx` (onboarding wizard)
  - `OverviewTab/OverviewTab.tsx`, `LatestBriefing.tsx`, `PipelineWizard.tsx`
  - `SourcesTab/SourcesTab.tsx`, `SourceFormModal.tsx`, `GroupsTree.tsx`, `SourceHealthSummary.tsx`, `SourcesBulkImport.tsx`, `SourceSeenDrawer.tsx`
  - `JobsTab/JobsTab.tsx`, `JobFormModal.tsx`, `FilterBuilder.tsx`, `SchedulePicker.tsx`, `ScopeSelector.tsx`, `JobPreviewModal.tsx`
  - `ItemsTab/ItemsTab.tsx` (reader, triage, smart counts, saved views, story grouping, bulk actions, chat handoff), `items-utils.ts`
  - `RunsTab/RunsTab.tsx`, `RunDetailDrawer.tsx`, `RunSourceResults.tsx`
  - `AlertsTab/AlertsTab.tsx` (content alerts + keyword/descriptor/classification/entity/IOC/CVE/regex rules)
  - `OutputsTab/OutputsTab.tsx`, `OutputPreviewDrawer.tsx`, `ReportBuilderDrawer.tsx`, `ReportEvidencePanel.tsx`
  - `TemplatesTab/TemplatesTab.tsx`, `VisualComposerPane.tsx`, `TemplateCodeEditor.tsx`, `TemplatePreviewPane.tsx`, `FlowCheckDiffPanel.tsx`
  - `SettingsTab/SettingsTab.tsx` (defaults/retention + Claim Cluster subscriptions per monitor)
  - `shared/` (`AllWatchlists.tsx`, `WatchlistSwitcher.tsx`, `WatchlistSubViews.tsx`, `WatchlistsHealthBar.tsx`, `WatchlistsMobileNavigation.tsx`, `WatchlistsCommandPalette.tsx`, `AudioProviderNotice.tsx`)
- State, services & handoffs:
  - `apps/packages/ui/src/store/watchlists.tsx`
  - `apps/packages/ui/src/services/watchlists.ts`, `watchlists-overview.ts`, `watchlists-stream.ts`
  - `apps/packages/ui/src/services/tldw/watchlist-chat-handoff.ts`
- Adjacent routes (for ecosystem & IA boundary analysis):
  - `apps/tldw-frontend/pages/reading.tsx` (Reading List / highlights / Pocket-Instapaper)
  - `apps/tldw-frontend/pages/collections.tsx`, `apps/tldw-frontend/pages/sources/new.tsx`, `apps/tldw-frontend/pages/scheduled-tasks.tsx`, `apps/tldw-frontend/pages/notifications.tsx`
  - `apps/tldw-frontend/pages/admin/watchlists-runs.tsx`, `apps/tldw-frontend/pages/admin/watchlists-items.tsx`
  - `apps/packages/ui/src/routes/option-index.tsx` (Home Control Center / Action Center) & `/chat`

### 2. Governing Architecture, Design Tokens & Recent Contracts
- `DESIGN.md`
- `Docs/Architecture/watchlists.md` (pipeline, 304/429/backoff, include-gating, briefing stage machine, verified gotchas including unmounted legacy `watchlist_alert_rules.py` and filtered/duplicate items in `scraped_items`)
- `Docs/ADR/109-watchlists-partial-runs.md` (4 terminal states: `succeeded`, `partial`, `failed`, `cancelled`; `partial` still briefs, displays as warning, lists per-source outcomes)
- `Docs/ADR/116-watchlists-feed-auto-pause.md` (feeds auto-pause after 10 consecutive unreachable checks as `paused:<code>`; surfaced in Needs Attention & Feed health; excluded from poisoning later runs as `partial` unless all feeds are paused)
- `tldw_Server_API/app/api/v1/endpoints/watchlists.py` (to spot backend capabilities partially surfaced or unsurfaced in the UI)
- Optional background context: `Docs/Product/Watchlists/Watchlist_PRD.md`, `Docs/Product/Watchlists-UX-PRD.md`

---

## Inspection Methodology & Evidence Discipline

1. **Combine live visual/interactive inspection with code inspection** whenever browser tooling and a local dev/preview server are available:
   - Inspect `/watchlists` across **Desktop (`1440×900`)**, **Compact Laptop/Tablet (`1024×768`)**, and **Mobile (`390×844`)** in both **Light** and **Dark** themes.
   - Exercise key states & journeys:
     - First-run / zero-Watchlist empty state → creating a Watchlist & first feed/monitor
     - Switching between `All Watchlists` and a selected Watchlist
     - `Overview` (Latest Briefing, Needs Attention, Quick/Pipeline setup, Audio briefing readiness)
     - `Feeds` & `Monitors` sub-views (adding/testing a source, OPML import, health/auto-paused feed recovery, filter builder, schedule picker)
     - `Updates` & `Activity` sub-views (story grouping, saved views, reading/triaging items, bulk actions, Chat-about-article handoff, partial-run detail drawer with per-source results)
     - `Alerts` (creating an alert rule, triaging triggered alerts)
     - `Reports` & `Templates` sub-views (Report Builder, Evidence Panel, Output Preview, audio playback/download, Visual Composer vs. Code Editor)
     - `Settings` drawer (defaults, Claim Cluster subscriptions), Help (`?`) modal (`Show all views` toggle), Command Palette (`.`), and keyboard-only navigation (`Tab`, `Esc`, `1–5`, `N`, `R`, `/`, `?`).
   - If browser automation or a live backend is unavailable, state that explicitly upfront, inspect all rendered component/layout/CSS/test code thoroughly, and check any existing audit captures under `apps/tldw-frontend/ux-audit-v3/screenshots/`—never fabricate visual observations.
   - If accessibility/design-audit tools (e.g., axe-core, `$impeccable critique` / detector) are available, use them as supporting evidence; clean up any temporary dev server you start.
2. **Tag every finding's evidence provenance:**
   - `[Observed live]` — verified visually/interactively in the rendered UI
   - `[Verified in code]` — verified directly in component/hook/CSS/API source (cite file paths & symbols)
   - `[Backend-UI gap]` — capability present in `watchlists.py` / architecture docs but missing, buried, or mismatched in UI
   - `[Hypothesis]` — plausible UX risk not directly executed (explain what would confirm it)

---

## Evaluation Dimensions

Evaluate `/watchlists` through **five user lenses**—(1) First-time user setting up their first daily digest, (2) Daily reader/researcher triaging updates & briefings, (3) CTI/OSINT analyst managing multiple Watchlists, alert rules & evidence reports, (4) Power operator managing 50–200+ feeds, filters & custom templates, and (5) Keyboard-only, screen-reader, and mobile user—across these dimensions:

### 1. Conceptual Model, Taxonomy & Information Architecture
- **Entity & mental-model clarity:** Users encounter *Watchlists*, *Feeds/Sources*, *Groups/Tags*, *Monitors/Jobs*, *Activity/Runs*, *Updates/Items*, *Stories*, *Saved Views*, *Alerts/Rules*, *Claim Clusters*, *Reports/Outputs/Briefings*, and *Templates*. Is this hierarchy immediately intuitive, or do backend nouns and overlapping terms leak through?
- **Navigation architecture critique:** Evaluate the layered nav stack:
  - `WatchlistSwitcher` (with `"All Watchlists"` + catalog pagination)
  - 5 primary tabs (`Overview`, `Feeds`, `Alerts`, `Updates`, `Reports`) with secondary `WatchlistSubViews` toggles (`Feeds|Monitors`, `Updates|Activity`, `Reports|Templates`)
  - Settings tucked into a header gear Drawer (holding Claim Cluster subscriptions!)
  - `"Show all views"` flat-tab toggle buried inside the **Help (`?`) modal** (plus any leftover IA experiment / task-view controls)
  - Persistent `WatchlistsHealthBar` on non-Overview tabs
  - Mobile grouped drawer (`WatchlistsMobileNavigation`)
  - Does this reduce cognitive load or create navigation hide-and-seek and redundant status chrome?
- **Ecosystem boundaries & cross-app continuity:** How clear is the boundary between `/watchlists` and `/reading` (Reading List), `/collections`, `/sources`, `/scheduled-tasks`, `/notifications`, `/` Home (Action Center / Continue Working), `/chat` ("Chat about article"), and `/admin/watchlists-*`? Where do users lose context or face duplicated concepts?

### 2. Onboarding, Setup & First-Time-to-Value
- Compare all creation paths: empty-state `"Create Watchlist"` modal (metadata-only) vs. `WatchlistSetupWizard` vs. `PipelineWizard` (in Overview) vs. manual Feed + Monitor creation vs. OPML bulk import.
- How fast and obvious is the path from zero → first validated feed → first real update → first generated briefing? Where are dead ends, premature jargon (cron, include-gating, scrape rules, domain/priority), or redundant wizards?

### 3. Daily Reading, Triage & Consumption Ergonomics (`Overview`, `Updates`, `Alerts`)
- Benchmark `Updates` (`ItemsTab.tsx`) against best-in-class feed readers and research inboxes (Feedly, Inoreader, Readwise Reader, NetNewsWire):
  - List/split-pane/reader ergonomics, typography & reading comfort, story-grouping clarity vs. flat chronological stream.
  - Speed of triage: unread/read/archive/star, bulk actions, keyboard triage (e.g., `j`/`k`/mark-read), smart filters & saved views discoverability.
  - Signal vs. noise: how are `filtered` / `duplicate` / `error` rows in `scraped_items` separated from readable articles?
  - Actionability: saving to Reading List/Notes, "Chat about article" handoff fidelity (preserving draft safety and article context), and Alert triage → jump to item/source.
- Evaluate `Overview` & `LatestBriefing`: does it genuinely serve as a calm "morning briefing & triage dashboard," or is it crowded with setup widgets and operational stats?

### 4. Monitoring Configuration, Health & Error Recovery (`Feeds`, `Monitors`, `Activity`)
- **Feed management & health (`ADR-116`):** Adding/testing sources (live preview), OPML preflight & import, Groups tree vs. Tags, backoff/304/429/auto-paused (`paused:<code>`) visibility, and one-click recovery/resume.
- **Monitor/Job authoring:** `ScopeSelector`, `FilterBuilder` (especially include-gating precedence: job > org > env, and regex/keyword testing), `SchedulePicker` (human-readable vs. cron, next-run clarity), and `JobPreviewModal`.
- **Run diagnostics & honesty (`ADR-109`):** Are the 4 terminal states (`succeeded`, `partial`, `failed`, `cancelled`) visually unambiguous everywhere? Do `RunDetailDrawer` and `RunSourceResults` let a user diagnose *which* feed failed and fix it in one click, without exposing raw internal logs by default? Are live run progress, cancellation, and stalled-run warnings trustworthy?

### 5. Briefings, Evidence-Backed Reports, Audio & Templates (`Reports`, `Templates`)
- **Report generation & trust:** `ReportBuilderDrawer`, `OutputPreviewDrawer`, `ReportEvidencePanel` (readiness badges, weak-evidence warnings, citation/item traceability), delivery status disclosure, and per-stage retry (`select → render → persist/audio → delivery`).
- **Audio briefings:** Discoverability, playback/download UX, and `AudioProviderNotice` honesty when TTS is unconfigured.
- **Template authoring:** Usability of `VisualComposerPane` vs. `TemplateCodeEditor`, round-trip clarity (`FlowCheckDiffPanel`), live preview with real vs. sample data, snippet/variable hints, and binding a template to a monitor without context-switching loops.

### 6. Visual Craft, Scale, Accessibility, i18n & Responsive Design
- **Visual cohesion:** Alignment with `DESIGN.md` semantic tokens (spotting raw Ant Design chrome clashes, spacing/density inconsistencies, status color overload, light/dark contrast issues).
- **Scale resilience:** What degrades with 20+ Watchlists (catalog pagination in switcher), 100+ Feeds, 1,000+ Updates, or 50+ Alert Rules?
- **Accessibility & keyboard ergonomics:** WCAG 2.2 AA compliance (contrast, focus visibility, focus restoration across nested modals/drawers, ARIA live announcements, `aria-pressed`/tab semantics, touch targets `>=44px`), shortcut conflicts/discoverability.
- **Responsive (`1024px` & `390px`) & i18n:** Mobile navigation ergonomics, horizontal table overflow (`overflow-x-auto` traps), and layout resilience under longer translated strings.

### 7. Backend-to-UI Surface Gaps
- Identify high-value capabilities already built in `watchlists.py` / `Docs/Architecture/watchlists.md` that are missing, buried, or awkwardly placed in the UI (e.g., Claim Clusters buried in Settings drawer instead of Watchlist/Alerts, WebSub status/health, source `seen` history & undo/restore for soft-deleted entities, per-stage briefing retries, scrape-rule testing, arXiv/forum source options).

---

## Required Deliverable Structure

Organize your report so a product & engineering lead can act on it immediately:

1. **Inspection Provenance & Scope Matrix**
   - Table of what was inspected (viewports, themes, tabs/flows, live vs. code-only, tools run, explicit limits/unverified areas).
2. **Executive Summary**
   - Overall UX Health Assessment across the 3 core cadences (Daily Reader, Analyst, Operator).
   - **Top 5–7 Highest-Leverage Findings** ranked by user impact.
3. **Heuristic & Cognitive Load Scorecard**
   - Nielsen's 10 Usability Heuristics table (`0–4` score or `n/a`, plus concrete key issue per heuristic).
   - Concept & Navigation Complexity Audit (counting distinct concepts, navigation layers, redundant controls, and split-brain placement).
4. **Strengths Worth Protecting**
   - 4–6 concrete things `/watchlists` already does well (e.g., truthful partial-run / auto-pause contracts, deep-link URL sync, undo/soft-delete safeguards, visual+code template round-trip, etc.) that must not regress.
5. **Detailed Findings** (grouped into: *A. IA, Taxonomy & Navigation*, *B. Onboarding & Setup*, *C. Daily Reading, Triage & Alerts*, *D. Monitoring, Health & Run Recovery*, *E. Reports, Audio & Templates*, *F. Visual Craft, Scale, Responsive & Accessibility*, *G. Backend-to-UI & Ecosystem Gaps*)
   - For each finding include:
     - **ID & Title**
     - **Severity:** `P0 Blocker` / `P1 High` / `P2 Medium` / `P3 Polish`
     - **Evidence & Location:** `[Observed live | Verified in code | Backend-UI gap | Hypothesis]` + exact file path/component/tab
     - **What & Why It Matters:** Specific HCI principle (e.g., *Match Between System and Real World*, *Recognition over Recall*, *Gulf of Evaluation*, *Error Prevention*, *Progressive Disclosure*, *Hick's Law*) and affected persona(s)
     - **Concrete Recommendation:** Specific interaction/UI change + **Rough Effort (`S` / `M` / `L`)**
6. **Target IA & Navigation Blueprint**
   - A concise structural map (ASCII layout or zone/tab table) proposing the cleanest long-term organization for Watchlists—explicitly addressing: Watchlist switcher vs. All Watchlists, primary vs. secondary views, where Settings / Claim Clusters / Templates / Show-all-views belong, how Daily Reader vs. Analyst vs. Operator workflows coexist cleanly, and handoff boundaries with `/reading`, `/sources`, `/notifications`, `/` Home, and `/chat`.
7. **Phased Incremental Improvement Roadmap**
   - **Horizon 0 (Quick Wins & Friction Removal):** High-impact UX, copy, placement, and a11y fixes within current tabs.
   - **Horizon 1 (Cohesive IA, Onboarding & Reader Polish):** Unifying setup wizards, simplifying navigation layers, elevating `Updates` reading/triage speed and `Overview` morning-briefing clarity.
   - **Horizon 2 (Analyst Depth, Scale & Ecosystem Cohesion):** First-class Claim Clusters & cross-Watchlist triage, evidence/template polish, large-catalog scalability, and seamless `/reading` + `/` Home + `/chat` workflows.
8. **Open Product Decisions for the Owner**
   - 3–6 crisp design/product trade-offs that need an owner decision before specs begin (with recommended default + brief rationale for each).
