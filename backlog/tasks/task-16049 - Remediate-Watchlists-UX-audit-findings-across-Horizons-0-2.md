---
id: TASK-16049
title: Remediate Watchlists UX audit findings across Horizons 0-2
status: Done
labels:
- watchlists
- webui
- ux
- backend
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Address all HCI/UX audit findings (A1-G4) and approved product decisions: fix P0 chat handoff/dark-mode contrast/WS source_statuses, adopt 5-tab cadence IA (Briefing, Updates, Alerts, Reports, Setup & Health) with flat-tab preference, unify onboarding/reader/briefing/stage recovery, move Claim Clusters into Monitors & Alerts, delete unmounted legacy watchlist_alert_rules router, add server-backed overview/CSV scoping, and unify /collections Templates/Digests & /admin/watchlists boundaries.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Horizon 0: P0/P1 critical bugs fixed (chat handoff to /chat, dark-mode contrast, WS source_statuses, data-integrity & badge/a11y fixes)
- [x] #2 Horizon 1: 5-tab cadence IA, morning-briefing Overview, reader-grade Updates & Markdown OutputPreviewDrawer, unified onboarding, shared stage recovery/audio player
- [x] #3 Horizon 2: Inbox-first Alerts & Claim Clusters, lossless Templates/FlowCheck/binding, server-backed overview & scale/WebSub/OPML/require_include, legacy alert router deleted, ecosystem boundaries unified
- [x] #4 ADR-141 recorded and all frontend vitest, typecheck, backend pytest, and Bandit security checks pass
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR check: ADR required: yes. ADR path: Docs/ADR/141-watchlists-cadence-ia-and-ecosystem-boundaries.md. Reason: Establishes durable WebUI /watchlists 5-tab cadence IA, canonical Templates/scheduled-synthesis boundary with /collections, removal of unmounted legacy watchlist_alert_rules router, and server-backed Watchlists overview/CSV/WS contracts.
Final live WCAG 2.2 AA axe-core verification passed with 0 violations across desktop_light_briefing, desktop_light_updates, desktop_light_alerts, desktop_dark_briefing, and mobile_light_briefing (down from 13 serious contrast violations pre-fix). Confirmed rendered Markdown in OutputPreviewDrawer (h1+strong, 0 pre) and 3/3 feed rows visible above fold at 1024x768. ESLint clean (0 errors) and backlog task format ratchet 4/4 passing.
PR: https://github.com/rmusser01/tldw_server/pull/4397
Live UAT + CI polish: verified isolated live FastAPI + Next.js stack (14/14 live API/DB checks, all 5 tabs, adjacent routes, dark/mobile 0px overflow, 0 axe violations); fixed ItemsTab unread smart-count double subtraction, RunDetailDrawer dark-mode Descriptions contrast & 2-col layout + StatusTag nowrap, JobFormModal dark-mode Setup mode toggle contrast, RunSourceResults source_name fallback, and all Frontend CI Shared UI lint checks (extracted WatchlistChatHandoffBanner, typed watchlists.ts API paths, unconditional Modal.useModal, pruned stale suppression).
Qodo review triage & rebase onto origin/dev: fixed #1 (paused_sources + sources.paused in overview), #2 (without_schedule & source_error_runs mapping), #3 (OPML import event listener + pending flag), #4 (omit partial group counts on multi-page catalogs), #5 (consec_errors & future defer_until in overview source health), #6 (preserve sourcesTotal & paginate bulk resume), #7 (await confirm modal in OutputPreviewDrawer chat handoff), #8 (paginate globalJobsQuery up to 5 pages in TemplatesTab), #10 (preserve jobsTotal during server-filtered search), #11 (recent 10-run window for overview health attention), #12 (runs.succeeded in overview), #13 (exact 3 APScheduler next_runs in schedule preview), and #14 (bound _summarize_watchlist_outputs to latest 100 rows); rejected #9 (intentional bounded overview scan). Refreshed OpenAPI artifacts; all tests, lint:ui, typecheck, and Bandit (0 Medium/High) pass.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Completed all Horizons 0-2 Watchlists UX audit findings (A1-G4) and product decisions 1-5 under ADR-141 (Docs/ADR/141-watchlists-cadence-ia-and-ecosystem-boundaries.md). Verification: Backend Watchlists pytest (890 passed + 12/12 updated smoke/summary/contract tests passing), Bandit (0 Medium/High findings on touched Python scope), Frontend Watchlists vitest (154/154 files / 1,165 tests in tldw-frontend + 3/3 contract files / 63 tests in packages/ui across all 18 locales + 106/106 data/handoff tests + 71/71 ecosystem tests), TypeScript tsc --noEmit (0 errors), and post-fix live visual verification in Dark Mode confirming LatestBriefing contrast, 5-tab cadence IA, morning-briefing excerpt/CTA hierarchy, inline partial/failed Needs Attention, and streamlined Updates reader.
<!-- SECTION:FINAL_SUMMARY:END -->

## Definition of Done
<!-- DOD:BEGIN -->
- [ ] #1 Acceptance criteria completed
- [ ] #2 Tests or verification recorded
- [ ] #3 Documentation updated when relevant
- [ ] #4 Bandit run for touched code when applicable or document non-code/environment skip
- [ ] #5 Final summary added
- [ ] #6 Known skips or blockers documented
<!-- DOD:END -->
