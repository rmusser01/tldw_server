---
id: TASK-16951
title: "Remediate Watchlists UX and backend parity \u2014 Horizon 1 (Daily Reader,\
  \ Chat Handoff, Calm Chrome, Clusters, Honest Alerts/Templates, Audio, A11y)"
status: Done
labels:
- watchlists
- ux-audit
- webui
- backend
- horizon-1
dependencies:
- TASK-16950
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Horizon 1 remediation from the 2026-12-21 /watchlists UX, HCI, Accessibility, Technical Quality, and Backend-to-UI Parity audit. Covers Daily Reader ergonomics and server noise filtering (C-04, C-05, C-08), Chat Handoff race/RAG preservation/lossy return (C-06), Chrome reduction and onboarding/HashRouter cleanup (A-02, A-03, A-04, B-03, B-04, F-03), single canonical Claim Clusters (A-01), honesty-first Content Alerts (C-07), Briefing stage recovery and Audio controls (E-01), honesty-first Templates and ADR-342 read_only flag (E-02), and server source health/counts plus full A11y and visual craft sweep (D-04, G-02, G-03, G-04).
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 H1.1 Add server include_noise & today_since on /items and /items/smart-counts, overhaul ItemsTab daily reader ergonomics, and fix deep-jump filter resets
- [x] #2 H1.2 Fix Watchlists Chat Handoff draftReady race, RAG mediaId append without 80k text duplication, character chat guard, and lossless returnPath
- [x] #3 H1.3 Reduce chrome layers, fix Flat tab bar overflow at 1024/1440px, fix onboarding dead ends and Starter Packs promotion, improve mobile nav, remove dead components, and fix HashRouter links
- [x] #4 H1.4 Add /jobs/{job_id}/clusters canonical routes, remove duplicate SettingsTab clusters card, and unify Tracked Topics UI
- [x] #5 H1.5 Fix Content Alerts exact/CVE/IOC matching, add server rule filters and batch mark-all-read plus All Watchlists alerts, and move authoring to progressive Drawer with local-TZ expiry
- [x] #6 H1.6 Expose full briefing stage retry in RunDetailDrawer, tab OutputPreviewDrawer, add Written/Audio filter, blob reuse, speed controls, and honest unknown TTS notice
- [x] #7 H1.7 Expose read_only/is_published on template schemas, remove fake sample flow-check, fix Basic template sync and partial runs, and map 403 published_template_read_only cleanly
- [x] #8 H1.8 Add server health_status/paused_count on /sources and source_count on /groups, label all 59 controls + tables + touch targets + 1024px Reports table, replace Tag colors/Sparkles, fix Monaco theme, and sync missing i18n keys
- [x] #9 H1.9 Sync @tldw/api-types, pass backend/frontend/Bandit/strict-TS/i18n ratchets, and verify via multi-viewport Light/Dark live UAT
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR assessment: No new ADR required. Operates within Accepted ADR-141, ADR-109, ADR-116, ADR-143, ADR-307, ADR-342, ADR-069, ADR-324, and ADR-325 under locked owner decisions A1-A4.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Delivered full Horizon 1 (/watchlists UX & backend parity remediation): (H1.1) server include_noise/today_since filtering, Daily Reader ergonomics, collapsible bulk bar, and deep-jump filter resets; (H1.2) Chat Handoff draftReady gating, RAG mediaId append with Undo, character chat guard, and lossless returnPath; (H1.3) calm header chrome, 1024px/1440px Flat tab bar fit without clipping, Starter Packs empty-state promotion, mobile nav polish, dead component cleanup, and HashRouter link safety; (H1.4) canonical /jobs/{job_id}/clusters routes and single Tracked Topics surface under Alerts; (H1.5) honesty-first Content Alerts (whole-word exact, phrase, boundary CVE/IOC, server rule filters, batch mark-all-read, All Watchlists inbox, progressive Drawer authoring, local-TZ expiry); (H1.6) full briefing stage retry in RunDetailDrawer, tabbed OutputPreviewDrawer with narrative/audio first, blob reuse, skip/speed controls, Written/Audio filter, inline audio playback, and honest unknown TTS notice; (H1.7) ADR-342 read_only/is_published metadata and 403 Save-as-copy flow, sample-data default preview with Jinja filter support, disabled sample flow-check, deterministic visual composer copy, and zero-CSP-error local code editor fallback; (H1.8) server health_status/paused_count on /sources, watchlist_id/source_count on /groups, SchedulePicker render-time setState fix, semantic Badge migration, Sparkles removal, 44px touch targets, focus restoration, accessible labels, and 18-locale + extension _locales sync; (H1.9) regenerated @tldw/api-types, verified 183/183 frontend Vitest files (1,498 tests), 187 backend Watchlists tests, 0 tsc/ESLint/Bandit/static_lint errors, and live multi-viewport Light/Dark UAT across 1440x900, 1024x768, and 390x844.
<!-- SECTION:FINAL_SUMMARY:END -->

## Definition of Done
<!-- DOD:BEGIN -->
- [x] #1 Acceptance criteria completed
- [x] #2 Tests or verification recorded
- [x] #3 Documentation updated when relevant
- [x] #4 Bandit run for touched code when applicable or document non-code/environment skip
- [x] #5 Final summary added
- [x] #6 Known skips or blockers documented
<!-- DOD:END -->
