---
id: TASK-16950
title: "Remediate Watchlists UX and backend parity \u2014 Horizon 0 (P0 crash, data\
  \ integrity, WS auth, overview, backoff, WebSub, tokens)"
status: Done
labels:
- watchlists
- ux-audit
- webui
- backend
- horizon-0
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Stop-the-bleed Horizon 0 remediation from the 2026-12-21 /watchlists UX, HCI, technical quality, and backend-to-UI parity audit (origin/dev a84849a9c68). Fixes 4 P0 blockers (common:undo live React crash, destructive group-unscoped batch update, POST /sources/check-now Watchlist #1 misattribution, Discovery Open-in-Chat routing to /), WS credential leak + ADR-109 cancelled neutrality, GET /overview next_active_job + outputs attention deduplication, ADR-109/116 304 vs 429 backoff honesty, WebSub un-poisoning, 37 undefined Tailwind tokens + 4 dark-mode WCAG AA contrast fixes, empty-state keyboard shortcut guards, credentials gate navigation, and structured egress errors.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Fix ItemsTab common:undo object-valued i18n crash and expand watchlists-translations-contract.test.ts across all namespaces
- [x] #2 Add server-side group_id support to /items, /items/smart-counts, and /items/batch-update and remove page-1-only group filtering
- [x] #3 Scope POST /sources/check-now by watchlist_id so Watchlist #2+ refreshes appear in their owning Watchlist
- [x] #4 Fix Discovery Open-in-Chat routing to /chat, credentials gate Open Settings navigation, and clear stale watchlist param on tab=all
- [x] #5 Switch RunDetailDrawer to subprotocol WS auth on active runs only, render cancelled runs neutrally, add Cancel Popconfirm, and fix RunSourceResults names/resume
- [x] #6 Return jobs.next_active_job and deduplicated outputs.attention from GET /watchlists/overview
- [x] #7 Fix 304 vs 429 backoff health classification and SourceSeenDrawer backoff/resume state
- [x] #8 Stop WebSub push from marking Watchlists source_seen_items and clarify Reading-only scope and failure badges in UI
- [x] #9 Replace 37 undefined Tailwind tokens, fix 4 dark-mode WCAG AA contrast breaks, and migrate static antd.message calls
- [x] #10 Guard empty-state shortcuts, fix Command Palette reopen focus and Popover shortcut guards, and map egress/TLS downgrade errors cleanly instead of raw 500
- [x] #11 Sync @tldw/api-types, pass backend/frontend/Bandit/translation ratchets, and verify via live multi-viewport UAT
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR assessment: No new ADR required. All Horizon 0 changes operate within Accepted ADR-141 (5-tab cadence IA + opt-in Flat tab bar), ADR-109 (partial/cancelled run states), ADR-116 (feed auto-pause), ADR-069 (@tldw/api-types), ADR-324 (backend static ratchets), and ADR-325 (frontend strict TS/hooks ratchets). Owner decisions locked 2026-12-21: full H0-H2 roadmap, keep opt-in Flat tab bar, un-poison WebSub immediately without new persistence boundary, honesty-first Alerts & Templates.
Verification (2026-12-21): Frontend Watchlists Vitest 175/175 files (1,448/1,448 tests, including watchlists-design-tokens.test.ts 3/3 and watchlists-translations-contract.test.ts 53/53 across all 18 locales); Backend pytest Watchlists + WebSub 110 passed, 1 skipped, 0 failed; static_lint_suite.py 117/117 passed; Bandit -ll 0 medium/high findings on all touched Python files; ESLint packages/ui 0 errors; tsc --noEmit 0 errors; @tldw/api-types openapi.fingerprint.json regenerated; Backlog format ratchet (4/4) & ID uniqueness check passed; Live full-stack browser UAT (1440x900 Light/Dark) verified top-bar gear navigation to /settings/tldw, empty-state N shortcut, Command Palette focus on 1st & 2nd open, structured non-500 source test & monitor run responses with 0 static antd.message warnings, Briefing next_active_job scheduled copy, and clean ?tab=all URL.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Completed Horizon 0 stop-the-bleed Watchlists UX & backend parity remediation (H0.1-H0.11): eliminated the common:undo live React crash, added server-side group_id scoping across /items, /items/smart-counts, /items/batch-update, and saved views, scoped POST /sources/check-now by watchlist_id, fixed Discovery Open-in-Chat routing (/chat) and stale ?watchlist on tab=all, migrated RunDetailDrawer to subprotocol WS auth on active runs only with ADR-109 neutral cancelled state and Cancel Popconfirm, exposed jobs.next_active_job and deduplicated outputs.attention on GET /overview, fixed ADR-109/116 304 vs 429 backoff honesty, un-poisoned WebSub push from Watchlists source_seen_items, replaced 37 undefined Tailwind tokens + 4 dark-mode contrast failures + 19 static antd.message imports via useAntdMessage, hardened keyboard shortcuts and EgressPolicyError/NetworkError handling, synced @tldw/api-types, and verified via full unit/integration suites and live browser UAT.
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
