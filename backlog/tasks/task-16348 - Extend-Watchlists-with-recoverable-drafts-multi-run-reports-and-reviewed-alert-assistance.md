---
id: TASK-16348
title: Extend Watchlists with recoverable drafts, multi-run reports and reviewed alert
  assistance
status: Done
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Continue TASK-16346 across F04, F10, F12, F14, F16, F21. Keep authority and external sends explicit.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Recover scoped drafts without leaking account data
- [x] #2 Build private reports from explicit multi-run selections
- [x] #3 Track notification outcomes and enforce rule expiry
- [x] #4 Review optional assisted setup before any saved change
- [x] #5 Update localization, documentation and tests
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: yes. Proposed Docs/ADR/155-watchlists-creation-boundaries.md will cover draft, evidence and alert ownership. ADR-069 governs generated types. Follow Docs/Design/2026-12-11-watchlists-creation-remediation.md.
Plan IMPLEMENTATION_PLAN_watchlists_16348.md. Scope by editor, preserve manual behavior and record evidence boundaries. ADR-155 proposed.
See Docs/Design/2026-12-11-watchlists-creation-remediation.md and proposed ADR-155. Verified 21 alert and 16 report backend cases, 43 reader, 46 alert and report editor cases, 128 locale, draft and suggestion cases, and 9 Chromium workflows with mocked API responses. The 1280 by 720 run exposed a collapsed list and hidden report action. Capped the controls and moved Report next to the count. Tested visibility before clicking. Matched 2373 translated entries to their public mirrors. Scoped production TypeScript and git diff checks passed. Bandit clean on touched production files and tests (B101 excluded for tests). Ruff retains 25 existing diagnostics, ESLint two existing img warnings. Rebuilt OpenAPI fingerprint from isolated branch API plus task changes with in-process Python batched compatibility.
Limits: Same-tab recovery of selected fields for up to 24 hours in existing Watchlists. Mixed selections are page-local. Outcomes describe local notification service behavior only. The model call was mocked. Native translation review, live provider and delivery tests, and additional browser engines remain unverified.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Users can resume scoped drafts, create a private report across runs with evidence, set rule expiry, inspect notification outcomes and optionally request editable phrase suggestions. Updated both API guides and localized new and fallback text in 17 non-English catalogs.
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
