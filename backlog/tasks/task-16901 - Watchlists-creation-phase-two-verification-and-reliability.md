---
id: TASK-16901
title: Watchlists creation phase two verification and reliability
status: Done
labels:
- watchlists
- ux
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Continue the merged UX work from TASK-16443 with nine ordered follow-ups. Track evidence and outstanding real-world checks separately.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Repeat the Watchlists UX evaluation on merged dev
- [x] #2 Exercise Watchlists scheduling through local delivery
- [x] #3 Protect Watchlists run and retry requests across reconnects
- [x] #4 Expose Watchlists alert evaluation and delivery history
- [x] #5 Check Watchlists keyboard, phone and cross-browser accessibility
- [x] #6 Validate compound Watchlists alerts and assisted rule creation
- [x] #7 Verify Watchlists report citations and revision provenance
- [x] #8 Clarify Watchlists audio provider cost, capacity and location
- [x] #9 Evaluate Watchlists revision comparison, digests and saved views
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Plan Docs/superpowers/plans/2026-12-19-watchlists-phase-2.md. ADR assessment for verification and UX work retains ADR-141, ADR-069 and proposed ADR-307. Assess durable request handling and history against proposed ADR-155 and ADR-322 before implementation.
Proposed ADR-350 covers interactive receipts and evaluation totals. Evidence in Docs/Reviews/WATCHLISTS_PHASE_2_2026_12_19.md. Final focused UI tests 164 passed, 12 Chromium and 12 WebKit scenarios passed, 18 UI files typechecked, OpenAPI drift and path checks passed. Targeted Python suite results in subtasks. Bandit matched the non-assert baseline across 19 touched Python files. Existing style and lint debt remains.
Renumbered the phase and its children to avoid open PR collisions. Proposed ADR-350 covers the owner-scoped records. Rebased onto dev and regenerated the shared OpenAPI fingerprint.
Draft PR https://github.com/rmusser01/tldw_server/pull/5906 targets dev. Rebasing on 19a4d5261c7 required regenerating the OpenAPI fingerprint. API drift checks, 50 focused backend tests including collection feeds, task normalization and duplicate ID checks passed. Bandit showed no new non-assert findings.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Completed nine phase-two deliverables. New baseline covers 96 matched sessions. Fixed SQLite dependency ordering, spoken output and retry handling, exposed evaluation history and added keyboard and provenance checks. Documented saved view, digest and comparison tradeoffs. TASK-16901.5.1 remains for real-device and human validation. Delivery verification used an isolated file mailbox.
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
