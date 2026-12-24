---
id: TASK-17816
title: Export private Claim Ledger worksheets from Studio
status: Done
labels:
- backend
- frontend
- studio
dependencies:
- TASK-17815
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Phase 2C under TASK-16534. Give the native owner a pinned, revalidated review worksheet without changing publication rights.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Test stale evidence, access loss, unsafe cells and serialization before implementation.
- [x] #2 Deliver JSON, CSV and Markdown from one authorized snapshot with draft and coverage metadata.
- [x] #3 Expose downloads only for current owner runs in Studio and verify desktop and mobile.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR assessment. No new ADR required. Docs/ADR/359-workspace-claim-review-authority.md governs private owner decisions and evidence freshness. The download grants no publication rights. Plan in Docs/Design/research-workspace-claim-review.md.
ADR check. ADR required: no new decision. ADR path: Docs/ADR/359-workspace-claim-review-authority.md. L7 uses the existing owner authority and leaves acceptance and publication unchanged. Implementation plan and API contract in Docs/Design/research-workspace-claim-review.md. User instructions in Docs/Guides/Research_Workspace_Claim_Ledger.md.
Tests first. Reproduced 21 failing Python cases and seven failing Studio cases before implementing the missing route, encoders and controls. The focused 24-case backend run passed on SQLite and PostgreSQL. Reused the recheck worker account check, native snapshot, live passage validation and scoped Studio download helper. Chromium exercised three downloads at each size using intercepted responses. The API tests stub the verifier and account repository.
Final verification. 177 pytest cases and two subtests passed across owner storage, Jobs, ledger API, encoding, artifact validation, exports and Studio history exchange. Worksheet coverage 97% in a separate focused run. Vitest passed 131 cases in eight files. Playwright passed four Chromium workflows at 1440 by 900 and 360 by 800 with intercepted API responses. Checked all six touched TypeScript files, ESLint, Prettier, Python compilation, Ruff, route policy, 91 documentation links and Bandit on all touched Python (test assertions excluded). No new findings or skipped cases in the selected suites. No external providers used.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Owners can download the current Claim Ledger as a private JSON, CSV or Markdown worksheet. Delivery depends on fresh source access, current permissions and the pinned native revision. Exports exclude excerpts and review reasons, guard spreadsheet cells and mark incomplete reviews as drafts. Generic artifact exports and publication rules remain unchanged.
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
