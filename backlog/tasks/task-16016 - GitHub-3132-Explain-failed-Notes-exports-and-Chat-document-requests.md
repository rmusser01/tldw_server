---
id: TASK-16016
title: 'GitHub #3132: Explain failed Notes exports and Chat document requests'
status: In Progress
labels:
- frontend
- accessibility
- copy
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Report a first-page Notes export request failure as an error in Markdown, CSV, and JSON. Reuse a shared error-toast formatter for Notes exports and Chat document requests.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 First-page errors show a plain export failure with relevant recovery instructions. Empty libraries, partial exports, and cancellation keep their own outcomes.
- [x] #2 Chat document request error toasts also use shared recovery copy and omit raw request information.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Q14 and related Notes export defect NL-02. Reuse the shared backend failure classifier for localized toast recovery. A failed first request currently returns an empty collection and bypasses the bulk export error handlers. No ADR is needed because this reuses the established request and translation contracts.
Issue: https://github.com/rmusser01/tldw_server/issues/3132. All 33 focused Notes export, Chat drawer, and error formatter tests passed. The backend classifier suite passed as well. All 14 checked English error strings match the extension mirror and the copy lint from #3735 passed. The full Playground mirror test finds the same two unrelated ACP keys missing on dev and this branch, already covered by #4199. Scoped ESLint reported no new findings and shared UI typecheck matched the 12 existing diagnostics. Bandit found no Python in the touched scope.
Final verification passed all 57 focused tests. The Chat request-toast test is independent of the drawer typography tests so the related draft remains mergeable.
Draft PR: https://github.com/rmusser01/tldw_server/pull/4240. Trial merges with the copy lint, drawer typography, Notes save copy, and #4199 were clean. The full English Playground mirror matches in the #4199 trial merge.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Notes reports a failed first request for any bulk export format. Partial exports, legitimate empty results, and cancellation retain their own feedback. Both Notes bulk exports and Chat document toasts use shared localized recovery based on the request failure.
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
