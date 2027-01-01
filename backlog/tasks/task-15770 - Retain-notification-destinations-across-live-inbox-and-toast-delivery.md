---
id: TASK-15770
title: Retain notification destinations across live inbox and toast delivery
status: Done
labels:
- webui
- notifications
- reliability
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
On dev the WebUI receives live notification link information and drops it in two identical event decoders. The server also omits the direct destination from a live event even when the fetched record provides one. Users must wait for a list refresh to open the notification. Keep the typed destination and local URL behavior consistent for each delivery path.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 A live note, document, watchlist or item with a local direct link offers the same View action, read acknowledgement and destination as the fetched record.
- [x] #2 Missing or unsupported destinations and malformed event identities cannot trigger unintended navigation. Toast coalescing and the independent sign-in banner keep their existing behavior.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Product follow-up to TASK-15723.330 in #3732. ADR assessment: retains the existing notification stream and local routing contracts.
Five of fourteen mounted destination cases failed on dev: each of the four supported live links lacked View, and a fetched external URL exposed an inert action. The real FastAPI SSE frame omitted the direct link present in the SQLite list response. The repaired page passed all fourteen live/fetched controls and 177 WebUI tests across seven suites; 27 shared notification tests and all 25 notification API/SSE tests passed. The real router and SQLite fixture use an injected test principal. Scoped TypeScript and ESLint passed with the checked-in shared-package allowances. Production Bandit returned zero findings; the optional scan of the pytest file reports only B101 test assertions. No API schema migration is required.
Implementation and real delivery checks are in https://github.com/rmusser01/tldw_server/pull/3767.
Renumbered the notification delivery implementation on PR #3767 after an independently opened PR (#3769) claimed the same original task number. Notification destinations remain linked to audit TASK-15723.330. The source behavior, tests and earlier evidence are unchanged.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Inbox and toast delivery now share one event-to-item conversion. The authenticated stream includes the direct URL from the stored row. The inbox resolves a supported local destination before offering View, then acknowledges the notification and follows the link while the same account remains active.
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
