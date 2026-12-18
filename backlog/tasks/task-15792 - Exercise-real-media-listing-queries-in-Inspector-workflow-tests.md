---
id: TASK-15792
title: Exercise real media listing queries in Inspector workflow tests
status: Done
labels:
- webui
- tests
- media
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
The permalink, undo, chat handoff and stale selection fixtures return synthetic TanStack results even when the simulated listing sends zero rows. Drive the actual query and make populated, removed and empty records match their API listings.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Existing permalink, undo and handoff cases run the actual query function with matching API rows and total counts, including a deliberately empty case.
- [x] #2 A stale selected item moves to its real replacement or clears the inspector and warns when the listing is empty. Retain single-request, retry and action assertions.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
TASK-15723.127. The existing #3772 media ownership changes supply result metadata but the two suites still replace useQuery and skip the production fetcher. Use a real QueryClient, verify a transport assertion fails first, then run both complete workspace commands and mutate the listing to prove the regression is detected. No architecture change or new ADR.
On the preceding commit a seeded visible result made zero media-list GETs. The suites now mount a real QueryClient and consume canonical numeric detail IDs and paged listing envelopes. The 21-row test reads row 21 from page two. Undo checks the removed row disappearing and returning after a real listing refetch. A retired source is replaced only when another listed item exists; an empty listing clears the inspector and issues the expected warning.
Shared UI passed 502/502 across the 47 Review suites; its two changed suites and the WebUI runner each passed 40/40. Returning an empty transport page in a disposable copy failed all three selected controls (population, keyboard navigation and detail retry). Scoped TypeScript with the runner’s real MemoryRouter passed. ESLint reported zero errors; legacy fixture warnings are listed separately. No production or Python code changed. Product review and tests are published with https://github.com/rmusser01/tldw_server/pull/3772.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Replaced the two result-observer stubs with the real media query and a paged API fixture. The tests now cover the transport, populated and empty rows, navigation, stale selection, undo and chat handoff through the normal component paths.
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
