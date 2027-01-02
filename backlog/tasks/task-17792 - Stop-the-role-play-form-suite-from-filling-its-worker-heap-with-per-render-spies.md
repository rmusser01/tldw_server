---
id: TASK-17792
title: Stop the role-play form suite from filling its worker heap with per-render
  spies
status: Done
labels:
- tests
- frontend
- ci-stability
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
The shared UI test 'applies a pick at once when the sheet was opened to start a character chat' failed once in CI (run 51426304172, job 158911908219) after 11.35 s, against about 1 s in passing runs. PlaygroundForm.role-play-starter.integration.test.tsx has hook mocks that call vi.fn() on every render or selector call. Vitest keeps every spy until the file ends, so the worker heap grows to about 3.3 GB of its 4 GB limit and one major garbage collection can stop the worker for seconds, longer than the 1 s findBy wait. TASK-16417 replaced 38 such spies; the rest remain.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Mounting the form in this suite registers no new Vitest spies, and a test fails if one is added back
- [x] #2 Heap growth per form mount is measured before and after
- [x] #3 The suite and the neighbouring role-play suites pass with no wait raised
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Cause: hook mocks returned new vi.fn() stubs on every render or selector call and @vitest/spy keeps every spy in a module-level Set. In CI run 51426304172 the runner and the other worker kept normal speed while isolated cases in this file stalled for longer and longer (cases 178, 208, 222, 232: about 2, 3, 3 and 10 s above their usual time). Locally on Node 20 with a 4 GB limit, one major collection took 32.4 s with 3.2 GB of retained spies and under 0.4 s without them (heavily loaded Mac). That the CI stall was a collection is inferred: CI has no GC trace. Delaying the character list or the scene read by 500 ms only delayed the pick, so no product defect was found.
Measured: spies per plain mount 477 before, 0 after. Heap kept per mount with a character scene 3.3 MB before, 0.6 MB after. Whole-file heap was 3291 MB in TASK-16417; the 234 cases run in three parts now add about 400 MB in total to a 150 MB start.
Verified: 234 of 234 cases in three parts and 398 of 398 in 23 neighbouring files, using a temporary config outside the repo with longer waits because the Mac was at load 110 to 140; the repo's waits are unchanged. Typecheck of this file and everything it imports 0 errors (the whole-package check was too slow here and was not completed), ESLint 0 errors and the same 24 warnings. ADR required: no; test fixtures only. An independent review found nothing critical and its findings are applied.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
The role-play form suite no longer creates Vitest spies on render, so its worker heap stays far below the 4 GB CI limit and long garbage collections no longer build up late in the file. A new case fails if mounting the form creates a spy.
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
