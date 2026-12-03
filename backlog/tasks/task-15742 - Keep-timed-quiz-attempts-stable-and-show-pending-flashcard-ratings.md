---
id: TASK-15742
title: Keep timed quiz attempts stable and show pending flashcard ratings
status: Done
labels:
- webui
- study
- quiz
- flashcards
references:
- TASK-15723.226
- TASK-15723.227
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Follow up on TASK-15723.226 and TASK-15723.227. Flashcard review already serializes repeated ratings. Reflect its existing in-flight rating on the controls and retain retry and explicit re-rate. Timed quizzes must keep their deadline across renders and notify the current attempt once.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 A pending flashcard rating visibly disables rating choices, repeated mouse and keyboard actions cause one write and advance, and failure still allows retry and re-rate.
- [x] #2 Rerendering a timed attempt uses the latest callback without restarting the clock. An already-expired attempt fires once, including during StrictMode replay.
- [x] #3 The actual quiz expires once at its deadline with the latest answers. A distinct attempt resets even if its timing matches, and untimed or unmounted views release the timer.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Verified on 0cb8fe10f7. The original flashcard write serialization already works through the real mouse/keyboard path after 511e191561. Existing re-rate and session/transport controls passed. The four rating options remained enabled while the saved rating was pending. The original controlled quiz probe reproduced 14 renders without a tick and 13 expiry callbacks for an expired attempt. The exact final regression suites produced four failures on dev, including repeated StrictMode expiry and failure of the actual timed quiz screen to settle. Across all 108 open PR heads, PR 3269 carries the same review owner implementation present on dev and PR 2869 changes unrelated study-start and assignment handling in TakeQuizTab. Neither changes the timer or pending controls. All 265 tests in the 25 directly related shared UI suites passed with the package’s Vitest runner, including normal review interactions, explicit undo/re-rate, failure/retry and a real timed quiz submission with its latest answer. The independent web runner could not initialize two shared snapshot fixtures on either unmodified dev or the fix; the shared runner passed both existing snapshots. Scoped TypeScript, shared UI ESLint, Backlog normalization and its four CI checks passed. Bandit skipped the TypeScript inputs because it parses Python. No API, deployment or configuration changes were needed.
Follow-up PR https://github.com/rmusser01/tldw_server/pull/3756 targets dev.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Review uses the in-flight rating that the session already owns to disable all four choices and mark the group busy. Closing a session by itself still permits intentional re-rating. Each timed quiz uses its attempt ID and server deadline to schedule the next update and deliver expiry once. Callback updates use the latest selected answers without restarting the clock. Expired, disabled, untimed and unmounted attempts leave no timer running.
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
