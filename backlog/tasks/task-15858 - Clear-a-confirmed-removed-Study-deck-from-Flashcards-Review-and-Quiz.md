---
id: TASK-15858
title: Clear a confirmed removed Study deck from Flashcards Review and Quiz
status: Done
labels:
- webui
- flashcards
references:
- TASK-15723.531
- https://github.com/rmusser01/tldw_server/pull/3269
- https://github.com/rmusser01/tldw_server/pull/3822
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
The live FlashcardsManager on dev and on PR #3269 keeps a removed review deck selected and forwards the original URL deck into the outgoing Quiz handoff. Reconcile a confirmed removal on the matching deck catalogue while preserving valid and unresolved deep links.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 A confirmed removal updates Review immediately and omits the lost deck from the outgoing Quiz URL. Keep valid quiz and attempt context, and disable the Quiz action when the deck was its only context.
- [x] #2 Loading, failed, and partial catalogue reads do not clear a valid deep link. Workspace visibility and a subsequent selection or distinct deep link continue to work.
- [x] #3 Exercise the shipped manager and ordinary versioned deck deletion and catalogue contract with synthetic fixtures, including both dev and open PR ownership comparison.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Tracks TASK-15723.531. TASK-13260.90 applies to different generation and occlusion selectors. Dev and #3269 head 81b0bb5836 contain the identical manager blob 6971fd02e2.
Four mounted behavior tests failed on dev c5549047dd and against the exact manager, hooks, flashcards service and handoff helper from open PR #3269 at 81b0bb5836. The 168-open-PR source census found only #3269 touching the manager. The published manager and receiving dev share blob 6971fd02e2.
Review now retires a selected deck when its current visibility catalogue confirms absence. A full first page requires sequential reads starting at offset 100 until the selected deck appears or a short page ends the list. A new deep link refreshes the catalogue. A later selection cancels the preceding lookup. Quiz navigation takes the live Review selection and preserves independent quiz, attempt and workspace parameters.
Passing verification includes 343 Vitest cases across 28 manager, hook, Review and service suites, three existing FastAPI SQLite endpoint tests for versioned removal, stale conflict and workspace visibility, scoped TypeScript, and ESLint with zero errors and five existing warnings. Bandit found zero Python lines in the changed TypeScript scope. The fix changes no backend endpoint or schema.
Two native Chromium cases against a disposable real single-user FastAPI/SQLite server passed without intercepted HTTP. A stale DELETE returned 409. The correct version returned 200, a real refresh omitted the deck, and keyboard activation opened Quiz with the real quiz and attempt only. A surviving deck could be selected. A second deep link read 100 + 1 decks across real offsets 0 and 100; after deleting the last deck it read 100 + 0 and disabled the deck-only handoff. Loading, failed reads and late page cancellation are independently covered by the mounted suite.
Published against dev in PR #3822. The verified implementation is e0f7a035f2c63661db3b1b10b424e50c0e769634.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Flashcards Review removes a confirmed deleted deck from the current selection and Quiz handoff. Existing deep links, visible deck changes, quiz and attempt context, and a selected deck beyond the first 100 records work against the ordinary catalogue.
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
