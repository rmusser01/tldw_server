---
id: TASK-15752
title: Share trailing-value debounce and batch Data Tables source queries
status: Done
labels:
- webui
- performance
- reuse
- data-tables
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
The Watchlists, standalone WebUI and shared hooks independently schedule the same trailing value. Data Tables searches still send a request for every character. Share the tested value timer and debounce only the source lookup while preserving immediate input, clearing, type switching, RAG and form-field behavior.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 The shared generic hook preserves identity, rapid edits, delay changes and cleanup; the web export and Watchlists use that owner and Flashcards retains its field subscription and empty text normalization.
- [x] #2 Six rapid characters make one settled source request after the initial browse; switching sources, clearing and unmount cancel or ignore obsolete work, and RAG stays local.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Product follow-up to TASK-15723.6 and TASK-15723.222 in #3732, on dev 0cb8fe10f7. ADR assessment: existing React hooks and scoped TanStack Query operations continue to own timers and cancellation.
On dev five of eight initial regression cases failed. A mounted picker made seven chat requests for six keystrokes (initial browse and each prefix). The repaired picker makes two, including the initial browse. Real Zustand and TanStack Query exercise rapid typing, late responses, source switching, clear, unmount and RAG. The form adapter was exercised with a mounted Ant Design form and reset. UI suite 96/96, Next-run focused 9/9, Watchlists accessibility 120/120 and scale 57/57. Scoped TypeScript and ESLint passed. Bandit found no Python changes. User-facing APIs and documentation are unchanged.
Published with source identity and document filtering in https://github.com/rmusser01/tldw_server/pull/3764 against dev.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Data Tables keeps typed text immediate and waits 300 ms before querying the selected source. Clearing restores browse immediately. Watchlists, Flashcard previews and the standalone web import use the shared trailing timer, which also preserves function and object values.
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
