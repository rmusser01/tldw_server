---
id: TASK-15743
title: Search EPUB spine sections and navigate to matching passages
status: Done
labels:
- webui
- document-workspace
- epub
references:
- TASK-15723.215
- https://github.com/rmusser01/tldw_server/pull/3732
- apps/packages/ui/src/hooks/document-workspace/useEpubSearch.ts
- apps/packages/ui/src/components/DocumentWorkspace/DocumentViewer/EpubViewer/EpubSearch.tsx
- apps/packages/ui/src/types/epubjs.d.ts
- apps/packages/ui/src/hooks/document-workspace/__tests__/useEpubSearch.test.tsx
- tldw_Server_API/tests/Media_Ingestion_Modification/test_media/sample.epub
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
EPUB Find and its shared hook call Book.search, which epub.js 0.3.93 does not implement. Use the chapter section API and keep pending searches and navigation bound to the current book and query.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Find Rabbit in the repository sample EPUB, navigate between distinct matching CFIs, and show zero matches for an absent query.
- [x] #2 Typing a new query, clearing it, closing Find or switching books invalidates earlier results and navigation. Chapter reads are bounded and release search-owned content.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
The active EpubSearch overlay and its shared hook both still test for nonexistent Book.search at current dev 0cb8fe10. Search-related EPUB paths were absent from the open PR inventory and no open PR is titled for EPUB. ADR assessment: no new architecture decision is required for using the actual installed section API from the existing reader.
Confirmed on dev 0cb8fe10f705ab2b14e46925783c4fdc49b53a51 with the existing sample.epub and installed epub.js 0.3.93. All 15 new regressions failed against the original implementation. The original 186 Document Workspace tests passed on clean dev.
The overlay uses the shared search hook to walk the spine in reading order and return the actual Section.find range CFIs and excerpts. A per-book queue bounds search reads to one chapter at a time. It borrows already loaded sections synchronously and loads an independent view of the section metadata and hooks for other chapters. Only search-owned chapter content is unloaded, including on cancellation and failure. Query changes, closing, unmounting and live book replacement invalidate older work. Navigation uses the current rendition and the input keeps focus when its match counter changes.
The portable binary test found all 53 distinct Rabbit CFIs, including ten in chapter 1, and resolved the first and last range back to the word Rabbit with epub.js Book.getRange. The overlay navigated next, previous and through wraparound, then returned 0 / 0 for a missing phrase. Controlled chapter reads covered the 299/300 ms boundary, the two-character minimum, replacement during debounce, same-book reopening, visibility and unmount, stale failure, current failure and retry, a changed rendition, and a reader taking ownership of a chapter during search. Search results and navigation were verified with the real library and a rendition display spy.
All 201 shared-UI Document Workspace assertions passed in 34 files versus 186 in 33 files on clean dev, and the 15 new regressions also passed in the Next.js harness. Scoped TypeScript 5.9.3 completed without diagnostics on baseline and head. The shared ESLint gate passed, with five pre-existing ambient type warnings versus ten scoped warnings on baseline. Prettier and git diff --check passed. Bandit found no Python lines or findings in the touched directories. Node 25.6.0 and Vitest 4.0.18 were used. The browser surface was exercised in jsdom, and no live browser or backend was used.
Follow-up PR https://github.com/rmusser01/tldw_server/pull/3757 targets dev.
GitHub frontend-required run 46312909673 found TS2339 on Spine.length and TS2345 on Section.find results. The WebUI project omitted the shared ambient epub.js declarations already used and verified by the reader. Added that one declaration to the WebUI tsconfig. After Next route generation the full frozen WebUI tsc --noEmit --incremental false exited 0, and all 201 reader tests passed across 34 suites with the real sample EPUB.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Document Workspace now finds and navigates matching EPUB passages through the installed library’s spine and section APIs. Search requests and chapter data belong to the active query and book. The sample fixture, lifecycle regressions and complete Document Workspace suite passed.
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
