---
id: TASK-15760
title: Track and clear the active PDF Find occurrence
status: Done
labels:
- webui
- document-workspace
- accessibility
references:
- TASK-15723.216
- TASK-15624
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Fix TASK-15723.216 in the document workspace. On dev 99bb66c1ae a whole-word search found two matches, but Next still marked the first item and clearing the field kept both results. TASK-15624 already implements demand-driven per-document indexing.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Next and Previous highlight and scroll to the actual occurrence across separate spans, repeated text within one span and page transitions. Match case and whole-word search still work.
- [x] #2 Clearing the query removes the count, active marker and navigation immediately and keeps them clear after the debounce or a late document read.
- [x] #3 Keep demand-driven document-owned indexing, out-of-order replacement protection, text-layer selection and keyboard Find behavior. Verify with locally generated multi-page PDFs.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Four mounted keyboard regressions failed on dev 99bb66c1ae. Next continued highlighting the first hit, empty Find retained a count and active navigation, a phrase crossing text items had no active highlight, and typing a query lost focus when the result suffix appeared.
All 190 document workspace component and hook tests, four Next PDF CSS checks, and two independent real-parser lifecycle controls passed. Chromium exercised the shipping document workspace with controlled local library HTTP responses and real generated PDF bytes parsed by PDF.js. It navigated across text items, offsets 0 and 8 in the same item, and page boundaries. Clearing retained focus and native selection text. Whole-word and case controls remain covered.
Search extracted zero pages before Find and each of 100 pages once when requested. Reopening reused the index. A delayed retired document could finish reading its three pages while its two-page replacement remained authoritative after clearing. Existing TASK-15624 governs this indexing behavior. Scoped TypeScript, ESLint with zero warnings, formatting and diff checks passed. Touched product and test code is TypeScript; Bandit scanned zero Python lines. The behavior uses existing controls and needs no documentation change.
Submitted against dev in https://github.com/rmusser01/tldw_server/pull/3770. The original audit is PR #3732. The four Backlog format regressions, canonical task check and unique-ID check passed on the submitted source.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
PDF Find now paints and scrolls to the selected indexed occurrence, including repeated matches inside one rendered text item and phrases spanning items. Emptying Find immediately clears its results and navigation, and the input keeps keyboard focus as the count changes.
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
