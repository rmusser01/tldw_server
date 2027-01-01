---
id: TASK-15756
title: Index inline chunk preview ranges once per result
status: Done
labels:
- webui
- chunking
- performance
references:
- TASK-15723.321
- https://github.com/rmusser01/tldw_server/pull/3732
- https://github.com/rmusser01/tldw_server/pull/3765
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Address TASK-15723.321. The Chunking Playground currently resolves all source offsets for every visible boundary interval even when each chunk contributes one segment. Preserve the rendered membership and the interaction contracts while removing that scan.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Adjacent batches of 32, 64, 128 and 256 chunks keep exact source order while reading each resolved start and end at most once per chunk. Changing the highlighted chunk does not re-read offsets.
- [x] #2 Overlapping intervals, ties, gaps, empty spans, fractional and fallback offsets, invalid input and highlighting behave as on dev. Ordered memberships select the first original chunk. Validate the shipped page and compare a reference implementation on mixed inputs.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
At dev 0cb8fe10f7, ChunkInlineView is reached by the Inline selector on /chunking-playground. Checked all 117 open PRs and current Backlog tasks. No open PR changes the inline renderer or holds TASK-15756. TASK-15723.321 is the audit record, not a separate implementation. Preserve the existing cards/inline keyboard selector and inline click ownership.
ADR assessment: reviewed Docs/ADR/README.md. This replaces a local rendering calculation and preserves the chunk API and existing interactions. No new architectural decision or user documentation is required.
Verified at dev 99bb66c1ae. A final inventory of all 116 open PRs found no change to the renderer or competing implementation record. PR #3269 still mounts the same preview.
Opened the implementation against dev in https://github.com/rmusser01/tldw_server/pull/3765.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
The inline preview resolves each source offset once, sorts distinct boundaries and visits only the segments covered by each chunk. It appends memberships in original chunk order and computes fallback word counts once per covered chunk. For N chunks and K emitted memberships, range indexing takes O(N log N + K) time and O(N + K) storage; source slicing and word counting also scale with the text processed.

At 32, 64, 128 and 256 adjacent chunks, the mounted component reduced start and end reads from 1,088, 4,224, 16,640 and 66,048 each to 32, 64, 128 and 256. Highlight changes triggered zero additional reads. For 32 crossing four-segment chunks, all 128 tooltip memberships remained and text scans fell from 128 to 32.

All 32 focused Vitest cases passed, including 15 new cases. A separate mounted reference check matched all 1,000 ordered triples of ranges over a three-character string. Three Chromium cases verified the shipped /chunking-playground route, keyboard view changes, overlap ordering and highlight ownership in Cards, selectable source text, the final tooltip of 256 adjacent chunks, and the nine overlapping ranges returned by the real local FastAPI words endpoint. The browser replayed its captured response. Scoped TypeScript and ESLint passed. Bandit scanned the touched directory, which contains TypeScript/TSX and no Python source.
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
