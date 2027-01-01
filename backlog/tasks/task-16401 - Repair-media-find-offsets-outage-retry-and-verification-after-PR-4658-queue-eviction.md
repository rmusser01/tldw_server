---
id: TASK-16401
title: Repair media find offsets, outage retry and verification after PR 4658 queue
  eviction
status: Done
labels:
- media
- frontend
- review
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
PR #4658 failed its required checks twice. Review reproduced broken matches after Unicode case expansion and a suppressed search after an outage. Keep search results and the handoff flows usable and verify the updated media routes.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Plain and rich find preserve original positions and literal queries.
- [x] #2 Retry by pressing Enter after a transport failure restores the same search.
- [x] #3 Restore frontend lint and end-of-file checks and verify the browser journeys and affected tests.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Review of https://github.com/rmusser01/tldw_server/pull/4658. ADR assessment complete. ADR-143 and ADR-144 govern existing Media and Flashcards destinations. No new architecture decision required. Review plan is to reproduce failures, apply scoped corrections, and verify against current dev.
Reproduced lowercasing offsets [2,4,7] instead of [1,3,6], IndexSizeError and Enter suppression on the evicted head. GitHub run 49071230733 confirmed five hook naming errors and two JSON final newlines.
Restored paginated selection visibility. After two outdated compare URLs and the old mobile label were corrected, Chromium showed an invisible action in landscape at 844 by 390. The hidden outer sidebar had scrolled 130 px, pushing the sticky toolbar above its viewport. Overflow clip leaves the inner rail as the sole scroll container. Preserved visibility, selection, undo and trash assertions. Generated the OpenAPI fingerprint from this head. Comparing exports against dev found only MediaDetailResponse.author and safe_metadata added, with identical paths.
Verification on the corrected checkout passed 988 UI tests in 112 files, 260 backend tests including active database import coverage, 25 API artifact tests and four Chromium workflows without retries. Five more browser checks passed for results visibility across viewport sizes and bulk mode. Frontend typecheck passed. Scoped ESLint passed. No additional Ruff or Bandit findings against dev outside test assertions. GitHub required checks must run on the published commit.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Find now measures matches on the original source and escapes literal queries. Completed transport failures allow the same search again. Prevented bulk actions from scrolling offscreen during pagination. Corrected the browser and storage fixtures, renamed the viewport helper, refreshed API metadata and restored both JSON file endings. ADR-143 and ADR-144 still apply.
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
