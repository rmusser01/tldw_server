---
id: TASK-16805
title: Apply shared typography and responsive controls to Chat Compare answer cards
status: Done
labels:
- frontend
- accessibility
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Complete #3132 N25 in PlaygroundCompareCluster, including identity, previews, usage, continuation and per-model replies.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Use shared type roles and control sizes across Compare answer cards.
- [x] #2 Keep long model names, metrics and keyboard actions usable in narrow cards.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. Reuse existing Chat typography and control tokens. ADR-098 stays advisory.
Vitest 19 tests in 10 Compare and layout suites passed. Scoped ESLint and TypeScript, strict project, strict ratchet and diff checks passed. Bandit had no Python to scan. Playwright in Chrome with stub model services and real Compare cards at 320, 390 and 1280 px verified Enter sends only to the named model, preview toggles, 44px touch targets, 12/13px computed text and no page overflow for long provider, answer and model strings.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Use shared type and control sizes for model cards, previews, metadata and continuation actions. Wrap narrow rows and name per-model inputs for assistive technology.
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
