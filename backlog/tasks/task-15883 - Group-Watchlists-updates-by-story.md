---
id: TASK-15883
title: Group Watchlists updates by story
status: Done
labels:
- watchlists
- ux
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
The same story from several feeds appears as separate updates. From TASK-15695.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Updates sharing a claim cluster or a near-identical headline from another feed group as one story
- [x] #2 Grouping is a reader option that is off by default and remembered
- [x] #3 Keyboard, selection and read state still work on single updates
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
GET /watchlists/items/stories. Claim clusters are usually absent (claims extraction and Media DB saving are off by default), so headlines work alone: four shared content words covering 80% of the shorter headline, different feeds, within 72 hours. Checked on 361 real articles: two stories, both right. Ceiling: one page of updates; the stop-word list is English.
Renumbered from TASK-15724, which dev also assigned.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
The reader can group the same story from several feeds.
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
