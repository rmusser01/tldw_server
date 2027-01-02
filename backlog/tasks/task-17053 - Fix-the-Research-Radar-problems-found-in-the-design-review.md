---
id: TASK-17053
title: Fix the Research Radar problems found in the design review
status: Done
labels:
- research-radar
- backend
- frontend
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
A design review before merging found ways Radar can miss papers, lose briefings, repeat paid analysis, and leave papers stuck as restricted. Radar is off by default, so no user is affected yet.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Papers announced or indexed late within the documented overlap are found, and history before the first window raises no alert
- [x] #2 An untitled record or a changed result count cannot stop later collection
- [x] #3 One preprint reported by OpenAlex and arXiv is one paper
- [x] #4 An interrupted scheduled check still produces that day's single briefing
- [x] #5 Unchanged evidence is not analyzed again, and a model outage delays cards without failing them
- [x] #6 A briefing waits a bounded time for its cards, and another provider's missing abstract cannot hide a usable one
- [x] #7 The card query uses an index for every join on SQLite
- [x] #8 Handoff recovers after an analysis edit or a deleted copy, and gives the real reason when it cannot continue
- [x] #9 Trends ignores the partly collected last day, and ranking excludes the reader's own copies of tested papers
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: yes. Updates ADR-352, ADR-353, ADR-354, ADR-356 and ADR-357, which the owner approved on 2026-12-22. Test results are in Docs/Runbooks/research_radar_rehearsal_2026-12-21.md under Design review. Known limit: with a low record limit, a busy topic can need several checks to reread its overlap (TASK-17051).
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Fixed the 13 problems from the design review in collection, briefings, cards, handoff, trends and ranking, each with a test that failed first. Skipped records now show in the coverage line in all languages. Also fixed four type findings from CI. Smaller findings are filed as TASK-17033 and TASK-17041 to TASK-17052.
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
