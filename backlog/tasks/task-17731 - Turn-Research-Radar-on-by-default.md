---
id: TASK-17731
title: Turn Research Radar on by default
status: Done
labels:
- research-radar
- backend
- docs
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
The owner decided on 2026-12-22 that Radar should be on for every install once merged. Today it needs an explicit switch and a dedicated key, so nobody sees it. Paid and external extras must stay opt-in.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 With no Radar settings, a server with a normal auth secret has Radar on
- [x] #2 RESEARCH_RADAR_ENABLED=0 turns it off, and an invalid dedicated key still disables it
- [x] #3 Without a dedicated key, every process with the same auth secret derives the same purpose-specific key
- [x] #4 Cards, citation watches, ranking, trends and Firecrawl stay off until configured
- [x] #5 Confirmed findings from the independent code review are fixed or filed
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: yes. ADR-352, ADR-353 and ADR-355 record the default, the derived key and the idle-account probe. Two independent reviewers read the branch at a0d3403f343. Results are in the rehearsal log.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Radar is on by default with a key derived from the server's auth secret, and RESEARCH_RADAR_ENABLED=0 turns it off. Extras stay off. The code review's critical and important findings are fixed with tests: idle accounts no longer hold files open, arXiv matches every word, a failed day is retried, a full worker pool uses no attempts, card counts are fast, and five UI problems are gone. TASK-17732 and TASK-17733 hold the rest. The arXiv change was not checked against the live service. The screen-reader review, real daily runs and target-deployment checks are still outstanding.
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
