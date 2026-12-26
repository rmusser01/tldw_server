---
id: TASK-18274
title: Stop the Scheduler payload filter from rejecting ordinary article text
status: To Do
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Scheduler._contains_suspicious_content and _has_code_injection match fragments such as "requests.", "../", "open(" and "eval(" anywhere in a payload, prose included. A Watchlist audio briefing carries article titles and summaries, so one sentence ending in "requests." fails the audio with scheduler_submit_failed. Retry audio sends the same text and fails again, and the email or Chatbook delivery that waits for the audio is never queued. Found in the Opus review of TASK-18263. The most common trigger is an ellipsis: the check runs on the JSON text, where "..." before a line break, a double quote or a non-ASCII character becomes "...\\n" and matches the "..\\" path pattern. "socket.", "profile(s)", "Union select committee" and https://requests.readthedocs.io are rejected too. The status is enqueue_failed, so Radar never retries by itself. The filter is shared by every Scheduler job, so loosening it needs an owner decision.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 An audio briefing whose items contain "requests.", "socket.", "../", "open(", an ellipsis before a line break, quote or non-ASCII character, or such a source URL is queued
- [ ] #2 Handler names, queue names and payload keys are still checked
- [ ] #3 The owner has approved which payload text is no longer checked
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
<!-- SECTION:FINAL_SUMMARY:END -->

## Definition of Done
<!-- DOD:BEGIN -->
- [ ] #1 Acceptance criteria completed
- [ ] #2 Tests or verification recorded
- [ ] #3 Documentation updated when relevant
- [ ] #4 Bandit run for touched code when applicable or document non-code/environment skip
- [ ] #5 Final summary added
- [ ] #6 Known skips or blockers documented
<!-- DOD:END -->
