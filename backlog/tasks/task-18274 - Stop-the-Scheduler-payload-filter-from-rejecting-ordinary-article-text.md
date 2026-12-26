---
id: TASK-18274
title: Stop the Scheduler payload filter from rejecting ordinary article text
status: To Do
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Scheduler._contains_suspicious_content and _has_code_injection match fragments such as "requests.", "../", "open(" and "eval(" anywhere in a payload, prose included. A Watchlist audio briefing carries article titles and summaries, so one sentence ending in "requests." fails the audio with scheduler_submit_failed. Retry audio sends the same text and fails again, and the email or Chatbook delivery that waits for the audio is never queued. Found in the Opus review of TASK-18263. The filter is shared by every Scheduler job, so loosening it needs an owner decision.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 An audio briefing whose items contain "requests.", "../" or "open(" is queued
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
