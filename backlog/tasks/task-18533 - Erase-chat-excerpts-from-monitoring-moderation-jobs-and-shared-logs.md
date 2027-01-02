---
id: TASK-18533
title: Erase chat excerpts from monitoring, moderation, jobs and shared logs
status: To Do
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Topic alerts, moderation review, guardian alerts, notification logs, job payloads, the audit fallback queue and agent sessions can keep chat excerpts after chat erasure. Backups keep everything and need a retention policy. See Docs/Design/chat-erasure-inventory.md.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 Each store has an owner decision: erase, expire or keep with a reason
- [ ] #2 A test puts a marker in each store, erases, and finds it in none, with another account's data untouched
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
