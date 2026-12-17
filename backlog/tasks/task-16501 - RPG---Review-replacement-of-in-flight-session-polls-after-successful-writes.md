---
id: TASK-16501
title: RPG - Review replacement of in-flight session polls after successful writes
status: To Do
labels:
- rpg
- webui
- performance
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
During TASK-16500, Chrome canceled a shared-session poll after a player action and an owner-session poll after GM receipt recovery. Both were immediately replaced with successful fresh reads. Assess whether any redundant work can be avoided while keeping post-write freshness. These mutable reads are separate from the fixed journal windows covered by TASK-16499.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 Cover both polling races with tests that exercise a server read started before the write.
- [ ] #2 Confirm the post-write state is shown promptly, preserve scope and revocation handling and document which cancellations are intentional.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
See Docs/superpowers/evidence/TASK-16500/README.md. Player GET was aborted at 1438 ms and the replacement returned HTTP 200 in 2195 ms. Owner GET was aborted at 600 ms and the replacement returned HTTP 200 in 2699 ms. No lost user action or duplicate completion.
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
