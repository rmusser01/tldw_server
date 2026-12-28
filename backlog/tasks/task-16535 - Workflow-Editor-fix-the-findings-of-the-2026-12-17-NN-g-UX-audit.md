---
id: TASK-16535
title: 'Workflow Editor: fix the findings of the 2026-12-17 NN/g UX audit'
status: To Do
labels:
- ux
- workflows
- frontend
references:
- Docs/Plans/2026-12-17-workflow-editor-nng-ux-audit.md
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
The /workflow-editor page (nav label 'Workflows') scored 14/40 in a live NN/g heuristic audit on dev @ 99539ddd47 (Docs/Plans/2026-12-17-workflow-editor-nng-ux-audit.md). Four findings block the core jobs: unsaved work is lost on reload or tab close, steps are offered that can never be saved, the approval card does not show what is being approved, and steps cannot be connected from the keyboard. Each subtask is one reviewable fix; TASK-16535.20 is the server prerequisite for the run-output and timestamp fixes. The doc has the evidence and the recommended order.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 Every subtask is Done, or closed with the reason recorded
- [ ] #2 A follow-up audit re-walks all ten tasks of this audit (open cold; build; save and run; approve; fail; reopen saved; Branch; leave with unsaved changes; 390 px; keyboard only) and records the new score
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. The fixes change the editor and add fields to existing Workflows API responses (TASK-16535.20); no new module, store or endpoint. Recommended order is in the audit doc.
Renumbered from TASK-16534 before the first push: two open PRs (#5853, #5854) took that id first.
2026-12-18 close-out of the six quick wins:
- #5861 closes .2 and .9.
- #5866 closes .1, .7 and .15.
- #5874 closes .13.
Their reviews produced follow-ups:
- .22 through .26, filed here;
- notes on .14, .18 and .21.
Plan: Docs/superpowers/plans/2026-12-17-workflow-editor-ux-quick-wins.md.
2026-12-18 update: the owner folded #5866 and #5874 into #5861, because the arm-order dev queue is about a week deep. All six quick wins land in #5861.
2026-12-18 backend batch:
- .5 and .20 are Done, and .19's server half is done. All land in #5842, folded in with TASK-13950.202 and TASK-13920.
- Plan: Docs/superpowers/plans/2026-12-18-workflows-backend-batch.md.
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
