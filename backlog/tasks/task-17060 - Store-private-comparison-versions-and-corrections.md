---
id: TASK-17060
title: Store private comparison versions and corrections
status: In Progress
created_date: 2026-12-22 22:49
dependencies:
- TASK-17058
- TASK-17059
labels:
- research-workspace
- studio
references:
- Docs/superpowers/plans/2026-12-17-disagreement-explorer.md
- Docs/ADR/349-workspace-private-comparison-drafts.md
updated_date: 2026-12-22 23:19
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Stage 2 of the Disagreement Explorer plan. The owner accepted ADR-349 on 2026-12-22. Waits for the decision in TASK-17058, which sets the stored position shape.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 Private comparison versions, corrections and undo work on SQLite and PostgreSQL under the owner's scope.
- [ ] #2 Concurrent edits and repeated requests cannot overwrite a correction or create a second result.
- [ ] #3 No comparison data reaches history, Sync, clones, exports, Jobs status or logs.
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
Follow the Stage 2 steps in Docs/superpowers/plans/2026-12-17-disagreement-explorer.md. Tests first in test_comparison_store.py. Schema steps 106 on SQLite and 112 on PostgreSQL. Five private tables: heads, operations, runs, versions and candidates. ADR required: yes, ADR-349, accepted 2026-12-22.
<!-- SECTION:PLAN:END -->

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
