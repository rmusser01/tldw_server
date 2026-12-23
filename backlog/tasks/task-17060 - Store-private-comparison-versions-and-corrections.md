---
id: TASK-17060
title: Store private comparison versions and corrections
status: Done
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
updated_date: 2026-12-23 01:49
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Stage 2 of the Disagreement Explorer plan. The owner accepted ADR-349 on 2026-12-22. Waits for the decision in TASK-17058, which sets the stored position shape.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Private comparison versions, corrections and undo work on SQLite and PostgreSQL under the owner's scope.
- [x] #2 Concurrent edits and repeated requests cannot overwrite a correction or create a second result.
- [x] #3 No comparison data reaches history, Sync, clones, exports, Jobs status or logs.
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
Follow the Stage 2 steps in Docs/superpowers/plans/2026-12-17-disagreement-explorer.md. Tests first in test_comparison_store.py. Schema steps 106 on SQLite and 112 on PostgreSQL. Five private tables: heads, operations, runs, versions and candidates. ADR required: yes, ADR-349, accepted 2026-12-22.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Five private tables hold comparisons: heads, operations, runs, versions and candidates (SQLite step 106, PostgreSQL step 112). The rulings are under "Stage 2 implementation notes" in the plan.
An independent review of d219efd1d30 found nothing critical and six important problems. All six are fixed, and each fix has a test that failed first:
1. Adding, reviewing or reordering any source closed every saved comparison. Link versions no longer count as a change of input.
2. Repeated scope words were compared by place, so valid scope was lost. Words are compared now.
3. "5 mg" was found inside "1.5 mg", and a judge quote only had to touch the scope words.
4. A timeout, a throttled call or an unreadable reply was reported as a refusal. It is now "not checked".
5. A long line of dashes took 20 seconds to read.
6. Extra spaces in the question blocked saving.
Smaller findings fixed: units that differ only in case, lost caveats, one provider failure ending the whole run, repeated staging, a note that could not be removed, results left after workspace deletion, revision numbers reused after a restore, and PostgreSQL tables outside the public schema.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Private comparisons can be saved, corrected, undone and rerun on SQLite and PostgreSQL, under the owner's scope only. A database restore closes them until the owner runs them again.
Not covered: no real model was used. Jobs status is tested in Stage 3, because no job exists yet. The test that private text stays out of logs runs on SQLite with one kind of failure. Plan step 3.5 widens it.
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
