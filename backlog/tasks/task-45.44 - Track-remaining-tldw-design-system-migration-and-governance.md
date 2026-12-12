---
id: TASK-45.44
title: Track remaining tldw design-system migration and governance
status: Done
assignee: []
created_date: 2026-05-14 03:07
updated_date: 2026-05-14 03:48
labels:
- design-system
- webui
- extension
dependencies: []
references:
- https://github.com/rmusser01/tldw_server/issues/1655
- Docs/superpowers/specs/2026-05-14-design-system-remaining-work-tracker-design.md
- apps/packages/ui/scripts/design-system-product-state-baseline.json
- Docs/Design/tldw_web_design_system_baseline_reporting.md
parent_task_id: TASK-45
priority: medium
documentation:
- Docs/Design/tldw_web_design_system_baseline_reporting.md
modified_files:
- backlog/tasks/task-45.44 - Track-remaining-tldw-design-system-migration-and-governance.md
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Mirror the GitHub epic for the remaining tldw WebUI and extension design-system migration and governance program. GitHub owns current counts and public status; Backlog owns execution notes, verification evidence, and PR history.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 All product-area and governance GitHub issues are linked from this parent.
- [x] #2 Backlog child tasks exist for every GitHub sub-issue.
- [x] #3 The parent records the baseline snapshot and source-of-truth rules from the approved spec.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Tracker created: GitHub epic https://github.com/rmusser01/tldw_server/issues/1655 plus 13 product-area migration issues and 6 governance issues are linked from the epic. Backlog child tasks TASK-45.44.1 through TASK-45.44.19 mirror the GitHub sub-issues.

2026-06-09 progress: TASK-45.53 routes KnowledgeQA SetupDiagnostics Ready/Blocked labels through the shared design-system state registry. Focused KnowledgeQA diagnostics tests pass, and a direct product-state guard scan over SetupDiagnostics reports zero findings. The full product-state verifier no longer reports KnowledgeQA; remaining blocking canonical-label findings are Onboarding FirstChatStep Retrying and two ACP readiness Setup required labels.
2026-12-12 closeout ([#1655](https://github.com/rmusser01/tldw_server/issues/1655)): The final migration [#4596](https://github.com/rmusser01/tldw_server/pull/4596) landed on [merged dev at `e632b4c14d`](https://github.com/rmusser01/tldw_server/commit/e632b4c14d88d15a40eb0fc405fd75fa04f63c2f), leaving zero blocked findings, zero active exceptions, and eight stale rows (four each for Ingestion and Settings). This PR removes those exact verified-stale rows. The original baseline of 500 rows is now empty. All 13 product-area tasks and six governance tasks are reconciled, including the ownership inventory delivered by [#1286](https://github.com/rmusser01/tldw_server/pull/1286). GitHub remains the source of truth for issue status, and issue closure follows verification on merged dev.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Definition of Done
<!-- DOD:BEGIN -->
- [x] #1 Acceptance criteria completed
- [x] #2 Tests or verification recorded
- [x] #3 Documentation updated when relevant
- [x] #4 Bandit run for touched code when applicable or document non-code/environment skip
- [x] #5 Final summary added
- [x] #6 Known skips or blockers documented
<!-- DOD:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Completed the approved WebUI and extension product-state migration and governance scope. The closeout candidate has zero blocked findings, zero active exceptions, zero stale rows, and no invalid baseline rows. Closeout verification: `bun run verify:design-system-state` reports no issues, and the 54 guard tests pass. Bandit was skipped for this baseline and tracker-only closeout; no Python source changed. Advisory-only styling follow-up, draft [#3020](https://github.com/rmusser01/tldw_server/pull/3020), and Review pagination [#3149](https://github.com/rmusser01/tldw_server/issues/3149) are outside this closeout.
<!-- SECTION:FINAL_SUMMARY:END -->
