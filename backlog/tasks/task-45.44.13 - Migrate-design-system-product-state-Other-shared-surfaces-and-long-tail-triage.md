---
id: TASK-45.44.13
title: 'Migrate design-system product state: Other shared surfaces and long-tail triage'
status: Done
assignee: []
created_date: 2026-05-14 03:20
labels:
- design-system
- webui
- extension
- product-state
dependencies: []
references:
- https://github.com/rmusser01/tldw_server/issues/1670
- Docs/superpowers/specs/2026-05-14-design-system-remaining-work-tracker-design.md
- apps/packages/ui/scripts/design-system-product-state-baseline.json
parent_task_id: TASK-45.44
priority: medium
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Mirror the linked GitHub product-area migration issue. Closure requires zero current product-state baseline exceptions for the owned path map area and the verification gates recorded in the GitHub issue.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 The linked GitHub issue owns current count and public status.
- [x] #2 Implementation PR tasks are created under this child when the area is too broad for one PR.
- [x] #3 Backlog notes record PR links and before/after count evidence.
<!-- AC:END -->

## Definition of Done
<!-- DOD:BEGIN -->
- [x] #1 Acceptance criteria completed
- [x] #2 Tests or verification recorded
- [x] #3 Documentation updated when relevant
- [x] #4 Bandit run for touched code when applicable or document non-code/environment skip
- [x] #5 Final summary added
- [x] #6 Known skips or blockers documented
<!-- DOD:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
- TASK-45.44.13.6 migrates TTS playground and voice-cloning Alert product states to the design-system Alert primitive, removes five TTS baseline exceptions, and is tracked in PR https://github.com/rmusser01/tldw_server/pull/2552.
TASK-45.44.13.7 covers the Kanban and Scheduled Tasks slice and the stale Models entry for #1670. On dev 2053ec5ad4, its before/after owned counts are 26 to 22 blocked, 14 to 13 allowed, and 1 to 0 stale. The remaining findings stay with this parent issue. Verification and browser evidence are recorded in the child task.
2026-12-12 closeout ([#1670](https://github.com/rmusser01/tldw_server/issues/1670)): [#4449](https://github.com/rmusser01/tldw_server/pull/4449), [#4451](https://github.com/rmusser01/tldw_server/pull/4451), [#4452](https://github.com/rmusser01/tldw_server/pull/4452), and [#4455](https://github.com/rmusser01/tldw_server/pull/4455) removed the Calendar Sync, Linked Chatbooks, Collections, and Notes blockers. [#4596](https://github.com/rmusser01/tldw_server/pull/4596) migrated the live Shared With Me feedback and removed the unused duplicate and the last active exception. All 64 focused Shared With Me tests, desktop and mobile Playwright checks, and [rebased required CI](https://github.com/rmusser01/tldw_server/actions/runs/49005875343) passed. Merged area: 0 blocked / 0 active / 0 stale. Draft [#3020](https://github.com/rmusser01/tldw_server/pull/3020) was not changed.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
The closeout verifier confirms zero blocked findings, zero active exceptions, and zero stale rows in this area. Closeout verification: `bun run verify:design-system-state` reports no issues, and the 54 guard tests pass. Bandit was skipped for this baseline and tracker-only closeout; no Python source changed.
<!-- SECTION:FINAL_SUMMARY:END -->
