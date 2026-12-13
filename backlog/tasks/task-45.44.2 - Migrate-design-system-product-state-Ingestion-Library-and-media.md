---
id: TASK-45.44.2
title: 'Migrate design-system product state: Ingestion, Library, and media'
status: Done
assignee: []
created_date: 2026-05-14 03:19
labels:
- design-system
- webui
- extension
- product-state
dependencies: []
references:
- https://github.com/rmusser01/tldw_server/issues/1659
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

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
- TASK-45.44.2.4 migrates TimelineModal error and empty product-state alerts from AntD Alert to the shared design-system Alert primitive, reducing the baseline from 398 to 396 total exceptions and the Ingestion/Library/media area by 2. PR: https://github.com/rmusser01/tldw_server/pull/1785
- TASK-45.44.2.5 migrates TablePreview generation error and warning product-state alerts from AntD Alert to the shared design-system Alert primitive, reducing the baseline from 396 to 394 total exceptions and the Ingestion/Library/media area by 2. PR: https://github.com/rmusser01/tldw_server/pull/1786
2026-12-12 closeout ([#1659](https://github.com/rmusser01/tldw_server/issues/1659)): Quick Ingest [#4467](https://github.com/rmusser01/tldw_server/pull/4467), Audiobook generation [#4472](https://github.com/rmusser01/tldw_server/pull/4472), Chunking Playground [#4477](https://github.com/rmusser01/tldw_server/pull/4477), Audiobook content input [#4482](https://github.com/rmusser01/tldw_server/pull/4482), and Audiobook status badges [#4493](https://github.com/rmusser01/tldw_server/pull/4493) merged. The final source changes left Ingestion at 0 blocked / 0 active / 4 stale on [merged dev at `e632b4c14d`](https://github.com/rmusser01/tldw_server/commit/e632b4c14d88d15a40eb0fc405fd75fa04f63c2f). This closeout removes the four independently verified stale Audiobook rows. Focused suites and required CI passed for each migration.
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
The closeout verifier confirms zero blocked findings, zero active exceptions, and zero stale rows in this area. Closeout verification: `bun run verify:design-system-state` reports no issues, and the 54 guard tests pass. Bandit was skipped for this baseline and tracker-only closeout; no Python source changed.
<!-- SECTION:FINAL_SUMMARY:END -->
