---
id: TASK-16395
title: 'GitHub #3132: Use shared typography in Chat inspection and sync conflicts'
status: Done
labels:
- frontend
- typography
- chat
- github
references:
- https://github.com/rmusser01/tldw_server/issues/3132
- Docs/ADR/098-advisory-ui-design-drift-reporting.md
- https://github.com/rmusser01/tldw_server/pull/4447
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Migrate arbitrary pixel font sizes in the Chat Conversation inspector and sync-conflict drawer to the shared caption role for metadata, counts, and comparison labels.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Context, Usage & Cost, and Exchange History supporting text use the configured caption scale.
- [x] #2 Sync conflict revisions and the two version labels use the configured caption scale.
- [x] #3 Current inspection and conflict resolution controls remain operable at narrow widths.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR assessment: this adopts the existing typography authority and follows ADR-098 (Docs/ADR/098-advisory-ui-design-drift-reporting.md). The approved shared scale in DESIGN.md and #3132 N25 governs the migration.
All three Conversation inspector tests passed. Chromium exercised the production components with both app stylesheets at 360 px and 1100 px, validated the 12 px caption default and theme override, and exercised tabs, details, and Keep Both by keyboard. Scoped ESLint and the typography scan passed. Shared UI TypeScript reproduced the 32 dev diagnostics. Bandit was inapplicable for the TypeScript and Markdown scope.
Rebased #4447 onto c2debac59f. Renumbered from TASK-16155 because dev uses that ID for another task. New ID TASK-16395. Checked the inspector and conflict drawer text controls. 3 tests and scoped ESLint passed. No Python code changed.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Moved 32 metric, metadata, diagnostic and sync comparison text styles to the shared caption role.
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
