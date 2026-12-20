---
id: TASK-16907
title: Group Notes Graph nodes by tag (#3131 N29)
status: Done
labels:
- frontend
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Offer a By tag layout for exploring loaded notes by topic without losing cross-tag links.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Offer an opt-in tag layout in Graph settings with deterministic placement for notes with several tags.
- [x] #2 Keep untagged notes, sources, suggestions and all enabled edges. Preserve existing layout behavior.
- [x] #3 Verify positions, switching layouts and selection with unit tests and Chromium.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. This adds a Cytoscape preset using existing tag membership data and leaves server and storage contracts unchanged.
Three regression cases initially failed for the missing layout and positions. In apps/packages/ui, node_modules/.bin/vitest run --maxWorkers=1 NotesGraphCanvas.graph-view notes-graph-view.test NotesGraphToolbar.i18n passed 32 tests, including 500 untagged nodes and reordered multi-tag memberships. Playwright Chromium at 1440x760 verified two groups, 8 distinct positions, 7 edges and unchanged selection switching to By tag and back to Grid. Extension compile, task ID and 4 backlog format tests passed. No Python changes for Bandit. Only loaded tags participate. Multi-tag notes appear once under their first tag by label.
Shared UI lint, strict TS, strict ratchet, full WebUI typecheck and end-of-file-fixer passed.
PR #5903 shares its original task ID with the earlier Persona SDK PR #5902. Renumbered this task only to preserve both records.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Add By tag to Graph settings. Place each note once by loaded tag, preserve all enabled links and place remaining nodes in a separate block.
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
