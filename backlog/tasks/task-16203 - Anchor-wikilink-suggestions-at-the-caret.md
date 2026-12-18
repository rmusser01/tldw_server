---
id: TASK-16203
title: Anchor wikilink suggestions at the caret
status: Done
labels:
- ui
- notes
- ux
references:
- Docs/Design/2026-12-11-notes-ux-review-round2.md
- backlog/tasks/task-16200 - Notes-round-2-remaining-backlog-P2-P3.md
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
R2-LNK-03 (P2, M). The [[ suggestions are pinned to the editor's bottom edge, not the caret (observed: list at y=664, caret line ~y=404).

ADR check: ADR-031 lossless Markdown unaffected (presentation only).
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Suggestions appear next to the caret in Markdown and Rich
- [x] #2 Keyboard and screen-reader behaviour (AX-12 listbox) is unchanged
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
- `WikilinkSuggestionList` measures the caret line of the editor in its own wrapper. In Rich it reads the selection range; in a Markdown textarea, which has no caret API, it lays out the text before the caret in a hidden copy of the textarea. The list opens 4 px under that line, or above it when there is less than 240 px below and more room above. If the caret can't be measured, the list keeps its old place at the bottom. No call site changed.
- The listbox, its ids, `aria-activedescendant` and the count announcement are unchanged (AX-12), and all 21 wikilink test files pass.
- Known ceiling: the position is re-measured when the query changes, not when the editor scrolls while the list is open.
- Live (`p24-before` → `p24-after`, 1440, `[[` typed on line 7):
  - Markdown: the list moved from 83 px below the caret line to directly under it.
  - Rich: the list used to cover the line being typed; it now opens just above it.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Wikilink suggestions now open at the caret line in both editors and flip above it near the bottom. Covered by a new unit test (`WikilinkSuggestionList.caret-anchor`), the 21 wikilink files (245 tests) and live spec `p24`. Typecheck: no new diagnostics. Bandit: no Python touched.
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
