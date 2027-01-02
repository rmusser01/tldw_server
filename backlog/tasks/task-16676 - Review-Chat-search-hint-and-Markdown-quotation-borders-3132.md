---
id: TASK-16676
title: Review Chat search hint and Markdown quotation borders (#3132)
status: Done
labels:
- frontend
- design
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Address the two side-tab findings in Chat while preserving semantic quotation styling.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Remove the decorative stripe on the search hint.
- [x] #2 Preserve configurable Markdown quote styling and record its exception.
- [x] #3 Verify search hint and quote behavior.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. Uses existing hint surface styling and preserves the semantic blockquote treatment. The side-tab ignore-value for Common/Markdown.tsx was already present and remains file-scoped. In apps/packages/ui, bunx vitest run --maxWorkers=2 RagSearchBar chat-rich-text-style passed 11 tests. Playwright Chromium checked the isolated hint JSX rendered with extension CSS at 320px in light and dark themes for zero left border, visible Dismiss and no overflow. Shared hooks, strict TS, ratchet and scoped TypeScript passed. No native screen reader session. No Python changes for Bandit.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Removed the decorative stripe from the search hint and verified that dismissing it leaves the query field available. Preserved user-configurable quote borders.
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
