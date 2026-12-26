---
id: TASK-16852
title: Render Chat Knowledge generated answers with the shared Markdown preview (#3132)
status: Done
labels:
- frontend
- accessibility
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Generated answer cards currently bypass the shared renderer. Align heading structure, code, math, table reflow and image handling while keeping the source-first flow.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Render document Markdown under the generated answer heading, including accessible tables, math and code, and prevent automatic external image loading.
- [x] #2 Keep focus, raw copy/insert actions and narrow layouts working and verify with keyboard and browser checks.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. Uses the existing shared document renderer and limits table artifact actions to supported hosts. bunx vitest run --maxWorkers=2 components/Knowledge/ Common/__tests__/Markdown Common/__tests__/TableBlock RagSearchBar.test.tsx QuickChatTranscript.test.tsx passed 199 tests across 31 files after three red regressions. Chrome Playwright mounted the generated answer with real Markdown and table components and simulated Pro mode at 320/375/768/1024/1920px. Verified heading focus, h5, math, stacked and wide table modes, external image blocking, no artifact opening, keyboard Copy and Insert preserving the answer, and no overflow. Shared UI lint, strict and scoped TS, strict ratchet, copy lint plus five tests and git diff --check passed. No touched Python.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Render generated Q&A answers in the shared Markdown preview. Keep document headings below the answer title and prevent preview tables from launching artifacts while preserving CSV controls.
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
