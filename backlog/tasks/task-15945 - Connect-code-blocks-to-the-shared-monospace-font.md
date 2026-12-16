---
id: TASK-15945
title: Connect code blocks to the shared monospace font
status: Done
labels:
- frontend
- typography
- design-system
references:
- https://github.com/rmusser01/tldw_server/issues/3132
- Docs/Design/2026-10-02-notes-chat-ux-review.md
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Continue #3132 by resolving the existing code font variable to the shared theme font. Fenced code, Artifacts and syntax previews currently fall back to the surrounding proportional font.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Code renderers resolve the shared monospace font on the WebUI and extension.
- [x] #2 Code follows default, custom, and reset monospace theme settings.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. The shared stylesheet resolves the existing code-renderer alias through the established monospace theme token.
The regression reproduced a proportional fallback in Chromium and the missing token in Vitest. The repaired stylesheet passed default, custom and reset font checks in Chromium with both client configurations. All 235 focused tests and scoped ESLint passed. The shared UI typecheck matched the 12 errors on clean dev. Bandit found no Python files in scope. The shared stylesheet merged cleanly with the checked heads of PRs #3953 and #3728.
Combined Markdown PR: https://github.com/rmusser01/tldw_server/pull/4038
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
The shared stylesheet maps the existing highlighted-code font variable to the theme monospace stack. Code fences, Artifacts and syntax previews in both clients now follow the same default and custom font setting.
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
