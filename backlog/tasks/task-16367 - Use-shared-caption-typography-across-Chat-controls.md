---
id: TASK-16367
title: Use shared caption typography across Chat controls
status: Done
labels:
- frontend
- chat
- design-system
references:
- https://github.com/rmusser01/tldw_server/issues/3132
- Docs/ADR/098-advisory-ui-design-drift-reporting.md
- Docs/Design/2026-10-02-notes-chat-ux-review.md
- https://github.com/rmusser01/tldw_server/pull/4204
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Apply the #3132 N25 type scale to Chat captions, supporting labels, and compact metadata in files clear of existing PRs.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Chat supporting text uses the shared caption token and uppercase section headings use the label token.
- [x] #2 The WebUI and extension still compile those classes and focused Chat controls, message actions, and retrieval tests pass.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR assessment: follow the existing typography tokens and the advisory policy in Docs/ADR/098-advisory-ui-design-drift-reporting.md. Plan: confirm the active PR boundaries, migrate the observed pixel sizes by text role, and verify the styles and affected behavior in both clients.
Replaced 80 literal 10px and 11px sizes across 23 Chat files after checking the full existing PR file inventory and 18 recent PRs. The changes use 76 caption tokens and four uppercase label tokens. All 172 tests passed across 19 focused suites. Tailwind compiled both tokens for the WebUI and extension, and Chromium confirmed their default and overridden sizes using those generated stylesheets. Scoped ESLint passed with existing warnings. Bandit found no Python in the touched UI scope.
Renumbered from TASK-15998 during review of #4204 to avoid a task collision on dev under ADR-084.
Rebased #4204 onto a5128547dd. Only typography changed across the 23 components. Retained current rail visibility and template colors. 280 tests passed with one React instance. All 15 failures in cockpit-shell and cockpit-controls also failed on unmodified dev with the same assertions. ESLint reported 59 warnings and no errors. No Python files changed. TASK-15998 became TASK-16367.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Shared caption and label typography now covers the scoped Chat controls, message actions and sources, and side-panel retrieval settings. The update changes font utility classes and follows the advisory policy in ADR-098.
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
