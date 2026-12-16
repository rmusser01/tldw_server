---
id: TASK-15932
title: Share accessible highlighted code across Markdown and Artifacts
status: Done
labels:
- frontend
- markdown
- accessibility
references:
- https://github.com/rmusser01/tldw_server/issues/3132
- Docs/Design/2026-10-02-notes-chat-ux-review.md
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Continue #3132 N26 by sharing the code rendering used by fenced Markdown and the Artifacts panel. Preserve indentation and aligned gutters while exposing code semantics and hiding decorative line numbers from assistive technology.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Fenced Markdown and code artifacts use native code semantics and exclude gutter numbers from the accessibility tree.
- [x] #2 Code lines keep their alignment and source text, and the existing copy, download and artifact controls continue to work.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. This shares an existing Prism layout and automatic code palette within the common UI package. Each surface keeps its existing controls and spacing.
All three code role regressions failed against the previous rendering. After the migration, 85 focused tests, WebUI typecheck, scoped ESLint and Chromium checks with WebUI and extension styles passed. At 360 px, Chromium verified native code semantics, aligned rows, horizontal scrolling, and visible gutter numbers excluded from the accessibility tree. The shared UI typecheck reproduced the six baseline test diagnostics. Bandit found no Python files in scope.
Combined Markdown PR: https://github.com/rmusser01/tldw_server/pull/4038
Resolved the dev conflict at 5dc32728de by keeping the shared renderer and its theme-backed monospace font in Artifacts. All 394 tests passed across 50 Markdown, code, Artifacts, and Notes suites. A 360 px Chromium fixture opened Artifacts with the keyboard on both stylesheets and verified native code semantics, decorative gutter, horizontal scrolling, and the selected font. Scoped ESLint and git diff --check passed. Shared UI typecheck reproduced the same 32 diagnostics as dev. No Python files changed in the PR.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Fenced Markdown and code artifacts share the highlighted renderer and automatic syntax palette. Their code text has native semantics, decorative line numbers stay visible, and the existing controls retain their behavior.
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
