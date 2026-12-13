---
id: TASK-15906
title: Use typography tokens in shared chat composer controls
status: Done
labels:
- frontend
- accessibility
- design-system
references:
- https://github.com/rmusser01/tldw_server/issues/3132
- Docs/Design/2026-10-02-notes-chat-ux-review.md
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Address the composer typography portion of GitHub #3132 N25. The shared controls used by the WebUI and extension render literal 10–13 px type sizes that bypass the design-system scale.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Shared composer primitives use caption and body tokens for control text and reserve the label token for uppercase section headings.
- [x] #2 A browser regression on the composer preview verifies the computed font sizes at desktop and side-panel widths.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. Use the existing shared typography tokens in composer primitives and cover the computed styles in the existing preview regression suite.
The Chromium typography regression failed before the migration because desktop Send stayed at 13 px while the test changed the body token to 16 px.
Verification on dev at 4d4f8ecc0b passed all 559 composer unit tests, five preview and mobile Chromium tests, a 312 px palette overflow check, WebUI typecheck, and scoped ESLint. Bandit found no Python in the changed scope. The shared UI typecheck reproduced the six baseline test diagnostics.
Combined review PR: https://github.com/rmusser01/tldw_server/pull/3994
Rechecked the typography token changes and desktop/compact browser assertions on the #3994 rebase. The earlier Chromium results are recorded above. Reran all 569 composer unit tests and 283 changed-suite tests with a single React instance. Scoped UI ESLint passed. No Python changes or new design rules. The initial Vitest run loaded a second React in the virtualizer and failed 11 cases before dependency deduplication.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Shared composer controls use the existing body, caption and uppercase label tokens. Palette shortcut hints wrap in narrow layouts, and the Chromium regression checks that desktop and compact components respond to token changes.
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
