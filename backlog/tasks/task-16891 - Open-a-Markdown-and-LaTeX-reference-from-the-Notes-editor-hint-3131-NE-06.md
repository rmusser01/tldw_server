---
id: TASK-16891
title: Open a Markdown and LaTeX reference from the Notes editor hint (#3131 NE-06)
status: Done
labels:
- frontend
- accessibility
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Give writers examples of lists, headings, links and math in Edit and Split without losing draft text or leaving Notes.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Activate the existing support hint in Markdown Edit and Split to see practical syntax examples.
- [x] #2 Support keyboard opening, Escape and focus return. Preserve draft, rich mode and accessible descriptions.
- [x] #3 Verify keyboard behavior and narrow layout in Chromium, focused tests and frontend gates.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. This adds contextual help to the existing Markdown editor under ADR-142 and does not change note storage, formatting, or the editor model.
Both regression cases initially failed for the missing button. Chromium exposed portal focus timing and textarea overlap at 320px. Verified in apps/packages/ui with node_modules/.bin/vitest run --maxWorkers=1 NotesManagerPage.stage2.editor-modes NotesManagerPage.stage1.editor-reliability NotesManagerPage.stage40.advanced-editing-navigation NotesManagerPage.first-run-layout notes-editor-hints NotesManagerPage.stage23.responsive-layout NotesManagerPage.stage19.accessibility-skip-links (77 passed). In apps/tldw-frontend, TLDW_WEB_AUTOSTART=false TLDW_WEB_URL=http://localhost:18311 ./node_modules/.bin/playwright test e2e/smoke/notes-markdown-help.spec.ts --project=chromium --workers=1 --retries=0 --reporter=line --output=/private/tmp/3131help passed both 320px and 1440px with local notes fixtures. Shared hooks, strict TS, strict ratchet, WebUI typecheck and extension compile passed. No Python changes for Bandit.
Renumbered to avoid a collision with #5893.
PR #5895 verification. The new Edit and Split help cases repeatedly exceeded 10 seconds on a loaded host. Timing showed that repeated whole-page button queries took 6 to 7 seconds per lookup. Render one page per test in beforeEach, scope mode buttons to the named group and look up the help trigger by its accessible label. Explicit role, visible trigger, accessible name, description, focus return and draft checks cover both modes. All eight cases in the editor modes and hint suites passed with their original timeouts. Shared UI ESLint passed. Test-only change under ADR-142, no new ADR or Python scope for Bandit.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Open localized Markdown and LaTeX examples from the hint in Edit and Split. Reserve space in the editor scroll area and restore keyboard focus on Escape.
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
