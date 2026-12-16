---
id: TASK-16675
title: Check Chat and Notes workspace recovery states in both WebUI themes (#3132)
status: Done
labels:
- frontend
- accessibility
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Current page-level accessibility coverage omits saved Chat failures and Notes load failures. Exercise real workspaces with synthetic responses, keyboard retry and whole-page axe checks.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Check populated and failed Chat with model labels in light and dark themes.
- [x] #2 Check Notes load error and keyboard retry to a populated list in both themes.
- [x] #3 Correct serious and critical accessibility regressions found in these states and retain browser coverage.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. Reuses Notes sidebar focus targets and the existing axe scan helper. Reproduced lost keyboard focus after retry. In apps/tldw-frontend, TLDW_WEB_URL=http://localhost:18175 TLDW_WEB_AUTOSTART=false ./node_modules/.bin/playwright test e2e/smoke/workspace-trials.spec.ts --project=chromium --workers=1 --retries=0 --grep 'Notes load failure|Chat saved reply' passed 4 tests. Eight full-page axe checks in light and dark using synthetic responses and trial flags found no serious or critical violations. In apps/packages/ui, bunx vitest run --maxWorkers=2 NotesSidebar.nl16 NotesListPanel.nl16 NotesSidebar.a11y-toggles NotesListPanel.nl07 NotesListPanel.keyboard chat-notes-color-classes.guard text-on-tint-contrast passed 50 tests. Copy lint, shared hooks, strict TS, ratchet and scoped TypeScript passed. No native screen reader session. No Python changes for Bandit.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Keep focus in the Notes sidebar on keyboard retry, with Arrow Down entering the recovered list. Check pointer behavior and cover Chat replies and failures in both WebUI themes.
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
