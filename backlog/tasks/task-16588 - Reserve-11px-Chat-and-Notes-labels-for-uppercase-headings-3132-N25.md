---
id: TASK-16588
title: Reserve 11px Chat and Notes labels for uppercase headings (#3132 N25)
status: Done
labels:
- frontend
- accessibility
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Enforce the uppercase-only exception in the required type guard. Give counters, time, hints and status copy a readable caption size and make section headings explicit.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Reject text-label without an uppercase utility in the same static class list, covering variants and avoiding unrelated attributes.
- [x] #2 Correct all flagged uses across WebUI and extension, retaining 11px uppercase section labels and checking 12px captions, narrow views and typography tests.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. Extends the existing Chat and Notes typography guard using the shared class tokenizer. The new guard fixture and two component tests failed before implementation. bunx vitest run --maxWorkers=2 drift-rules drift-report drift-tokens drift-cli RolePlaySetupDrawer ComposerStyleSettings ComposerTextarea MessageActionsBar ReasoningBlock EmptySidePanel SidepanelChatForm PlaygroundForm.openui-mode mobile-composer-layout chat-notes-color-classes.guard.test.ts passed 449 tests in 18 files. bunx vitest run --maxWorkers=2 src/components/Sidepanel/Chat/__tests__/empty. src/components/Sidepanel/Chat/__tests__/form.draft-ownership src/components/Sidepanel/Chat/__tests__/form.suggestions-combobox src/components/Sidepanel/Chat/__tests__/form.model-validation src/components/Sidepanel/Chat/__tests__/form.mobile-toolbar src/components/Sidepanel/Chat/__tests__/form.persistence-label passed 88 tests in 8 files. Playwright Chrome node /private/tmp/work588/browser.cjs passed 10 cases using rendered components and stubbed hooks with WebUI and extension styles at 320, 375, 768, 1024 and 1920px. Verified draft status and focus, timing, first-run help, settings card widths and caption sizes. Shared UI lint, strict and scoped TypeScript, strict ratchet, copy lint and six tests, and diff checks passed. No Python files for Bandit.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
The required type guard now checks for an uppercase utility in the same static class list as the 11px label token. Role-play section titles use uppercase labels. Draft notices, duration, hints, action labels and composer version and status text use 12px captions.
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
