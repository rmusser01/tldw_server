---
id: TASK-16717
title: Use shared plain text for Chat draft, prompt and imported snippet previews
  (#3132 N26)
status: Done
labels:
- frontend
- accessibility
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Remove raw Markdown and unsafe character slicing from recovery choices, library prompt descriptions and side panel handoff excerpts without modifying source content.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Render meaningful bounded plain text in all three previews
- [x] #2 Recover drafts and select prompts with original source intact
- [x] #3 Verify Unicode boundaries and browser behavior
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. Reuse the existing presentation helper and its grapheme-aware clipper. Page selections already contain literal text and must not be parsed as Markdown.
Shared UI vitest run --maxWorkers=1 ChatDraftRecovery.test.tsx InstructionsSheet.test.tsx sidepanel-chat-handoff-import.test.tsx plain-text-preview.test.ts failed on the three new cases before changes and passed 224 tests after adding fallback cases. Playwright Chrome via node /private/tmp/verify717.cjs passed at 320 and 1440px with real UI components and fixture store, verifying intact emoji, literal selections and original Markdown recovery and prompt use. Frontend node scripts/check-shared-hooks.mjs, tsc -p tsconfig.strict.json, node scripts/check-strict-ts-ratchet.mjs passed. Scoped tsc --noEmit -p /private/tmp/ui717.json passed with packages/ui tsconfig. The extra WebUI probe uses the Next router shim which rejects existing test MemoryRouter initialEntries props. No Python changes for Bandit, no workflow or docs change.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Use shared Markdown excerpts for draft recovery and prompt descriptions, and reuse grapheme-aware clipping for literal page selections. Preserve original content and identify truncated selections.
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
