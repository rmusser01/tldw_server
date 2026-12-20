---
id: TASK-16674
title: Verify routed and failed saved replies in the packaged Chat side panel (#3132)
status: Done
labels:
- frontend
- accessibility
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
The extension reading check currently permits any assistant name and the accessibility ratchet only covers a fresh panel. Exercise the full IndexedDB-to-article path for model attribution and a failed saved reply, with axe scans.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 A restored routed reply exposes the resolved model and a saved model takes precedence over routing metadata.
- [x] #2 A failed saved reply retains its visible status, reading position and content without announcing successful completion.
- [x] #3 The packaged extension passes serious and critical axe checks with populated and failed replies and keeps keyboard navigation working.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. The existing extension fixture and theme tokens cover saved replies without changing storage or routing. Light mode initially failed axe color-contrast on five toolbar captions. Changed all six matching captions including Stop to the muted foreground. In apps/extension, bun run compile and bun run build:chrome:prod passed. TLDW_E2E_EXTENSION_HEADLESS=1 TLDW_E2E_SKIP_EXTENSION_BUILD=1 ./node_modules/.bin/playwright test tests/e2e/sidepanel-chat-reading.spec.ts tests/e2e/sidepanel-bundle-smoke.spec.ts --workers=1 --retries=0 passed 3/3 with the rebuilt artifact. Four whole-page axe scans found no serious or critical violations. Verified model precedence, error status, preserved headings, no false live-region completion, focus and draft retention in dark and light themes. The packaged panel ran in a Chromium tab with synthetic IndexedDB history. The fixture logged its unrelated unread-count 404. Standalone TypeScript lacked Chrome types and aliases. Project-aware changed-file diagnostics were clean and scoped tsc passed with explicit input files and shared ambient types. In apps/packages/ui, bunx vitest run --maxWorkers=2 form.mobile-toolbar.contract body.message-memo ChatReplyAnnouncer chat-notes-color-classes.guard text-on-tint-contrast passed 52 tests in 5 files. Passed node scripts/check-chat-notes-copy.mjs origin/dev, scoped UI tsc, frontend node scripts/check-shared-hooks.mjs, tsc -p tsconfig.strict.json, node scripts/check-strict-ts-ratchet.mjs and git diff --check. No native screen reader session. No Python changes for Bandit.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Improved side panel caption contrast. Packaged Chromium now checks reading and axe results for routed and failed saved replies in both themes.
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
