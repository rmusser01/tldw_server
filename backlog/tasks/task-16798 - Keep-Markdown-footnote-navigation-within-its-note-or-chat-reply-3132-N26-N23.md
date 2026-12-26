---
id: TASK-16798
title: Keep Markdown footnote navigation within its note or chat reply (#3132 N26
  N23)
status: Done
labels:
- frontend
- accessibility
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Prevent generated GFM references and backlinks from opening a new tab, changing the route, or focusing another reply with the same footnote.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Scope generated label, reference and definition IDs to their Markdown instance, including repeated references.
- [x] #2 Move keyboard focus both ways without navigation and preserve ordinary external links.
- [x] #3 Verify browser behavior and run the shared UI checks.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. The existing shared renderer retains its parsing, sanitization and external link policies. Only generated GFM footnote targets and focus behavior change.
The regression initially found only 4 unique IDs across 8 elements. From apps/packages/ui, node_modules/.bin/vitest run --maxWorkers=1 Common/__tests__/Markdown wikilinks.markdown-render chat-notes-color-classes.guard passed 135. From apps/tldw-frontend, ./node_modules/.bin/playwright test e2e/smoke/workspace-trials.spec.ts --project=chromium --workers=1 --retries=0 -g 'from a footnote|Chat saved reply' passed 3. The initial extension test expected message navigation from an inline link. Corrected it to verify the existing shortcut contract both on the article and the link. From apps/extension, bun run build:chrome:prod then TLDW_E2E_EXTENSION_HEADLESS=1 TLDW_E2E_SKIP_EXTENSION_BUILD=1 ./node_modules/.bin/playwright test tests/e2e/sidepanel-chat-reading.spec.ts --grep 'preserves the keyboard reading position' --workers=1 --retries=0 passed 4. Local fixtures only. Shared UI lint, strict project and ratchet, WebUI typecheck, extension compile, standalone strict workspace-history check and copy guard with 24 tests passed. No Python changes for Bandit. Native screen reader listening remains pending.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Scope GFM definitions, references and accessible labels per Markdown instance. Activate footnotes and backlinks in place so keyboard users keep the current route and return to the right citation. Keep ordinary external link behavior unchanged.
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
