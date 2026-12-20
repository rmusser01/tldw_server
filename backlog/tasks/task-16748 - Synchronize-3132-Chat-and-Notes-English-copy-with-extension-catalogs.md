---
id: TASK-16748
title: 'Synchronize #3132 Chat and Notes English copy with extension catalogs'
status: Done
labels:
- frontend
- accessibility
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Ensure users of extension message catalogs get the updated labels, accessible guidance and error copy in all changed English namespaces.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Check all six English catalogs changed from dev and mirror branch edits using the extension flattener.
- [x] #2 Preserve extension-only entries and unrelated translations.
- [x] #3 Verify parity and run the locale and workspace suites.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. Use the existing Chrome locale flattener and mirror format. The playground mirror suite failed twice before synchronization. Full sync dry run included unrelated translations, so compare English keys against origin/dev and update branch edits only.
Verified with apps/extension/scripts/sync-public-locales.js flatten and origin/dev. All 591 changed source strings match across six English catalogs. Checked unchanged and extension-only keys are preserved. node --test apps/packages/ui/scripts/check-chat-notes-copy.test.mjs passed 20 tests and node apps/packages/ui/scripts/check-chat-notes-copy.mjs origin/dev passed. From apps/packages/ui, ./node_modules/.bin/vitest run --maxWorkers=2 ResearchWorkspace.stage2.responsive.test locale-mirror locale-copy cockpit-rail-jargon SharedResearchWorkspace. passed 107 tests. The larger workspace suite originally had 34 fixture failures addressed by TASK-16749 and three source folder and reorder failures reproduced separately on origin/dev f77db8f97ae. From apps/extension, bun run build:chrome:prod and TLDW_E2E_EXTENSION_HEADLESS=1 TLDW_E2E_SKIP_EXTENSION_BUILD=1 ./node_modules/.bin/playwright test tests/e2e/sidepanel-chat-reading.spec.ts --workers=1 --retries=0 passed all six. Shared hooks, strict TypeScript, ratchet and diff checks passed. No Python or separate docs needed. No native speech check.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Synchronize 114 missing or stale entries in the English extension catalogs for common, option, playground and sidepanel. Preserve unrelated translation and public-only keys.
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
