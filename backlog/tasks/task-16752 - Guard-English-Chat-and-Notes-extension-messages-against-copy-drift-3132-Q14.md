---
id: TASK-16752
title: Guard English Chat and Notes extension messages against copy drift (#3132 Q14)
status: Done
labels:
- frontend
- testing
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
The glossary currently checks the source strings alone. Enforce that the extension mirrors the same scoped copy, including previously missed Notes and Chat keys.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Fail the existing CI catalog audit for missing or stale English extension messages.
- [x] #2 Match Chrome key normalization for dotted, nested and plural keys and leave unrelated extension-only entries untouched.
- [x] #3 Repair existing in-scope gaps and verify source and extension consistency.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. Reuse the existing extension generator and the scope of the Chat and Notes catalog test already run by frontend-required.
Red test initially accepted a missing extension catalog. The complete audit found 94 absent strings and one stale label. node --test apps/packages/ui/scripts/check-chat-notes-copy.test.mjs passed 21 tests. node apps/packages/ui/scripts/check-chat-notes-copy.mjs origin/dev --check-mirrors passed. python -m pytest -q tldw_Server_API/tests/CI/test_frontend_required_workflow.py::test_frontend_required_lints_chat_and_notes_copy_for_changed_dev_prs passed. From apps/extension, ../packages/ui/node_modules/.bin/vitest run tests/unit/sync-public-locales.test.ts passed one test. bun run compile, bun run build:chrome:prod and byte comparisons of both packaged catalogs passed. TLDW_E2E_EXTENSION_HEADLESS=1 TLDW_E2E_SKIP_EXTENSION_BUILD=1 ./node_modules/.bin/playwright test tests/e2e/notes-ux.spec.ts --grep 'workspace trials' --workers=1 --retries=0 passed one. Shared hooks lint, strict TypeScript and ratchet, locale sync dry run and diff checks passed. English scope only. No Python edits for Bandit or new docs needed.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Check the English extension messages against the same source keys as the Chat and Notes glossary during the required CI test. Reuse Chrome key normalization, delay CLI directory reads until sync, and sync 95 existing discrepancies without rewriting unrelated keys.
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
