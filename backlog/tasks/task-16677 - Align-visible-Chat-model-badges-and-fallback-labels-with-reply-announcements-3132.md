---
id: TASK-16677
title: Align visible Chat model badges and fallback labels with reply announcements
  (#3132)
status: Done
labels:
- frontend
- accessibility
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Saved and routed replies can show transport prefixes and a spurious fallback when model IDs differ only by that prefix. Keep internal metadata untouched.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Use readable labels for the model badge and tooltip.
- [x] #2 Remove transport prefixes from routing targets without hiding real fallback or local tags.
- [x] #3 Verify routed and recorded replies in packaged Chat.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. Reuses existing Chat presentation helpers without changing routing or stored history. In apps/packages/ui, bunx vitest run --maxWorkers=2 Message.error-recovery Message.routing-fallback routing-fallback-audit chat-model-label message-usage reproduced 5 failures before the change and passed 239 tests after it. In apps/extension, bun run build:chrome:prod and bun run compile passed. TLDW_E2E_EXTENSION_HEADLESS=1 TLDW_E2E_SKIP_EXTENSION_BUILD=1 ./node_modules/.bin/playwright test tests/e2e/sidepanel-chat-reading.spec.ts tests/e2e/sidepanel-bundle-smoke.spec.ts --workers=1 --retries=0 passed 3 tests with synthetic history in packaged Chromium including both themes, keyboard navigation and axe checks. Scoped UI and extension TypeScript, copy lint, shared hooks, strict TS and strict ratchet passed. No native screen reader session. No Python changes for Bandit.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Use the announced model in the badge and title. Ignore transport prefixes when comparing routes, preserve local tags and explicit fallback evidence, and avoid pairing a recorded reply with a stale model provider.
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
