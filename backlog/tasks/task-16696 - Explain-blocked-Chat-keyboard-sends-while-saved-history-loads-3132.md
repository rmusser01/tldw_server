---
id: TASK-16696
title: Explain blocked Chat keyboard sends while saved history loads (#3132)
status: Done
labels:
- frontend
- accessibility
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
After Stop, Enter can be pressed before the saved conversation is ready. Give visible and spoken feedback while retaining the draft and avoiding automatic sends.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Enter on a nonempty draft while history loads produces a single keyed polite notice and retains the unsent text.
- [x] #2 Empty drafts, newlines and ordinary sends do not trigger the notice. Preserve existing connection feedback.
- [x] #3 Verify keyboard handling in component tests and packaged Chromium and record gate results.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. Reuses the existing keyboard send guard and keyed Ant notification wrapper with its polite status role. The new regression first failed with zero calls. In apps/tldw-frontend, vitest run --config vitest.extension.config.ts PlaygroundForm.role-play-starter.integration.test.tsx composer-connection.test.ts PlaygroundSendControl.accessibility.test.tsx useAntdNotification.test --maxWorkers=1 passed 252/252 on rerun after a transient Ada picker lookup failure. Shared lint, strict tsc, strict ratchet, git diff --check, English copy lint and 16 copy checks passed. In apps/extension bun run locales:sync and bun run build:chrome:prod succeeded. Retained only the related English output. Production Chromium with local fixture, TLDW_E2E_EXTENSION_HEADLESS=1 TLDW_E2E_SKIP_EXTENSION_BUILD=1 playwright test tests/e2e/sidepanel-chat-reading.spec.ts --workers=1 --retries=0 passed 6/6. A separate temporary Playwright probe dispatched Enter on the disabled history-loading Send state and confirmed one visible status, retained draft and focus, one completion request before retry, and successful explicit follow-up (1/1). No native screen reader session. No Python changes for Bandit.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Explain why Enter cannot send while Chat history loads and preserve the draft for manual retry. Tightened both PlaygroundForm size ceilings.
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
