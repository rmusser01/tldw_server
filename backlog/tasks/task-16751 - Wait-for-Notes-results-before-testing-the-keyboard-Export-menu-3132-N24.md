---
id: TASK-16751
title: Wait for Notes results before testing the keyboard Export menu (#3132 N24)
status: Done
labels:
- frontend
- testing
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
The desktop workspace trial sends ArrowDown during startup while Export is disabled until results and connection are ready. Assert readiness before exercising keyboard navigation.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Check Export is enabled before sending ArrowDown.
- [x] #2 Keep menu focus and Escape recovery assertions for desktop and mobile.
- [x] #3 Verify both sizes repeatedly in Chromium.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. Export requires loaded notes and an online workspace. A delayed fixture reproduced a disabled Export button and zero menu items after ArrowDown. Three warm runs showed the enabled button and all three items.
The delayed local Notes fixture now waits for the enabled Export control and shows all three menu options. From apps/tldw-frontend, TLDW_WEB_URL=http://localhost:18748 TLDW_WEB_CMD='bun run dev:webpack -- -p 18748' ./node_modules/.bin/playwright test e2e/smoke/chat-message-views.spec.ts e2e/smoke/workspace-trials.spec.ts --project=chromium --workers=2 --retries=0 --reporter=line passed 44 of 44 with synthetic data, including desktop and mobile menu focus and Escape. The earlier combined repeat run passed 15 cases. Strict ratchet and diff checks passed. No Python, production code or documentation changes. No native speech tests.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Assert Export is enabled after Notes loads before sending ArrowDown. Retain focus, menu visibility and keyboard dismissal checks.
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
