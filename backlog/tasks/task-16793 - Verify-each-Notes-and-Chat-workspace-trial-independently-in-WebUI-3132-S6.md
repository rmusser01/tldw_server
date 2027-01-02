---
id: TASK-16793
title: Verify each Notes and Chat workspace trial independently in WebUI (#3132 S6)
status: Done
labels:
- frontend
- accessibility
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
The WebUI integration fixture turns on all five trials together. Verify that each control works in isolation and that unrelated trials remain off before participant sessions.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Seed one flag per browser context, exercise all five switches and verify the disabled controls in relevant states.
- [x] #2 Check focus, disclosure, active filtering and current-item behavior without changing product defaults.
- [x] #3 Run isolated and combined Chromium checks and the frontend gates. Record how to repeat the isolated checks.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. Verify independent activation of the existing default-off workspace controls using the current WebUI fixture.
All five isolated Chromium cases failed. A browser storage trace identified mirrorWebDefaultsFromExtension writing true for missing workspace flags. Leave workspace defaults to useFeatureFlag on fresh profiles and preserve saved values and unrelated flags.
From apps/tldw-frontend, node_modules/.bin/vitest run __tests__/extension/runtime-bootstrap.test.ts __tests__/extension/runtime-bootstrap.cross-tab.test.tsx passed 87 tests after stopping Next (two earlier runs hit a 5s cross-tab timeout). ./node_modules/.bin/playwright test e2e/smoke/workspace-trials.spec.ts --project=chromium --workers=1 --retries=0 -g 'works independently|combined workspace trials|mobile Notes skips|mobile Notes keeps whole|Notes explains source history|Notes preview keeps long' passed 11/11 on localhost:18793. Wait for note editor focus before keyboard actions. Shared lint, strict TS, strict ratchet and full typecheck passed. Targeted ESLint had one existing any warning at runtime-bootstrap.ts:78. No Python changes for Bandit. Participant testing, native screen reader listening and design approval remain pending.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Keep all five workspace trials opt-in on initial WebUI startup. Preserve stored choices because previously seeded values cannot be distinguished from explicit opt-ins. Cover switches individually and together and document the fresh-profile checks.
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
