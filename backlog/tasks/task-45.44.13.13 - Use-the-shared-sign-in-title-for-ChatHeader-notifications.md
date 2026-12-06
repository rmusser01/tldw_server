---
id: TASK-45.44.13.13
title: Use the shared sign-in title for ChatHeader notifications
status: Done
labels:
- design-system
- webui
- extension
- product-state
references:
- TASK-45.44.13
- https://github.com/rmusser01/tldw_server/issues/1670
- apps/packages/ui/src/design-system/states.ts
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Continue GitHub #1670 by resolving the canonical-state-label finding in ChatHeader. Use the auth_required state label as the notification title fallback and keep the notification-specific i18next key.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Read the notification sign-in fallback from the shared product-state registry.
- [x] #2 Cover the registry fallback and translated title in the notification dialog.
- [x] #3 Clear exactly the ChatHeader finding in the product-state verifier.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
No ADR is required. The change uses the existing auth_required registry label and the established notification translation lookup.
Verified against remote dev at 5821ca02923e2812e1fefd1a41db5f658e57d15b. Exactly one ChatHeader finding cleared. The #1670 path map went from 26 to 25 blockers. The repository-wide verifier still exits 1 with 96 other blockers and 28 stale entries.
All 131 focused tests passed, including rendered dialogs with a registry-provided fallback and a notification-specific translation. The registry tests pin the production label to Sign in required. TypeScript and scoped ESLint passed. Bandit found zero Python files in the checked scope.
Pull request https://github.com/rmusser01/tldw_server/pull/3683
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
ChatHeader uses the shared auth_required label as the notification sign-in title fallback. Localized notification titles use the existing i18next key.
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
