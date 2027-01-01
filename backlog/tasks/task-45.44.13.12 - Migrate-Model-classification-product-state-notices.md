---
id: TASK-45.44.13.12
title: Migrate Model classification product-state notices
status: Done
labels:
- design-system
- webui
- extension
- product-state
references:
- TASK-45.44.13
- https://github.com/rmusser01/tldw_server/issues/1670
- Docs/Design/tldw_web_design_system_visual_qa_checklist.md
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Continue GitHub #1670 by migrating the three Model classification notices to the shared Alert primitive. Preserve account retirement, model catalog failure and empty notices, the reload action, and saved request recovery.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Use shared alerts for changed account, model catalog, and request errors.
- [x] #2 Cover alert semantics, the Reload models action, and the existing saved-retry and retired-account behavior in focused tests.
- [x] #3 Clear the two Model classification findings and verify the notices on the Content Rules route.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
No ADR is required. This applies the existing Alert component in the Content Rules workspace. The request contract and account-boundary logic are the existing implementation.
Verified against remote dev at ce7c39adf45726e6d45b7cfa839a04a4ab60d58d. The #1670 path map went from 26 to 24 blockers, all from the two Model classification Alert findings. The repository-wide verifier still exits 1 with 95 other blockers and 28 stale entries.
All 309 focused Vitest tests passed across 25 files. TypeScript and scoped ESLint passed. Bandit found no Python files in the checked scope. Classification tests cover retired accounts, saved-request retry, and empty and cached remote-only model catalogs. Review confirmed that the alert region carries the notice text and Reload models is separately navigable.
Verified the Content Rules Model classification tab with an empty catalog fixture in 1440×900 and 390×844 Chromium and the packaged Chrome extension. The notice wraps at phone width without page overflow. Reload models is keyboard reachable, shows a focus indicator, and makes a fresh catalog request. The classification button stays disabled until a model is available.
Pull request https://github.com/rmusser01/tldw_server/pull/3681
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Migrated the account warning, catalog notices, and classification failure feedback to the shared Alert. Catalog text announces when models are unavailable, and Reload models remains a separate control. Saved-request retry and account retirement work through the existing handlers.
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
