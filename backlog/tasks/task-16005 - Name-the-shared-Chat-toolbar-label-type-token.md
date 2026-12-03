---
id: TASK-16005
title: Name the shared Chat toolbar label type token
status: Done
labels:
- frontend
- design-system
- chat
references:
- https://github.com/rmusser01/tldw_server/issues/3132
- https://github.com/rmusser01/tldw_server/pull/4211
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Use a named 13px typography token for the established composer toolbar control label so the #3132 type scale identifies it as intentional.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Both Chat composer toolbar label paths resolve to one shared 13px utility.
- [x] #2 The WebUI and extension both generate the utility and the desktop and touch sizing contracts still pass.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. This names the approved existing 13px control label using the shared Tailwind typography table. Plan: reproduce the raw label class in the existing toolbar guard, adopt the named class, and verify both builds and toolbar tests.
Verification: 142 focused composer tests, scoped ESLint, and Bandit passed. Chromium verified both generated CSS bundles at 13px, with 32px desktop and 44px narrow and coarse-pointer control heights. Shared UI typecheck reproduced the 12 existing dev diagnostics. No new ADR or guide update needed because the 13px scale was already specified.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Gave the 13px Chat composer control label a shared text-control utility. Labelled controls and Send use that utility across both app builds.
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
