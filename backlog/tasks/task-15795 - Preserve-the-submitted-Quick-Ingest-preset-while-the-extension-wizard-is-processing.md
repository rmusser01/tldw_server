---
id: TASK-15795
title: Preserve the submitted Quick Ingest preset while the extension wizard is processing
status: Done
labels:
- extension
- quick-ingest
- accessibility
references:
- TASK-15723.541
- https://github.com/rmusser01/tldw_server/pull/3732
- https://github.com/rmusser01/tldw_server/pull/3806
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
TASK-15723.541 found that a submitted Standard import could be recorded as Deep when its user revisited the Configure step during processing. The current browser extension still allows this through its keyboard-accessible progress stepper. Keep the submitted preset and receipt tied to the active run and preserve draft-time configuration, cancellation and result actions.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 During a Standard import, clicking or keyboard navigation cannot change its source configuration or preset. The submitted request and persisted active session retain Standard and its original review policy.
- [x] #2 Draft-time navigation and preset selection remain available. The current WebUI single-screen workflow and the extension cancellation and terminal result actions keep working.
- [x] #3 Cover the actual stepper, processing session persistence, normal draft selection and terminal cancellation with the receiving client tests.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Reproduced on dev 99bb66c1ae. On an acknowledged Standard extension run, press Enter on Configure and choose Deep. Request had processOnly=false. The stored processing session reported step 2, deep, and reviewBeforeStorage=true. The WebUI has a separate one-screen draft. ADR assessment: Docs/ADR/README.md reviewed. This is a local interaction correction retaining established wizard, storage and transport contracts. No new ADR required.
The extension progress stepper disables backward navigation during a running import. Existing records saved on a draft step with an active tracker restore to Processing. When an older client already overwrote the stored preset, the original value is unavailable; recovery preserves the stored settings and tracker. The WebUI keeps its single-screen draft and processing views.
Both new mounted regressions failed against receiving dev 99bb66c1ae and passed on this branch. A real source file, keyboard draft navigation, Standard and Deep presets, the persisted processing and cancellation outcomes, and a legacy restored session were exercised. All 480 tests across 13 shared UI, storage, transport and extension-runtime suites passed. Scoped TypeScript (source plus changed tests), ESLint, and git diff --check passed. All implementation files are TypeScript; Bandit cannot parse those files and no Python changed. User guidance and public contracts are unchanged.
Pull request #3806 targets dev. Separate reconciliation of the current direct cancellation path in TASK-15723.545 passed six mounted checks and five FastAPI/SQLite route tests on unmodified dev 99bb66c1ae.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Prevented a running extension import from reopening editable setup steps and restored old active trackers to the processing screen. The extension retains draft-time preset selection and cancellation. The change keeps the submitted Standard policy and queue consistent with the stored session.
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
