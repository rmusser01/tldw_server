---
id: TASK-45.44.13.15
title: Migrate Skills preview and details feedback
status: Done
labels:
- design-system
- frontend
- skills
references:
- TASK-45.44.13
- https://github.com/rmusser01/tldw_server/issues/1670
- Docs/Design/tldw_web_design_system_visual_qa_checklist.md
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Address the four unblocked product-state findings in SkillDetailsDrawer and SkillPreview for GitHub #1670. Use shared error alerts and warning badges on the WebUI and extension Skills routes.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Use the design-system Alert for Skills details load errors and preview errors while keeping readable error text and the details retry action.
- [x] #2 Use the design-system warning Badge on both surfaces when skill runtime metadata disables auto invocation.
- [x] #3 Preserve existing display conditions, translation keys, preview error formatting, and execution permissions.
- [x] #4 Record focused tests, verifier before and after counts, and browser evidence for the shared Skills routes.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR assessment: no new ADR is required. This slice adopts existing Alert and Badge contracts inside the shared Skills surfaces. ADR-098 covers advisory drift reporting. Skill execution, ownership, API, retry, and capability boundaries stay as designed.
Verification used remote dev df45581da9. The frontend tree matches the earlier test base. The four updated assertions failed on the original notices. The Skills, Alert, and verifier unit suites passed 206 tests. Shared UI typecheck, scoped ESLint, and diff checks passed. Bandit reported zero Python lines in the touched TypeScript scope. Independent code review reported no findings.
The product-state verifier removed exactly the four findings in SkillDetailsDrawer and SkillPreview. Blocked findings fell from 26 to 22 for #1670 and from 97 to 93 across the shared UI. The global command reports the remaining 93 blocked findings and 28 stale baseline entries.
Before and after browser checks passed for /skills at 1440×900 and 390×844 in the WebUI and options.html#/skills at 1440×900 in the packaged Chrome extension. The warning badge and error text were readable. Preview wrapped at phone width with both actions visible. Details Retry showed a visible focus ring, measured at least 44px high, and recovered with Enter. Fixtures intentionally returned 400 for Details and 500 for preview. The preview request used dry_run, and the checks reported no uncaught page errors. Local Playwright fixtures, logs, and screenshots remain in /private/tmp/tldw-tracker-1670-skills.zNyuWx.
Pull request for this slice: https://github.com/rmusser01/tldw_server/pull/3688
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Migrated the Details load error and Preview execution error to the shared Alert. The shared warning Badge marks disabled auto invocation on both surfaces. Details keeps its keyboard-operable Retry, and Preview displays sanitized error text.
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
