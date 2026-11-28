---
id: TASK-45.44.13.17
title: Migrate Skills manager status badges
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
Clear the four Skills manager product-state findings under GitHub #1670. Adopt shared badges for the Runtime column warning, Trash restore states, and import review feedback on the WebUI and extension.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Render the automatic invocation warning and desktop Trash restore outcomes with shared badges.
- [x] #2 Use shared badges for import-review outcomes and source the Ready fallback from the design-system state registry.
- [x] #3 Preserve localized copy, restore explanations and controls, and import review and confirmation behavior.
- [x] #4 Record focused tests, exact verifier counts and browser evidence.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
No new ADR is needed. The existing Badge and state registry govern these local Skills manager states.
Verified on remote dev 4aba6aca67. All six new badge assertions failed on the original component. The Skills, state registry, and product-state guard suites passed 210 tests after migration. Shared UI typecheck, scoped ESLint, and whitespace checks passed. Bandit found zero Python files in the touched TypeScript scope. Independent review returned no findings.
The exact verifier inventory removed the three Ant Design Tag findings and the canonical Ready label finding in Skills Manager. The #1670 block count went from 26 to 22 and the global count from 97 to 93. The full command reports the remaining 93 blocked findings and 28 stale baseline entries.
Before and after browser checks passed for /skills in Chromium at 1440×900 and 390×844 and for options.html#/skills in the packaged Chrome extension at 1440×900. The desktop runtime warning and both Trash badges are legible, and the disabled Restore action retains its accessible archive explanation. Ready enables submission, Conflict blocks submission pending overwrite, and Needs fixes keeps the validation detail and review action. The previews fit the tested widths without horizontal overflow. The fixture sent zero import writes and reported no uncaught page errors. Local screenshots, logs, and browser fixtures are in /private/tmp/tldw-tracker-1670-manager.vH2tfK.
Tracked in [PR #3694](https://github.com/rmusser01/tldw_server/pull/3694).
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Migrated the Skills manager runtime warning, desktop Trash restore states, and text and file import review outcomes to the shared Badge. The Ready fallback comes from the design-system registry. Trash keeps the archive explanation and import review keeps its version and confirmation checks.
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
