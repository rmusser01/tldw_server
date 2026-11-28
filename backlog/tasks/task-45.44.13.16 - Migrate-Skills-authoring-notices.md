---
id: TASK-45.44.13.16
title: Migrate Skills authoring notices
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
Address the two remaining Ant Design alerts in SkillDrawer for GitHub #1670. Use shared notices for recovered drafts and edit-version conflicts in the WebUI and extension.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Show a shared informational notice when the editor restores a session draft and retain the action that restores the initial form.
- [x] #2 Show a shared warning for an edit-version conflict. Keep Save blocked until the existing review flow completes and preserve the Review latest pending state.
- [x] #3 Keep both messages associated with their existing actions and verify keyboard access, localization, and the original draft and version behavior.
- [x] #4 Record exact verifier deltas, focused tests, and browser evidence from the WebUI and packaged Chrome extension.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
No new ADR is needed. The shared Alert contract fits both local authoring states. The existing Skills editor owns draft and version handling.
Final base is remote dev c283bd1286. Its frontend tree matches the tested d3a52a3bab tree. Both migrated assertions failed on the original drawer. The Skills, Alert, and product-state suites passed 206 tests. Shared UI typecheck, scoped ESLint, and diff checks passed. Bandit reported zero Python files in the touched TypeScript scope. The revision resolved both accessibility findings from code review.
The exact verifier inventory removed the two SkillDrawer Alert findings. Blocked findings went from 26 to 24 for #1670 and from 97 to 95 across the shared UI. The repository-wide command still exits 1 with 95 blocked findings and 28 stale baseline entries.
Before and after checks covered /skills at 1440×900 and 390×844 in Chromium and options.html#/skills at 1440×900 in the packaged Chrome extension. Both notices wrap to the drawer width, leave Save and Cancel visible, and show a clear focus ring on their actions. The actions measure 28px high. Discard restores the original form. Review latest retains keyboard focus through a fixture 400 and retries with Enter. The simulated 409 keeps Save disabled during review, and dismissing confirmation preserves local edits. The checks reported no uncaught page errors. Browser fixture, screenshots, and logs remain local in /private/tmp/tldw-tracker-1670-next.2qDqWU.
Tracked in [PR #3693](https://github.com/rmusser01/tldw_server/pull/3693).
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Moved the Skills editor’s recovered-draft and version-conflict notices to the shared Alert. Both keep text-only assertive announcements and keyboard-operable actions. Review latest exposes its busy state and keeps focus through failure and retry.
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
