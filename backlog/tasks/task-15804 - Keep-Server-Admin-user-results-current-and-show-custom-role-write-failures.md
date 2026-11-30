---
id: TASK-15804
title: Keep Server Admin user results current and show custom role write failures
status: Done
labels:
- webui
- admin
references:
- https://github.com/rmusser01/tldw_server/pull/3817
- https://github.com/rmusser01/tldw_server/pull/3269
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
The current Server Admin route can replace the selected filter or page with an older user response. Custom role creation and deletion write only to the console when they fail. Preserve the recent Strict Mode system-statistics and privileged user-confirmation repairs.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Display users, loading and permission/error feedback for the currently selected role, status and page. Explicit and post-mutation refreshes use the active selection and supersede older reads.
- [x] #2 Give custom role create and delete failures a visible accessible explanation next to the relevant operation. Preserve failed form inputs or rows for a deliberate retry and avoid exposing raw diagnostics.
- [x] #3 Confirm the existing Strict Mode diagnostics and user status/role confirmation behavior on the normal WebUI route with synthetic fixtures.
- [x] #4 Qualify the current WebUI diagnostics through the real transport and distinguish upstream or published ownership from the user-table and role-write repairs.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Tracks the remaining portions of TASK-15723.328 and TASK-15723.331. The Strict Mode replay in TASK-15723.327 has a distinct upstream repair in 86a023b1b0 and uses the current shared query from a83469c731. Native Chromium also exposed a separate stats transport mismatch introduced in e44e90fcdc. Open #3269 already passes the ordinary admin request snapshot in modelsAudioMethods.getSystemStats on its head 81b0bb5836. That PR still contains the unconditional user-table writes and console-only custom-role failures. Keep their ownership distinct.
The selected connection, role, active status and page now own the admin user query. A completed user write cancels pending pages for that connection and invalidates its user lists. Custom role failures are announced in the form or row, preserve inputs and support deliberate retries with stable accessible controls.
Target dev c5549047dd reproduced seven mounted stale/feedback failures. The final scoped suite passed 50 shared tests and the Next route test. Scoped TypeScript, ESLint and diff checks passed, with existing page warnings reduced from eleven to seven. Bandit had zero Python lines in the frontend-only scope.
Standalone Chromium on /admin/server cancelled the held page-two HTTP read, displayed the inactive rows, and retried role creation after 409 to 201 and deletion after 409 to 200 with a synthetic loopback server. Statistics failed locally before HTTP with the Service Prompt-only error on this standalone branch. In a second Chromium run, only the getSystemStats body from #3269 head 81b0bb5836 was overlaid. GET /api/v1/admin/stats returned 200, the page rendered total 41 and the same user and role journey passed. Both runs had no browser page errors. No models-audio.ts change is part of this task.
Existing dev controls confirmed the Strict Mode replay and late unmount handling from #2870, and the newer privileged user-update confirmation retained its failed input for explicit retry. The previously shipped confirmation handles both account status and the supported user roles.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Server Admin keeps user results, errors and controls on the selected filter and page. Rejected custom role writes now show actionable feedback and retain the form or row for retry. The separately owned native system-statistics repair is verified on PR #3269.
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
