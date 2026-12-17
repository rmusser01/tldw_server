---
id: TASK-16481
title: 'Admin UI: a sign-in click before hydration submits the password in the URL'
status: In Progress
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Found by the live check of 2026-12-15 (live-c/report.md F3). A form without method=post submits with GET before hydration, putting the password in the URL.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 The admin UI's password, API-key and MFA sign-in forms and the WebUI's sign-in and reset-password forms declare method=post.
- [ ] #2 With JavaScript off, submitting the admin UI's sign-in form sends a POST whose URL has no query.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no — F4 adds a guard inside ADR-104's accepted design and removes the known limit the ADR states; its rationale is unchanged, as with the earlier in-place amendments listed on its Related task line. F1-F3 are client defects.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
<!-- SECTION:FINAL_SUMMARY:END -->

## Definition of Done
<!-- DOD:BEGIN -->
- [ ] #1 Acceptance criteria completed
- [ ] #2 Tests or verification recorded
- [ ] #3 Documentation updated when relevant
- [ ] #4 Bandit run for touched code when applicable or document non-code/environment skip
- [ ] #5 Final summary added
- [ ] #6 Known skips or blockers documented
<!-- DOD:END -->
