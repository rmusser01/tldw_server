---
id: TASK-16553
title: Give the media comparison redirect its registered document title
status: Done
labels:
- webui
- media
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
The former Media Analysis page now redirects to the comparison view. Clear previous metadata while that redirect loads and verify the current title and destination.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Replacing a private page with /media-multi clears private metadata and sets Compare & Batch Review | tldw.
- [x] #2 The redirect continues to /media?view=compare and the next route replaces its title.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Follow-up to completed TASK-16065. ADR required: no. Preserve the ADR-143 comparison destination and use existing route metadata. Dev and #5874 both reproduced an empty title where the old test expected Media Analysis.
The new registry title assertion failed on dev before the fix. All 33 page title, navigation and media comparison checks passed after the fix. With #5874 all 15 route title checks passed. ESLint and the full WebUI TypeScript check passed. Bandit found no Python in the affected page directories. The existing redirect target is unchanged.
Review follow-up: added optional documentTitle prop (defaulting to 'Redirecting | tldw') to RouteRedirect so client-mounted /media-multi preserves 'Compare & Batch Review | tldw' after origin/dev commit 3cc46ca4edf; added real RouteRedirect mount assertion under HeadManagerContext in core-route-titles.test.tsx.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Use the existing page title helper with the comparison route label so the server can replace private title and description metadata while the redirect loads in the browser. Assert both the visible title and the comparison destination.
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
