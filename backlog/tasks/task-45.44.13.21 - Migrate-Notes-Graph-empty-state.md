---
id: TASK-45.44.13.21
title: Migrate Notes Graph empty state
status: Done
labels:
- design-system
- frontend
- notes
references:
- TASK-45.44.13
- https://github.com/rmusser01/tldw_server/issues/1670
- Docs/Design/tldw_web_design_system_visual_qa_checklist.md
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Use the shared EmptyState for the empty Notes Graph view under GitHub #1670. Keep the localized guidance and the existing Create note control.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Use shared empty-state semantics when the Notes Graph has no active note.
- [x] #2 Preserve the localized title, description, note-linking tip, Create note action, and its target size.
- [x] #3 Verify the finding clears and the Notes editor patch introduces no new conflict with existing PR #3226.
- [x] #4 Record focused tests and desktop, phone, and packaged Chrome browser evidence.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
The existing EmptyState component supplies the semantics for the Notes Graph wrapper. No new ADR is needed for this local substitution.
The Notes Graph now uses the shared inline EmptyState heading and description. The existing primary button lives in the component children so it keeps its 32 px target height. The built-in action slot uses a 28 px button.
The existing Graph view test failed on the missing shared marker before the change. After the change, 91 tests passed across Graph view mode, accessibility, responsive layout, manager focus, and product-state guard suites. Shared UI typecheck, scoped ESLint, diff checks, and the Bandit scan passed. The Notes scan contains TypeScript and reported no Python findings or scanner errors.
The verifier removed only NotesEditorEmptyState. Blocked findings went from 97 to 96 globally and 26 to 25 in Other shared surfaces and long-tail triage. The full verifier still reports the remaining findings. The three-way NotesEditorPane comparison against PR #3226 had the same six pre-existing conflict blocks before and after the migration.
Playwright exercised the real /notes Graph selector and packaged Chrome options route with an empty synthetic Notes API. Before and after captures passed in desktop WebUI at 1440x900, phone WebUI at 390x844, and packaged Chrome at 1440x900. The localized content fit in each viewport, the Create note button size matched, and keyboard focus showed a visible outline. No browser exceptions, console errors, or failed requests were recorded.
The browser proof is retained locally in /private/tmp/tldw-tracker-1670-next-notes.Ob4NeC under web-before-fixed, web-after, chrome-before, and chrome-after. These deterministic checks exercise route rendering and focus with the same viewport and fixture on both revisions.
The branch was fast-forwarded to dev aacdabc9b5. The apps and backlog trees were identical across the dev update.
Pull request: https://github.com/rmusser01/tldw_server/pull/3700.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Migrated the Notes Graph view for an empty library to the shared EmptyState. The localized guidance and primary Create note action remain available on desktop, mobile, and the packaged extension. The product-state verifier has one fewer blocked finding.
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
