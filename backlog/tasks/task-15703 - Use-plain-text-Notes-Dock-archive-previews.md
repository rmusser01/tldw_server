---
id: TASK-15703
title: Use plain-text Notes Dock archive previews
status: Done
labels:
- notes
- frontend
- design-system
references:
- https://github.com/rmusser01/tldw_server/issues/3132
- Docs/superpowers/plans/2026-10-03-notes-chat-ux-remediation-plan.md
- Docs/ADR/065-independent-notes-knowledge-provenance.md
- https://github.com/rmusser01/tldw_server/pull/3724
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Deliver the Notes Dock part of N26 in GitHub issue #3132. Show the first useful line of a saved note using the same preview formatter as the Notes list.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Notes Dock previews display readable text from the first meaningful line, without the duplicate title or legacy provenance in the snippet.
- [x] #2 The archived row uses the existing compact length and localized empty fallback, and selecting it opens the full note.
- [x] #3 The Notes Dock and existing preview tests pass. Verify the rendered archive in the WebUI and extension, and check overlapping PRs.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
No new ADR is required for a local preview change. The dock adopts the existing Notes list formatter and continues to treat provenance as separate from editable note text under ADR-065.
Regression tests reproduced raw Markdown and provenance in accessible archive row names, and reproduced formatting on draft keystrokes before memoizing archive previews.
Verification passed for all 104 Notes Dock and plain-preview tests, scoped ESLint, and Chromium smoke checks at 1440×900 in the WebUI and packaged Chrome extension. Both smoke checks exercised title-only fallback and keyboard opening of the complete Markdown note. Bandit reported no findings on the touched scope, which contains no Python.
The shared UI package typecheck reported two diagnostics in untouched Watchlists test fixtures (pipeline-wizard-sources and run-notifications).
The Notes Dock production edit stays outside the existing conflict with each of #3226 and #3269. The matching test selector edits overlap two additional regions in #3269’s three-way merge. The selector patch applies directly to the #3269 head.
Both Watchlists diagnostics were also reproduced from the origin/dev source snapshot.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Show a plain-text preview for saved notes in the Notes Dock. The shared formatter drops a repeated title and legacy provenance from the snippet, keeps the 80-character preview limit, and uses the localized empty fallback. Opening a result still loads the complete note. Preview formatting is reused while editing a draft.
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
