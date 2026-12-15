---
id: TASK-15706
title: Add an in-app glossary to Page Help
status: Done
labels:
- frontend
- accessibility
- i18n
references:
- https://github.com/rmusser01/tldw_server/issues/3132
- Docs/Design/2026-10-02-notes-chat-ux-review.md
- Docs/superpowers/plans/2026-10-03-notes-chat-ux-remediation-plan.md
- https://github.com/rmusser01/tldw_server/pull/3731
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Deliver the Page Help glossary requested under Q14 in GitHub issue #3132. Define common chat, saving, and knowledge terms using the product terminology agreed in the Notes and Chat UX review.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Page Help offers a keyboard-accessible Glossary view in the WebUI and extension.
- [x] #2 Provide plain-language definitions for common chat, saving, and knowledge terms. Follow the existing Compare models feature flag.
- [x] #3 Use the existing locale lookup and English fallback. Keep the English asset and extension locale entries synchronized.
- [x] #4 Keep Tutorials and Shortcuts usable and verify the glossary in focused tests and a browser.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. The glossary uses the existing Page Help dialog and locale resources.
Added Glossary to the shared Page Help dialog with definitions for terms from the Notes and Chat UX review. Section buttons expose their selected state and changing sections returns the scroll area to the top.
The English glossary lives in common locale resources and the 19 matching Chrome locale keys use the repository flattening rules. The definitions use English fallback for untranslated terms. Compare models follows the existing feature flag and its definition identifies the full chat page.
35 focused tests passed across seven files. Scoped ESLint, the locale mirror, and the design detector passed. Bandit found zero Python files in the UI scope.
Two Chromium WebUI smoke cases passed at 320 px and desktop width, covering the single-line section label, glossary focus, closing focus return, and axe checks. A packaged Chrome side-panel smoke passed using the keyboard to open, read, and close the glossary.
The shared UI typecheck reproduced the two existing Watchlists fixture diagnostics. Open PR #3020 touches the separate workspace block of the same English locale file.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Page Help offers a Glossary section with plain-language explanations of common chat, saving, and knowledge terms. The WebUI and extension share the glossary and locale fallback. Compare models appears when enabled and identifies the full chat page.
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
