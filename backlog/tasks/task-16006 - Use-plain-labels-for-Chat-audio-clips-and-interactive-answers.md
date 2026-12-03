---
id: TASK-16006
title: Use plain labels for Chat audio clips and interactive answers
status: Done
labels:
- frontend
- chat
- accessibility
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Apply the #3132 Q14 glossary terms to the Chat Audio clips action and the interactive-answer composer toggle.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 The side-panel action and drawer use Audio clips, and the bulk-clear prompt identifies saved chat audio.
- [x] #2 The composer announces and displays Interactive answer and explains what it does in plain language.
- [x] #3 English fallback and extension locale messages agree, and the existing request and audio behavior tests pass.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. This applies approved copy to existing Chat controls using the existing i18n keys. Plan: update focused accessibility expectations, change the English copy and fallback, then verify locale parity and current behavior.
Verification: 73 focused Chat tests passed. All four English locale messages match the extension mirror. Scoped ESLint reproduced the 84 existing dev warnings and shared typecheck reproduced the 12 existing dev diagnostics. Bandit found no Python in the touched scope. The Chromium smoke attempt timed out navigating to /chat before the assertion; the visible toggle, audio drawer name and clear confirmation are covered by component tests.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Applied the #3132 glossary terms Audio clips and Interactive answer to the existing Chat controls, including their accessible copy and English locales.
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
