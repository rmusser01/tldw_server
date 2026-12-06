---
id: TASK-15726
title: Translate Watchlists copy added by the UX remediation
status: Done
labels:
- watchlists
- ux
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Copy added or reworded by TASK-15695 and the follow-ups is English only outside the locale-contract subtrees.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Every key added or reworded since 75cdce7a29 has a translation in all 17 languages
- [x] #2 Placeholders and plural forms match English in every language
- [x] #3 A test fails when a listed key is missing in a language
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Keys added or reworded since 75cdce7a29 plus this branch: about 400 per language in 17 languages, machine-translated without native review. Placeholder and plural checks are in watchlists-translations-contract.test.ts. Older copy that dev never translated (about 1,200 keys per language) is unchanged, so other languages are still a mix.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Copy added or reworded by the Watchlists UX work is translated in every language.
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
