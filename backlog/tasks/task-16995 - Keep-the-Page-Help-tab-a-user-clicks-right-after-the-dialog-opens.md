---
id: TASK-16995
title: Keep the Page Help tab a user clicks right after the dialog opens
status: Done
labels:
- frontend
- bug
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
PageHelpModal resets its active tab in a passive effect that also runs after the first mount. A tab clicked after the lazy dialog commits but before that effect runs is overwritten, so the dialog returns to the default tab. This also made PageHelpModal.glossary.test.tsx fail intermittently in CI (seen on PR 5884).
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 A tab clicked as soon as the dialog is committed stays selected
- [x] #2 The tab still resets when initialTab, the default tab or the pathname changes
- [x] #3 Regression test fails before the fix and passes after it
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. Local state fix in one component, no architectural decision.
The reset now happens during render, keyed on initialTab, default tab and pathname, so nothing runs after the first commit. The regression test clicks from a MutationObserver right after the commit; it failed before the fix (aria-pressed=false) and passes after.
Verified: 37 tests in the PageHelpModal*, PageHelpModalHost and EventHosts.help-loading files pass, lint:ui and check-shared-hooks.mjs exit 0, tsc reports no errors in the touched files. Existing failure left alone: HeaderShortcuts.test.tsx 'names the page navigator by its purpose' fails locally with or without this change.
Bandit skipped: no Python touched. No docs change needed.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Page Help no longer overwrites a tab clicked right after the lazy dialog opens. The tab reset moved from a passive effect into render, and the obsolete set-state-in-effect suppression was pruned.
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
