---
id: TASK-16443
title: Resolve Watchlists creation follow-up UX findings on dev
status: Done
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Follow up the 394d76138b evaluation of report scope, rule drafts, accessibility, recovery and status.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Preserve report exclusions, result focus, visible mobile actions and replacement context
- [x] #2 Protect unsaved rules and ensure unobstructed, accessible controls and steps at narrow widths
- [x] #3 Explain inbox state and accepted or uncertain operations without assuming delivery
- [x] #4 Run regression, browser, lint and security checks
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. Retain ADR-141 navigation and proposed ADR-307 account scope, explicit storage and report provenance. No new durable rule. Follow-up to TASK-16348 and PR #4938.
Retained exclusions only for a matching report source, run and membership. Unfinished alert edits stay in the current account and Watchlist. Replacements require fresh checked items. Mobile selection actions and the rule editor suppress the tutorial when needed. Added labels, narrow reflow, preview focus, explicit repeat handling and Activity links. SetupWizard has a parameter-only rename to avoid a duplicate-property false positive in the static guard.
All 12 mocked Chromium workflows passed with an isolated server URL. All 16 directed replays completed without page errors. Checked IDs 2–12 after comparing sources and one request in each delayed run and audio replay. Missing evaluation history remains explicit. These are client safeguards in the active view, with no durable deduplication, live delivery, assistive technology or user study claim.
All 27 edited shared UI TypeScript files passed targeted compiler diagnostics. The broader typecheck reported 51 diagnostics in untouched files, including missing PostCSS and Tailwind types. ESLint had zero errors and 96 warnings on unchanged lines. Bandit found no applicable Python code. Prettier checked the new component. git diff --check passed.
Final verification passed all 488 Vitest cases in 26 suites, including focused coverage for tutorial suppression, report intent, alert drafts, empty inbox filters, run status reconciliation, keyboard focus, and locale contracts. A test that timed out under contention now scopes its assertions to the report action and checks its accessible name.
PR #5116 follow-up verification of the Watchlists UX audit (TASK-16049). Three older exact response tests rejected the three-run schedule preview from 4dfe9b1436. Assert all three timestamps alongside both existing fields, including the two offsets in the repeated hour, and restore the test clock afterward. No production change or new ADR. All 24 Watchlists preview, UX and task checks passed. Four scale cases and 163 tests across ten edited UI suites passed independently. Ruff passed and Bandit matched the baseline.
PR #5116. The earlier CI draft #5114 also allocated TASK-16441. Use TASK-16443 for the Watchlists work. Historical descriptions and commit subjects retain the former number.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Addressed the nine actionable findings from the December 13 Watchlists evaluation. Preserved report and rule decisions across navigation, clarified recovery and empty results, and made mobile and keyboard workflows accessible. Confirmed behavior with component tests, Chromium workflows and directed replays using synthetic API responses.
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
