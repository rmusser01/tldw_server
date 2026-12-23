---
id: TASK-16417
title: Keep legacy chat instructions visible after a failed history read
status: Done
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Repair #5048 so that temporary history read failures do not hide saved instructions. Carry forward the selected-prompt protections in #4821.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 A failed history read must not mask legacy instructions with a permanent override.
- [x] #2 The Stage 4 instruction and character tests pass after integration.
- [x] #3 Tools hints and Send stay usable on mobile and short viewports.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
PR #5048 and Docs/Design/plans/2026-12-11-chat-composer-tools-rows-stage-4.md. Existing history ownership and storage semantics apply. No new ADR needed.
Separate ID from the concurrent Stage 3 repair in #4821.
A failed history lookup produced an empty cached override. A separate failed cache write cleared good instructions and disabled subsequent saves. Both reproduced in isolation, then all 11 useChatToolState tests passed. No Python changes for Bandit. Next verify Stage 4 on the repaired #4821 parent.
Integrated all 161 Stage 4 files onto the repaired character and scene parent. Verified the 21 merge resolutions against an independent three-way replay from f57edc926f. Recheck dark-mode link contrast as part of the merged Instructions and Tools panel.
Stage 4 verification found stale viewport, workbench and context-key assumptions in the affected Chat suites. Verify both rails at a wide viewport, the mobile Canvas tab and focus return, and both owner key derivation and use.
PR #5048 browser verification reproduced missing keyboard hints at 390px and Send below the 320x256 and 640x400 viewports. Preserve the short options disclosure and the separately accessible send menu.
The Stage 4 live cockpit test fails its own no-route-interception guard at line 2608. Keep that guard and the mouse-down race. Delay consumption of a native list response in the test page, verifying the network response independently.
Live Chromium identified overlapping mobile trays at 390x844 and 390x600. The Context tray ended at 724px with the input at 488px. Runtime ended at 565px with the draft at 391px. Use the existing cockpit body observer to reserve the actual dock height and check both panels with the native backend. Refresh renamed control lookups against the visible accessibility tree.
ADR-151 moves both closed cockpit rails into Inspect. Reproduced the obsolete restore-tab expectations in two shell tests and live Chromium. Preserve the independent single-rail tests. Verify both panels through Inspect after both are hidden and keep the stored legacy rail flags off. No new ADR.
The closed dock does not mount its inner tab until the Inspect trigger opens it. The shell test then reached an incomplete connection mock. Keep real Inspect content and its QueryClient provider, supplying the missing useIsConnected from the same fixture state. The browser confirms the 390x600 Runtime panel now ends at 344px before the draft at 391px.
Both the live desktop and mobile picker tests failed keyboard focus. Browser focus events showed the Search characters and personas input obtaining focus outside the dialog, followed by the modal moving focus back to Close. Keep the dropdown inside the active dialog and return focus to its own selector first, then to the originating Context button when the sheet closes.
A keyboard retest raised actor_settings_scope_changed in a pending scene load after its owner changed. Reproduce the stale read separately from active load errors and keep all ownership validation and visible failure reporting.
Merged the reviewed Stage 3 parent 92fa630001. Live tests caught stale editor cancellation, a picker outside the modal, character picks during model loading, a missing persona overlay and an Apply that retired itself when the selected character rendered ahead of its receipt. Added failing tests before the repairs. Only the current action may retain its original scene for the expected character. Explicit persona selection resolves its profile prompt before publication. Verified the real outgoing prompt, both imports, mobile focus, and one versioned character turn through reload on the isolated API and deterministic provider. The test helper counted a nested body twice, corrected to count message wrappers. All 2587 tests across 88 UI suites and 84 page-object tests passed, as did ESLint, TypeScript diagnostics on 168 modules, and diff checks. No Python changed for Bandit. Next integrate parent 2d4a5fd9c3 after #5055.
Integrated #4821 at 2d4a5fd9c3 after #5055 merged. Stage 4 patch byte-identical. All 492 tests in 9 affected suites passed after integration with an 8 GB worker heap following default heap exhaustion. Live cockpit passed 24/24 after one history refresh timeout and three consecutive isolated passes. Phase 7 passed two real-backend journeys with a local deterministic provider. The opt-in failure journey had no deliberately failing provider configured. ESLint, scoped TypeScript checks and copy checks passed. No Python change for Bandit relative to the parent.
Reopened for frontend-required failure in run 49162583394. The scoped UI checks omitted a TS2352 in the cockpit browser hook. Verify with the full non-incremental frontend command.
Preserved the full browser global type for the exposed Playwright function. The exact frontend CI command bun run typecheck --incremental false passed. Emitted JavaScript was identical before and after, so all 24 live cases still exercise the same browser behavior. ESLint reported no errors and 53 warnings also present on parent 2d4a5fd9c3, with identical diagnostics before and after the type change. No Python for Bandit.
Reopened AC 2 for a 4 GiB Vitest worker failure on b4a6395b3e. The standalone suite exhausted the heap after 212 of 233 tests, and the full queue after 205. Clearing mock calls did not release registered spies. Replace only unused per-render spies and repeat at the standard limit. No architecture change.
Replaced 38 unobserved per-render spies with plain callbacks in the role-play fixture. The test bodies and assertions are unchanged. With the standard 4 GiB worker, all 233 cases passed on the branch (highest reported heap 3291 MB), the combined queue and the queue with 29 early drafts. Full frontend typecheck passed. ESLint retained the same 24 existing warnings and zero errors. Test fixture and task only, no Python for Bandit.
After #4492 landed, integrate 797dcf3928 while preserving the shared image provider menu. Remove the unused icon imports from the old provider menu and retired templates control. The resolved code tree matches the independent trial that passed 413 checks in 22 suites.
The merged tree passed the same 413 tests at the standard 4 GiB worker limit and passed the full frontend non-incremental typecheck. ESLint on the resolved form matched all 71 pre-existing warnings without errors. No changed Python versus dev for Bandit.
Reconcile the Chat model selector after #4590 landed. Preserve the live announcement hook and the accessible footer reason ID. The resolved selector matches the earlier queue trial.
After integrating dev 1578556beb the selector matches the independent trial. All 420 tests in 23 suites passed at the standard 4 GiB heap, including model readiness, keyboard navigation and role-play. Full frontend typecheck passed. Selector ESLint matched the existing single warning and zero errors. No Python changes relative to dev for Bandit.
After #4821 landed, GitHub reported a conflict on #5048. Integrated dev 50e7cf9158 using both common ancestors and confirmed the same tree in both merge directions. All 2,913 tests across all 95 changed UI suites passed at the 4 GiB worker limit. The full non-incremental frontend typecheck passed. The seven overlapping files have the same 41 ESLint warnings as dev and zero errors. No Python changes relative to dev.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Preserve existing instructions when history reads or migration writes fail, integrate the shared save protection and keep Tools, character selection, linked document replies and mobile sending usable. Verified persisted conversations, keyboard behavior and recovery through the local API and Chromium.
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
