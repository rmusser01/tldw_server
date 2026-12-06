---
id: TASK-15694
title: Show unsaved standalone HTML edits while validation resumes after sign-in
status: Done
labels:
- webui
- presentation-studio
- bug
references:
- Docs/superpowers/specs/2026-07-15-standalone-html-presentations-design.md
- https://github.com/rmusser01/tldw_server/pull/3682
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Presentation Studio can announce Saved while a different visible edit is waiting for validation after same-account reauthentication. Restore an accurate live save status and keep the existing validation and recovery guarantees.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 A divergent pending edit, including an empty edit, is announced as Not saved immediately upon restoration.
- [x] #2 Save stays disabled during validation and the recovered draft survives completion of a stale digest.
- [x] #3 A matching saved base and higher-priority save states retain accurate status.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Design follows the existing standalone HTML presentation workspace spec, 2026-07-15. ADR required: no. The change corrects the displayed status using existing state and changes no API or storage format.
Plan: reproduce the interval with independently controlled original and resumed digests, derive the announced state from the visible edit and saved source, then verify same-account recovery and the Presentation Studio regression suite.
Independently held the two digest operations and reproduced both inverted labels. A rejected resumed digest also left the editor showing a different buffer from the one Save would send. The new tests verify rejection before and after remount and the exact subsequent save payload. The existing standalone design already defines these states.
All 414 Presentation Studio tests and all 1,323 shared UI coverage shard 28 tests passed in sequential runs on Node 20. WebUI typecheck passed. Scoped ESLint diagnostics matched the base. Bandit has no Python input in the touched TypeScript scope. Independent review also exercised delayed initial validation and conflict preservation. An earlier simultaneous run timed out loading Monaco and two coverage processes shared an output directory. Both original commands passed in isolation.
During merge verification the pinned real Monaco control-first test twice exceeded 15 seconds while cold-loading its fixture. Both initialization orders now reset and import Monaco in beforeEach with a 60-second setup limit. The behavior assertions retain their 15-second test limit and the control link opener retains its 2-second wait. All 414 Presentation Studio tests and 1,339 shared UI shard 28 tests passed after this change. The WebUI typecheck passed and scoped ESLint diagnostics matched dev across all four touched TypeScript files. Independent review confirmed that the fixtures remain isolated and all assertions remain active.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
The restored editor announces whether the visible HTML matches the saved document while it validates the same-account edit. Failed validation restores the last accepted text, announces the error and keeps Save aligned with the visible text.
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
