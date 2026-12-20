---
id: TASK-15929
title: Give Chat transcript turns navigable headings
status: Done
labels:
- frontend
- accessibility
- chat
references:
- https://github.com/rmusser01/tldw_server/issues/3132
- Docs/Design/2026-10-02-notes-chat-ux-review.md
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Implement the heading outline from GitHub #3132 (N23). Give each turn in the Chat transcript a heading that identifies its speaker and nest message Markdown headings beneath it in both rich-text modes.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Chat and the extension side panel expose one level-two heading per transcript turn with the speaker and available context.
- [x] #2 Headings in reply and reasoning Markdown appear below the turn heading in both supported rendering modes.
- [x] #3 Standalone Markdown retains its document headings, and tests exercise the transcript outline and default rendering.
- [x] #4 Chat announces each completed generation once, including a continuation of the same reply. Browsing a saved variant or replacing the conversation during a stream does not publish a success announcement for that reply.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Plan: Add regression checks for transcript turn labels and both Markdown modes, implement heading levels in the shared renderers, and verify Chat and side-panel entry points. ADR required: no. This applies existing heading semantics inside the current transcript components and changes no architecture or public API.
Verified on remote dev at 99bb66c1ae. All 240 focused Vitest tests passed. Chromium exposed native heading levels 2 through 6 and matched the existing computed prose styles in both Markdown modes. Scoped ESLint, Tailwind config syntax, locale parity and the WebUI typecheck passed. Scoped Bandit completed with zero Python files. The shared UI typecheck reproduced the two existing Watchlists diagnostics in pipeline-wizard-sources.test.ts and run-notifications.test.ts. Review confirmed that the web and extension typography rules match and the optional user Markdown path participates in the heading hierarchy.
Renumbered the Chat transcript heading task when combining the unpublished changes because dev already uses TASK-15761.
Combined review PR: https://github.com/rmusser01/tldw_server/pull/3994
N23 transcript follow-up on current dev. Continue reuses the assistant reply ID. Capture the settling generation’s rendered turn and selected variant so repeated completions are distinct and an idle selection change cannot publish a new announcement. ADR required: no. This follows the existing transcript live-region and view-ownership rules.
N23 completion regressions reproduced on the prior code: a continuation of the same reply was suppressed, a saved variant replayed the previous completion, and a swapped conversation accepted the former generation’s completion. All 852 focused Chat tests passed after the fix, including the full-page transcript log, compact Chat body, history actions and outline tests. Scoped ESLint added no findings, shared UI typecheck reproduced the 12 dev diagnostics, and Bandit found no Python in scope. The refreshed PR also trial-merges cleanly with the copy lint, announcer, extension combobox, Markdown foundations and request recovery work.
Reopened during #3994 review. Chromium and axe found heading-order violations in all twelve #4194 view combinations when a reply began at Markdown level two. Plan to reproduce the gap in both rendering modes, normalize headings per message while preserving authored styles, then check the combined browser and unit suites. ADR assessment unchanged, this corrects the existing transcript outline.
Review of #3994 with #4194. The original h2 to h4 jump failed three isolated assertions and all twelve view, width and theme combinations. Build a per-message outline in document order, using the original rank for styles and keeping standalone Markdown unchanged. Passed all 285 tests in ten #3994 suites. The combined build passed 1,659 UI tests in 110 suites, 18 Chromium checks without retries including all axe assertions, the WebUI typecheck and shared lint. Compared with 527a65f936, the same 32 shared UI test type diagnostics and four existing ESLint warnings remain. Scoped Bandit found no Python files. ADR required remains no.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Added speaker headings for Chat and extension side panel turns and nested headings from user Markdown, assistant replies and expanded reasoning. The prose rules use the authored Markdown level for typography. Completion feedback follows an observed generation and its current transcript turn, so continuing the same reply announces another genuine completion without replaying a saved variant.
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
