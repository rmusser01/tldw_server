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
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Plan: Add regression checks for transcript turn labels and both Markdown modes, implement heading levels in the shared renderers, and verify Chat and side-panel entry points. ADR required: no. This applies existing heading semantics inside the current transcript components and changes no architecture or public API.
Verified on remote dev at 99bb66c1ae. All 240 focused Vitest tests passed. Chromium exposed native heading levels 2 through 6 and matched the existing computed prose styles in both Markdown modes. Scoped ESLint, Tailwind config syntax, locale parity and the WebUI typecheck passed. Scoped Bandit completed with zero Python files. The shared UI typecheck reproduced the two existing Watchlists diagnostics in pipeline-wizard-sources.test.ts and run-notifications.test.ts. Review confirmed that the web and extension typography rules match and the optional user Markdown path participates in the heading hierarchy.
Renumbered the Chat transcript heading task when combining the unpublished changes because dev already uses TASK-15761.
Combined review PR: https://github.com/rmusser01/tldw_server/pull/3994
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Added speaker headings for Chat and extension side panel turns and nested headings from user Markdown, assistant replies and expanded reasoning. The prose rules use the authored Markdown level for typography.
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
