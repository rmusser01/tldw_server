---
id: TASK-16679
title: Cover Chat Workspace source preview typography and recovery (#3132)
status: Done
labels:
- frontend
- accessibility
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
The shared source modal used from Chat falls outside the type guard. Its compact labels, unbroken source strings and technical error announcements need the same treatment as the surrounding workspace.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Guard the shared preview against off-scale typography and undefined utilities in both clients.
- [x] #2 Wrap long titles, snippets and captured text at narrow widths and keep overflow keyboard accessible.
- [x] #3 Announce plain recovery guidance and preserve local validation messages and retriable technical details.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. Extends the existing Chat and Notes guard and reuses shared request guidance and native disclosure. Red checks caught two arbitrary 11px labels, undefined text-warning in both clients and two raw error announcements. In apps/packages/ui, bunx vitest run --maxWorkers=2 WorkspaceSourcePreview.announcements ChatWorkspaceConsole.preview SourcesPane.stage2 chat-notes-color-classes.guard server-error-message.test.ts passed 178 tests. node --test scripts/check-chat-notes-copy.test.mjs passed 15 tests. Copy lint against origin/dev, scoped and strict TS, strict ratchet, shared hooks and diff check passed. Isolated Playwright Chromium mounted the real modal with synthetic data and both clients’ Tailwind configs at 320 and 1280px. Verified closed details outside the alert, keyboard disclosure and retry, focus return, wrapping, 12px captions and PageDown in both regions. Eight dialog axe scans before and after recovery found zero serious or critical violations. No native screen reader session. No Python changes for Bandit.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Cover the shared source preview in both clients’ type and color checks. Use shared captions and warning colors, wrap source text, support keyboard scrolling and keep technical details out of spoken recovery guidance.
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
