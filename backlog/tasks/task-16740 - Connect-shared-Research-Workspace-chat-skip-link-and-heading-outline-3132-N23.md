---
id: TASK-16740
title: Connect shared Research Workspace chat skip link and heading outline (#3132
  N23)
status: Done
labels:
- frontend
- accessibility
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Make the shared transcript reachable without tabbing through controls and keep speaker and message headings below Chat.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Only show the skip link in the active populated chat and focus the log.
- [x] #2 Nest speaker headings below Chat and Markdown headings below the speaker without changing standalone previews.
- [x] #3 Check mobile tabs, keyboard input, empty history and restricted Markdown.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. Reuse ChatTranscriptNavigation and the established Research Workspace heading hierarchy inside the existing restricted Markdown boundary.
Three red tests covered absent skip links and citation headings. From apps/packages/ui, ./node_modules/.bin/vitest run --maxWorkers=2 chat-notes-color-classes.guard.test SharedResearchWorkspace. SharedWorkspaceChatPane.render-cap SharedWorkspaceSafeMarkdown.test ChatTranscriptLog StoredChatTranscript QuickChatHelper.test TimelineTranscript.test passed 76 tests in eight files. node /private/tmp/check740.cjs passed six Chromium checks for Tab and Enter, headings, Alt+Arrow, composer bounds and citations using the real workspace layout and chat pane with synthetic data and stubbed surrounding panels at 280/360/900px in both builds' styles. Shared UI lint, strict tsc and ratchet passed. Temporary scoped tsconfig initially missed Node declarations and auto-discovered the cytoscape stub when widening roots. Following the extension compiler config, node_modules/.bin/tsc -p /private/tmp/ui740.json --types node --typeRoots ../../tldw-frontend/node_modules/@types passed. git diff --cached --check passed. No Python for Bandit or separate docs needed. No native speech or live server checks.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Place the skip link ahead of desktop sources and in the active mobile Chat tab. Use speaker headings under Chat, lower reply headings accordingly, and keep citation buttons out of the outline.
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
