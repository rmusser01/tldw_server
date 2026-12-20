---
id: TASK-16741
title: Preserve keyboard reading position across shared chat updates (#3132 N23)
status: Done
labels:
- frontend
- accessibility
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
The newest-message cap can evict a focused turn before the completion scroll guard runs. Keep the active reading window mounted until focus leaves and move focus into newly revealed local history.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Preserve focused turns and citation controls across completed replies without skipping adjacent turns.
- [x] #2 Restore the normal bounded window after focus exits and keep the newest answer reachable.
- [x] #3 Keep keyboard focus in the transcript after revealing older messages and verify with a long chat.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. Keep the existing newest-message window and local history controls. Protect focused content during an incoming reply as in the virtual transcripts.
Red tests showed lost focus on turns, citations, unchanged Markdown links and disappearing Show older controls. In apps/packages/ui, ./node_modules/.bin/vitest run --maxWorkers=2 chat-notes-color-classes.guard.test SharedResearchWorkspace. SharedWorkspaceChatPane.render-cap SharedWorkspaceSafeMarkdown.test ChatTranscriptLog StoredChatTranscript QuickChatHelper.test TimelineTranscript.test passed 80 tests. node /private/tmp/check741.cjs used a 206-message synthetic workspace with stubbed surrounding panels in Chromium. Six checks passed across both clients' styles at 280px touch (citation), 360px (article), and 900px (link). Verified focus and vertical position, 202 turns while reading after a reply, 200 after exit, and keyboard reveal and movement. Shared lint, strict tsc, strict ratchet, scoped UI tsc and git diff --cached --check passed. No Python for Bandit or separate docs required. No native screen-reader or live server check.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Keep the first visible message mounted while reading incoming shared chat replies, retain unchanged Markdown links and focus newly revealed history. Resume the normal rendering limit on exit.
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
