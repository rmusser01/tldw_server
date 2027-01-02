---
id: TASK-16745
title: Use shared recovery advice for shared chat sources and citation previews (#3132
  Q14)
status: Done
labels:
- frontend
- accessibility
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Keep diagnostics out of citation drawers and source lists and identify safe recovery steps with the shared error classifier.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Replace raw source and preview errors with localized shared recovery copy.
- [x] #2 Preserve removed-source feedback and preview focus return.
- [x] #3 Verify account changes, rate limits, fallback and accessible error output.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. Apply existing localized request recovery and inline error roles to source list and preview feedback. Keep revoked and removed source handling.
Four failing tests reproduced missing alerts and raw diagnostic output. From apps/packages/ui, ./node_modules/.bin/vitest run --maxWorkers=2 chat-notes-color-classes.guard.test SharedResearchWorkspace. shared-research-workspace-reducer.test SharedWorkspaceChatPane.render-cap SharedWorkspaceSafeMarkdown.test TableBlock.semantics.test ChatTranscriptLog StoredChatTranscript QuickChatHelper.test TimelineTranscript.test passed 146 tests. node /private/tmp/check745.cjs verified localized rate limit and account-change advice without raw diagnostics, keyboard preview activation and dismissal in Chromium at 320 and 900px with simulated failures. Shared UI lint, strict tsc, strict ratchet, scoped UI tsc, node scripts/check-chat-notes-copy.mjs HEAD and git diff --cached --check passed. No Python for Bandit or separate docs required. No live server or native speech test.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Explain source refresh and citation preview failures with localized alerts. Preserve account changes through error normalization, keep the removed citation notice and use a safe selection fallback.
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
