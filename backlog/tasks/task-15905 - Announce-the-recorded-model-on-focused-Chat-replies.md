---
id: TASK-15905
title: Announce the recorded model on focused Chat replies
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
Implement the focused-reply model label from GitHub #3132 (N23). Include a recorded model in the accessible name of an assistant reply while preserving its role and position.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 A focused assistant reply reports its role, position and recorded model in WebUI Chat and the side panel.
- [x] #2 Older rows use trustworthy per-reply generation metadata. Character names and replies without a recorded model retain the normal role and position label.
- [x] #3 The label uses the existing model display conventions and has regression coverage for both clients.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Plan: Test the accessible names on focused replies, then use the same recorded model already rendered in the reply badge. ADR required: no. This extends an existing localized label within the shared message article.
Verified on remote dev at 2c2b659ce8. All 201 focused Vitest tests passed across reply rendering, both Chat entry points, model labels, and recovery. The default role and position remain for missing models, Auto, Unknown, and system messages. The English locale mirror matches the generator, and the app ICU formatter correctly uses each reply's model and position. Scoped ESLint, WebUI typecheck, and diff checks passed. Shared UI typecheck matched the six existing test diagnostics from clean dev. Scoped Bandit completed with zero Python files.
The combined keyboard-navigation regression verifies the recorded-model label on the actual focused reply in the WebUI transcript.
Combined review PR: https://github.com/rmusser01/tldw_server/pull/3994
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Focused assistant replies now include the recorded response model after their existing role and position. Older replies can use saved routing metadata. Replies without an identified model keep the role and position label.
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
