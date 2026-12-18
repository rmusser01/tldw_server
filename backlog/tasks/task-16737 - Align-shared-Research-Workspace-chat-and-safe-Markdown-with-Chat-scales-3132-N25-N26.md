---
id: TASK-16737
title: Align shared Research Workspace chat and safe Markdown with Chat scales (#3132
  N25 N26)
status: Done
labels:
- frontend
- accessibility
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Keep shared chat actions and restricted Markdown readable at narrow widths while preserving link and image restrictions.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Cover the shared pane and safe Markdown with Chat design guards.
- [x] #2 Use shared type and control tokens, preserve touch targets and wrap long text.
- [x] #3 Verify rendering, narrow layout and existing safety behavior.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. Apply existing typography and control scales within the isolated shared renderer. Avoid nested interactive links inside citation buttons.
Open PR IDs checked via paginated gh graphql after allocator timeout (highest 16546, origin/dev 16476). Red tests caught 13 scale violations and duplicate interactive links. From apps/packages/ui, ./node_modules/.bin/vitest run SharedWorkspaceSafeMarkdown.test SharedWorkspaceChatPane.render-cap chat-notes-color-classes.guard.test passed 32/32. node /private/tmp/check737.cjs ran Chromium with real pane, stubbed catalog/model selector, synthetic messages and both clients' Tailwind styles. 280 touch and 360/900 desktop passed overflow checks with 400-character text, fenced code, tables and citations, button minimum heights, message link and citation activation. Shared UI lint, strict tsc, strict ratchet and git diff --cached --check passed. No Python for Bandit, docs changes or live server needed. Native assistive technology not exercised.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Enforce shared chat scales, reflow long Markdown, and keep citation buttons free of nested links while preserving safe message and preview links.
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
