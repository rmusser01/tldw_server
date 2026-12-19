---
id: TASK-16589
title: Align Chat message size preferences with the shared type scale (#3132 N25)
status: Done
labels:
- frontend
- accessibility
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
The default message token is 15px and replies mix the selected size with a second text-message utility. Align built-in themes, pre-hydration styles, and small, medium and large Chat preferences.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Built-in themes and client fallbacks use 16px for messages. Preserve custom theme message sizes and Primer font choices.
- [x] #2 Use one size per turn, covering 14/16/20px and fallback preferences across both clients. Verify actual Markdown, responsive layout and theme changes.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. Uses the existing theme token and Chat size preferences without a schema change. Five initial tests exposed old defaults, large sizing and competing classes. Browser verification and two added integration cases caught nested prose resetting user Markdown to 16px. bunx vitest run --maxWorkers=2 src/themes/__tests__ Markdown.inline-code Markdown.surfaces chat-width.cross-surface turn-presentation PlaygroundUserMessage MessageContent Message.heading-offset Message.error-recovery Message.memoization Message.mermaid-rendering Message.routing-fallback visual-identity-message-state ChatSettings.test.tsx chat-notes-color-classes.guard.test.ts passed 570 tests across 31 files. Playwright Chrome node /private/tmp/work589/browser.cjs passed WebUI and extension styles at 320, 375, 768, 1024 and 1920px with rendered Markdown and HumanMessage, simulated preferences, all six presets in light and dark, a custom 15px theme, and initial and cleared state. Measurements after two animation frames verified computed sizes and horizontal fit. Shared UI lint, strict and scoped TypeScript, strict ratchet, copy lint and six tests, and diff checks passed. No Python files for Bandit.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Chat defaults to 14, 16 and 20px for small, medium and large. The shared Markdown wrapper inherits the role preference without resetting user bubbles. Primer keeps its monospace family and saved theme sizes are untouched.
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
