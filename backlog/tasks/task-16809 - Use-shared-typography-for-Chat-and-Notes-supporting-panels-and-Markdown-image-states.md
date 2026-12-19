---
id: TASK-16809
title: Use shared typography for Chat and Notes supporting panels and Markdown image
  states
status: Done
labels:
- frontend
- accessibility
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Finish #3132 N25 in shared Notes Dock, queue, sidebar, identity, model settings, Quick Chat and Markdown feedback. Resolve invalid warning color in the queue.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Adopt shared type roles for remaining captions, headings and compact actions on these surfaces.
- [x] #2 Long image errors, queue feedback and labels remain readable with valid theme colors.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. Use existing theme tokens and role sizes. Include undefined warning/error colors in Notes collection alerts and the conversation context popover. Keep ADR-098 advisory.
Vitest initially passed 267 of 268 with a stale tutorial mock expectation and one suite unable to resolve PostCSS. Updated the assertion for the optional guide point and exact focus target. All 8 tutorial and 6 inline-code tests then passed using the installed frontend dependencies. Shared lint, scoped lint, strict project and ratchet, scoped TypeScript and diff checks passed. Chrome verified long image failures, warning contrast against surrounding text, queue keyboard editing, typography and touch heights at 320/390/1280 px. Bandit found no Python files.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Aligned shared Chat and Notes panels with type tokens, wrapped image feedback and queue content, and replaced undefined warning and error classes with theme colors.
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
