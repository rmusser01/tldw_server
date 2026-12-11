---
id: TASK-16327
title: 'GitHub #3132: Use shared captions in the Chat compaction marker'
status: Done
labels:
- frontend
- accessibility
- github-3132
references:
- https://github.com/rmusser01/tldw_server/issues/3132
- https://github.com/rmusser01/tldw_server/pull/4624
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Complete the N25 type scale migration in the inline Chat transcript compaction marker. Keep the model identifier, expanded summary, timestamp and Clear control readable in narrow transcripts.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 The marker uses the shared 12 px caption wherever it shows labels, actions, or metadata.
- [x] #2 Long model names and expanded summaries stay inside the marker at a 320 px viewport and the toggle remains readable on hover in both themes.
- [x] #3 The existing expand, collapse, and Clear actions remain keyboard operable.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Remote dev base df8adaacd0aedcb543c8629b6740c5ea9285ca85. No new ADR required. ADR-151 governs the Chat workbench. The transcript marker and compaction contract are described in Docs/Design/2026-12-05-chat-horizon-2-knowledge-canvas-multimodal-spec.md, section 2.2.

The marker uses the shared caption token. Long model names wrap inside the transcript and the controls can wrap onto the next line. The toggle uses the semantic foreground color on hover. The focused typography assertion failed before implementation. Chromium reproduced 10 px metadata, an 11 px Clear label, and horizontal overflow at 320 px.

After implementation, 30 focused Vitest tests and scoped ESLint passed. Chromium at 320 × 480 and 900 × 760 px verified type, long model and summary wrapping, normal and hover contrast, and keyboard expand, collapse, and Clear in light and dark themes. Shared UI TypeScript reported the same 32 diagnostics as dev. Bandit found no Python files in the touched frontend scope. Final summary waived by the requester.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
<!-- SECTION:FINAL_SUMMARY:END -->

## Definition of Done
<!-- DOD:BEGIN -->
- [x] #1 Acceptance criteria completed
- [x] #2 Tests or verification recorded
- [x] #3 Documentation updated when relevant
- [x] #4 Bandit run for touched code when applicable or document non-code/environment skip
- [ ] #5 Final summary added
- [x] #6 Known skips or blockers documented
<!-- DOD:END -->
