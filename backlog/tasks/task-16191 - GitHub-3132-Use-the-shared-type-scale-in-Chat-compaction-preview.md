---
id: TASK-16191
title: 'GitHub #3132: Use the shared type scale in Chat compaction preview'
status: Done
labels:
- frontend
- accessibility
- github-3132
references:
- https://github.com/rmusser01/tldw_server/issues/3132
- https://github.com/rmusser01/tldw_server/pull/4616
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Complete the N25 type scale and compact control migration in the Chat compaction preview. Keep the form and its actions usable when the viewport is narrow or short.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 The preview uses a shared 14 px title, 12 px captions and form text, and 32 px compact controls.
- [x] #2 The fields fit at 320 px and the full dialog can be used at short viewport heights, including with a long model name.
- [x] #3 Model selection, summary editing, Apply, and keyboard dismissal preserve the existing compaction behavior.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Remote dev base 7b70e9f86133c1ddc60395b42769cf3d0be0620c. No new ADR required. ADR-151 governs Chat workbench placement. The compaction contract is documented in Docs/Design/2026-12-05-chat-horizon-2-knowledge-canvas-multimodal-spec.md, section 2.2. Applied the shared type and control sizes, stacked fields on narrow screens, and constrained the scrollable dialog to the viewport.

The focused typography assertion failed before implementation. Chromium reproduced 11 px token estimates and a clipped dialog at 320 × 380 px. After implementation, 13 focused Vitest tests and scoped ESLint passed. Chromium passed at 320 × 380 and 900 × 760 px in light and dark themes, verifying shared type and control sizes, contrast, long model names, and keyboard focus, Apply, and Escape.

The cold TypeScript run hit the Node heap limit. The shared UI incremental run reported the same 32 diagnostics as dev. Bandit found no Python files in the touched frontend scope. Final summary waived by the requester.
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
