---
id: TASK-15967
title: Use shared typography in the Chat startup template preview
status: Done
labels:
- frontend
- typography
- accessibility
references:
- https://github.com/rmusser01/tldw_server/issues/3132
- Docs/Design/2026-10-02-notes-chat-ux-review.md
- https://github.com/rmusser01/tldw_server/pull/4114
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Continue N25 in GitHub #3132 by applying shared type roles to startup template and role-play setup summaries in Chat.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Summary labels, template values, and guidance use the shared type scale.
- [x] #2 Long model, prompt, and identity values fit narrow dialog widths with enlarged text.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR assessment. This migration reuses the existing shared typography roles in one dialog. No new ADR is needed.
Verification on remote dev fe964be96f. Three preview assertions failed against the original type roles, and Chromium reproduced horizontal overflow from long model, prompt, and assistant values. All 20 focused Vitest tests and 48 Chromium layout cases at 240, 320, and 768 px passed. WebUI typecheck, extension compile, and the scoped lint comparison passed. Scoped lint matched the three existing warnings. Shared UI typechecking and the product-state guard match the 12 diagnostics and 27 findings on dev. Bandit found zero Python lines in the touched scope.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Applied shared label and body typography to startup templates and role-play setup summaries, with caption typography for Prompt Studio guidance. Long values wrap in both one-column and two-column summaries.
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
