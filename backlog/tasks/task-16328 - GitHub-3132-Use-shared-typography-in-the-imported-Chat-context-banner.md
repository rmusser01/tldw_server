---
id: TASK-16328
title: 'GitHub #3132: Use shared typography in the imported Chat context banner'
status: Done
labels:
- frontend
- accessibility
- github-3132
references:
- https://github.com/rmusser01/tldw_server/issues/3132
- https://github.com/rmusser01/tldw_server/pull/4632
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Complete the N25 typography and control scale migration in the Chat composer banner that shows page context copied from the side panel.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 The banner uses a shared 14 px title and 12 px captions and has a 32 px Remove target.
- [x] #2 Long page titles can use two lines at narrow widths while the URL and snippet preview remain compact.
- [x] #3 Removing imported context through the banner preserves the copied draft.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Remote dev base df8adaacd0aedcb543c8629b6740c5ea9285ca85. No new ADR required. ADR-151 governs the Chat workbench. The handoff flow is described in Docs/Design/2026-10-04-chat-conversation-ux-remediation-design.md. The banner uses the shared title and caption sizes, allows two lines for the page title, and aligns a 32 px Remove target with the title.

The focused typography assertion failed before implementation. Chromium reproduced a one-line title and a 24 px Remove target at 320 px. After implementation, 87 focused Vitest tests and scoped ESLint passed. Chromium at 320 × 480 and 900 × 760 px verified title wrapping, caption sizes, contrast and keyboard removal with the draft preserved in both themes. A 320 px variant with missing page metadata verified the fallback title and snippet copy.

Shared UI TypeScript reported the same 32 diagnostics as dev. Bandit found no Python files in the touched frontend scope. Final summary waived by the requester.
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
