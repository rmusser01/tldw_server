---
id: TASK-16394
title: 'GitHub #3132: Announce shared Notes and Chat toast outcomes'
status: Done
labels:
- frontend
- accessibility
- notes
- chat
- github
references:
- https://github.com/rmusser01/tldw_server/issues/3132
- Docs/Design/2026-10-02-notes-chat-ux-review.md
- https://github.com/rmusser01/tldw_server/pull/4446
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
AX-06 and N24 call for Notes and Chat toast outcomes to reach the app live announcer through the existing Ant Design message hook. The regions are mounted and the hook still forwards toasts alone. Announce ordinary feedback and give the Save to Notes and Restore note action toasts explicit spoken text.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Plain info, success and warning outcomes announce politely and errors announce assertively through the existing app regions.
- [x] #2 Saved to Notes and restored-note toasts announce their result and Open note action, and the visible action remains operable.
- [x] #3 Existing keyed updates, duration, dismissal and close callbacks work through the adapter. Loading messages and Notes undo results that already have inline status avoid a second announcement.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
AX-06 in Docs/Design/2026-10-02-notes-chat-ux-review.md specifies using useAntdMessage with the existing LiveAnnouncer. The existing shared app provider contract governs this adapter, with no new durable architecture decision.
Verified 493 shared UI tests and 9 WebUI app provider tests. Two existing Chat last-reply toolbar failures reproduced on clean dev and were isolated from the final passing set. Chromium exercised the production toast components and live regions, including both Open note actions.
Required shared UI lint, the import-cycle check, and copy lint passed. Shared UI TypeScript reproduced the 32 diagnostics from clean dev. Bandit was inapplicable for the TypeScript and Markdown scope.
Rebased #4446 onto c2debac59f. Renumbered from TASK-16154 because dev uses that ID for another task. New ID TASK-16394. Verified Notes and Chat announcements with 155 tests and scoped ESLint. Reproduced three failures, opened the View menu before choosing Graph during save and tested the hidden but focusable Copy action for older replies in both shells. No Python changes.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Notes and Chat now publish ordinary feedback and actionable note confirmations through the shared polite and assertive live regions. Undo reports success and partial completion after the offer is dismissed. Explicit Notes saves announce through the app when the editor resets or changes view. Quiet saves and clean reloads retain inline status feedback.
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
