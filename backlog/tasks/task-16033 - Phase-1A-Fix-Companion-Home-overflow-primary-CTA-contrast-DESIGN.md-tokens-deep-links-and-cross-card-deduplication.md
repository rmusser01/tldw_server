---
id: TASK-16033
title: 'Phase 1A: Fix Companion Home overflow, primary CTA contrast, DESIGN.md tokens,
  deep links, and cross-card deduplication'
status: Done
labels:
- webui
- ux
- companion-home
- phase-1
dependencies:
- TASK-16032
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Address P0-1, P1-2, P1-3, P2-1, and P3-1 from the Companion Homepage UX review: fix --color-primary-foreground contrast token (white on Command Blue), eliminate unbroken-title horizontal overflow in CardShell and AutomationInboxCard, fix AntD link override breaking the Open conversation primary CTA, migrate cards from rounded-3xl/backdrop-blur-sm/AntD Card to DESIGN.md rounded-xl hairline panels and rounded-md controls, use relative timestamps with <time dateTime>, route deep links to authoritative entity targets (/notifications, /collections?item=, /notes?note=, /companion?section=), enforce single-home cross-card deduplication, and add View all (N) overflow links.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Unbroken long titles wrap cleanly with zero horizontal viewport overflow at 1440px, 1024px, and 390px
- [x] #2 --color-primary-foreground resolves to white (255 255 255) on Command Blue and primary CTAs render filled without AntD link overrides
- [x] #3 Home panels adhere to DESIGN.md (rounded-xl, 1px hairline border, no backdrop-blur-sm, rounded-md buttons) and show relative timestamps
- [x] #4 Deep links pass entity IDs (/notes?note=, /collections?item=, /notifications, /companion?section=) with zero circular /companion loops
- [x] #5 No entity appears in multiple Home cards simultaneously and truncated cards expose a View all (N) link
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR check: ADR required: no (governed by Docs/ADR/096-webui-home-control-center-and-multi-persona-hub.md).
Governing ADR renumbered to Docs/ADR/137-webui-home-control-center-and-multi-persona-hub.md (TASK-16032).
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Fixed unbroken-title overflow with min-w-0/break-words/line-clamp-2 in CardShell and AutomationInboxCard, updated primary buttons to bg-primaryStrong text-primary-strong-foreground, migrated cards to DESIGN.md rounded-xl hairline panels with relative <time dateTime> timestamps, fixed deep links (/notes?note=, /collections?item=, /notifications?selected=, /companion?section=&id=), wired ?item= in CollectionsPlaygroundPage and ?selected= in NotificationsRoute, enforced cross-card deduplication in companion-home.ts, and added View all (N) overflow links. Verified 26/26 Vitest tests passing.
<!-- SECTION:FINAL_SUMMARY:END -->

## Definition of Done
<!-- DOD:BEGIN -->
- [ ] #1 Acceptance criteria completed
- [ ] #2 Tests or verification recorded
- [ ] #3 Documentation updated when relevant
- [ ] #4 Bandit run for touched code when applicable or document non-code/environment skip
- [ ] #5 Final summary added
- [ ] #6 Known skips or blockers documented
<!-- DOD:END -->
