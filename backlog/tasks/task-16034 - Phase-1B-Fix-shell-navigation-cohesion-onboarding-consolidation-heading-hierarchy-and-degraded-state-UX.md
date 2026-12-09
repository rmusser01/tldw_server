---
id: TASK-16034
title: 'Phase 1B: Fix shell navigation cohesion, onboarding consolidation, heading
  hierarchy, and degraded state UX'
status: Done
labels:
- webui
- ux
- navigation
- a11y
- phase-1
dependencies:
- TASK-16033
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Address P1-5, P1-6, P2-2, P2-4, P3-2, P3-3, and P3-4: add /persona (Persona Garden) and /notifications to HEADER_SHORTCUT_IDS and header-shortcut-items.ts; clean up ChatHeader and WebLayout (remove duplicate desktop Expand sidebar trigger when persistent rail is visible, label Apps launcher replacing Signpost-only icon, single-row mobile header with Search access, keep Bell icon with status indicator when degraded, replace min-h-[135vh] with min-h-screen); delete redundant WhatsNextCard; move FirstSourceMilestonePrompt below H1 and upgrade GettingStartedSection to H2; consolidate setup/provider/quota/demo/onboarding into one prioritized Advisory Slot; render em-dash instead of 0 for degraded/unconfigured counts, add inline Retry and Refresh loading/timestamp feedback, add loading skeletons, and internationalize remaining literals.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Persona Garden (/persona) and Notifications (/notifications) appear in HeaderShortcuts and pass shortcut migration tests
- [x] #2 Desktop header removes duplicate sidebar toggle; mobile header stays single-row with accessible Search and clear Bell degraded indicator; WebLayout uses min-h-screen
- [x] #3 WhatsNextCard removed; heading hierarchy is strictly H1 -> H2 -> H3 with zero pre-H1 headings; max 1 priority advisory shown at a time
- [x] #4 Degraded and setup-blocked states show em-dash instead of 0, inline Retry buttons, Refresh loading state + Last synced time, and skeleton placeholders
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR check: ADR required: no (governed by Docs/ADR/096-webui-home-control-center-and-multi-persona-hub.md).
Governing ADR renumbered to Docs/ADR/137-webui-home-control-center-and-multi-persona-hub.md (TASK-16032).
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Completed Phase 1B: registered notifications and persona-garden in HEADER_SHORTCUT_IDS + HeaderShortcuts, fixed WebLayout min-h-screen & duplicate desktop sidebar toggle, made ChatHeader single-row on mobile with LayoutGrid Apps trigger and status-dot Bell, deleted WhatsNextCard, modernized GettingStartedSection to H2 + DESIGN.md cards, added PriorityAdvisorySlot & HomeSkeleton, fixed degraded grammar + Retry + Last synced, and moved FirstSourceMilestonePrompt below H1. Verified 15 Vitest files (196 tests) passing.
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
