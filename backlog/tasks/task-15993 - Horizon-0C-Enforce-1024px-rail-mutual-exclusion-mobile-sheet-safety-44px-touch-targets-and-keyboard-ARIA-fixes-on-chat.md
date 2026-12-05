---
id: TASK-15993
title: 'Horizon 0C: Enforce 1024px rail mutual exclusion, mobile sheet safety, 44px
  touch targets, and keyboard/ARIA fixes on /chat'
status: Done
labels:
- webui
- chat
- a11y
- responsive
dependencies:
- TASK-15990
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Prevent 1024px/1440px multi-panel collapse via mutual exclusion, remove colliding right-edge Artifacts tab, single-mount cockpit rails by viewport, default mobile /chat out of Focus trap with overlay bottom-sheet panels, remove static Composer badge, enforce 44px touch targets, fix mobile Artifacts dialog focus trap, Thread Search aria-label, popover aria-expanded, ghost shortcuts, and ChatSidebar landmark/routing.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 At 1024x768 opening Context/Runtime/Artifacts enforces mutual exclusion and keeps center chat >= 520px with zero overlapping controls
- [x] #2 Mobile 390x844 keeps Header reachable, prevents Composer footer offscreen overflow, and meets 44px touch targets & keyboard/ARIA contracts
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Enforced 1024px-1439px Context/Runtime/Artifacts mutual exclusion with ChatSidebar auto-collapse in Playground.tsx; removed colliding right-edge playground-artifacts-edge-expand button; added activeSurface single-mounting and Escape-dismissible overlay bottom sheets (max-h-[65dvh]) in PlaygroundCockpitShell.tsx; defaulted mobile /chat to cockpit with mobileCockpitPanel=null; removed static Composer badge; upgraded mobile Artifacts to focus-trapped AntD Drawer; upgraded Thread Search & Shortcuts buttons and History on chip to 44px touch targets with aria-label/whitespace-nowrap; added aria-expanded to all 6 composer/tool disclosure triggers; added ignoreIfEditable to Ctrl+Shift+U/H and modal-safe Cmd/Ctrl+F; fixed ChatSidebar <aside> landmark, h-dvh, hosted /account route, PageHelpModal <kbd> wrapping, and strict / match in shortcut-active.ts.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Horizon 0C completed and verified: 7/7 ui Vitest suites (48/48 tests), 2/2 ChatSidebar suites (47/47 tests), and 7/7 targeted Playground.search.integration artifacts/shortcuts/search tests passing. No Python files touched (Bandit N/A).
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
