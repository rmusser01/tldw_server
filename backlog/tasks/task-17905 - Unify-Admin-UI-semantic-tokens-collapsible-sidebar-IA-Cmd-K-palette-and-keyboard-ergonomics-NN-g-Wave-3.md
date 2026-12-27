---
id: TASK-17905
title: Unify Admin UI semantic tokens, collapsible sidebar IA, Cmd+K palette, and
  keyboard ergonomics (NN/g Wave 3)
status: Done
labels:
- admin-ui
- ux
- nng
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Wave 3 of Admin UI NN/g usability overhaul: WCAG AA light/dark semantic tokens (--success/--warning/--uncertain) and quiet buttons, dark-mode banner fixes, collapsible sidebar sections with exact active-route match and disambiguated labels, Cmd+K quick-jump CommandPalette, and keyboard shortcut ergonomics.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Tailwind v4 @theme inline maps all semantic design tokens and dark-mode contrast meets WCAG AA
- [x] #2 Collapsible sidebar IA, RBAC-filtered Cmd+K palette (ARIA-valid empty state), and modal-safe global shortcuts work cleanly
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. UI-only Admin UI navigation, Cmd+K palette, keyboard ergonomics, and Tailwind v4 theme token mapping. Bandit skipped (frontend-only changes).
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Mapped all Tailwind v4 semantic tokens in globals.css, added SSR-safe collapsible sidebar IA and RBAC-filtered CommandPalette with ARIA-valid empty state, and guarded global shortcuts when modal dialogs are open.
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
