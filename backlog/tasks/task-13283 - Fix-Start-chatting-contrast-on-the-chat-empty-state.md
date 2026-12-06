---
id: TASK-13283
title: Fix Start chatting contrast on the chat empty state
status: Done
assignee: []
created_date: 2026-09-19 14:47
updated_date: 2026-09-19 14:47
labels:
- chat
- webui
- a11y
- ux-audit
dependencies: []
priority: medium
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
The primary empty-state call to action measures 3.13:1 between its white label and its blue fill, where the standard requires 4.5:1 for text at this size. Confirmed by pixel sampling as well as computed styles. It is the only contrast failure on the page, which otherwise passes.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Start chatting reaches at least 4.5:1 against its background.
- [x] #2 The button still reads as the primary action.
- [x] #3 No other chat control regresses below its required ratio.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
The shared primary Button fix in 6ea5c1bde215 (TASK-13539) covers the actual Start chatting action. Verified against dev c67eebfaaf on 2026-12-02. In the signed-in /chat empty state, Chromium computed light contrast ratios of 4.62:1 at rest, 6.50:1 on hover and 6.50:1 while pressed. Dark mode measured 6.71:1, 4.84:1 and 4.84:1. The action used the primary style and Enter focused the chat input in both themes. A page-wide axe color-contrast scan reported zero failing nodes in each theme. The three shared Button and PlaygroundEmpty suites passed all 17 tests. The standalone client was built from 4c9802889c90. Its CTA, EmptyState, Button, shared CSS and WebUI Tailwind configuration match dev. This is a Backlog-only verification of the existing UI fix. Bandit applies to Python sources.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Verified that the Start chatting label meets 4.5:1 in every tested state and that the empty page passes the contrast scan in light and dark themes.
<!-- SECTION:FINAL_SUMMARY:END -->
