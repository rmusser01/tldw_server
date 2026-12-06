---
id: TASK-13273
title: Sidepanel chat setup gate names the wrong destination
status: Done
assignee: []
created_date: 2026-09-19 14:47
updated_date: 2026-09-19 14:47
labels:
- extension
- chat
- copy
- ux-audit
dependencies: []
priority: medium
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Navigating to chat in the extension sidepanel renders "Finish setup to open Companion Home". The user asked for chat and is told what a different surface needs. Reproduced against a freshly built extension from dev.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 The setup gate names the surface the user actually requested.
- [x] #2 The gate copy is derived from the requested route rather than hard-coded.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Verified on dev at bed3886c14f123f6ce5b30ef760b64337e71225e. The side panel home resolver and route registry select distinct Chat and Companion components. Commit ac7d9c1aa8 made Chat the default when Companion is unavailable.
Built the production Chrome extension from that revision and loaded it in a fresh Chromium 145.0.7632.6 profile without a server connection. The default side panel, /chat and /?view=chat all displayed “We couldn’t verify the chat connection” with Retry and Server settings. Both /companion and /?view=companion displayed “Companion routes are unavailable”. On each Companion entry, pressing Enter on Open chat displayed the Chat connection guidance. All five entries and both keyboard transitions completed with zero page errors.
The four route, Companion and Chat empty-state suites passed all 26 tests under the extension configuration. They cover the separate first-run message “Finish setup to start chatting”. All 290 Chat ownership tests also passed, including cold verification, Retry and Server settings. The PR changes one Backlog record. The existing route selection remains in place, so this verification requires no ADR or Bandit run.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Verified that the extension selects Chat or Companion guidance from the requested route. A fresh installation offered Chat connection recovery on all three Chat entries. From either Companion entry, the Open chat link reached that same recovery panel by keyboard. The Chat component also passed its first-run setup copy test.
<!-- SECTION:FINAL_SUMMARY:END -->
