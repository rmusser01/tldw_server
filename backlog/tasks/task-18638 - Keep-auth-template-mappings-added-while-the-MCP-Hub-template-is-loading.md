---
id: TASK-18638
title: Keep auth template mappings added while the MCP Hub template is loading
status: Done
created_date: 2026-12-29 19:02
labels:
- webui
- mcp
- bug
updated_date: 2026-12-29 19:37
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
In the MCP Hub external servers tab, the auth template load replaces the mappings in state when its reply arrives, but Add Mapping stays enabled during the load, so a mapping added before the reply is lost. After a server switch the previous server's mappings also stay editable until the new reply arrives. Found by an Opus review of test fixes for PR #5884; the bug is older than that release.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Add Mapping, and every control that edits or saves auth template mappings, cannot be used until the template reply arrives
- [x] #2 A failed template load leaves the controls usable and shows the error
- [x] #3 Switching servers during a load never shows, edits or saves another server's mappings
- [x] #4 A test with a delayed reply fails before the fix and passes after it
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. Small UI state fix that changes no interface, storage or policy.
Three replies could replace mappings: the template load, the save reply, and a reload that overtook a pending save. Verification: ExternalServersTab.test.tsx (7 new tests, each seen failing first), the neighbouring MCP Hub page and setup tests, ESLint, tsc (no errors in the changed files), the strict TypeScript ratchet, and the real component in Chromium against origin/dev with slow stub replies. Opus review: three rounds, all findings fixed. Bandit does not apply (TypeScript only); no documentation describes this behaviour. On an overloaded Mac the long form tests in this file reach their 15 s limit, on unmodified dev too; they pass with a longer limit.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Mappings are cleared and Add Mapping is locked while an auth template loads, save replies no longer replace the mappings on screen, and returning to a server waits for its pending save before loading. A failed load's error no longer follows the user to another server.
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
