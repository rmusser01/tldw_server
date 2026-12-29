---
id: TASK-18638
title: Keep auth template mappings added while the MCP Hub template is loading
status: In Progress
created_date: 2026-12-29 19:02
labels:
- webui
- mcp
- bug
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
In the MCP Hub external servers tab, the auth template load replaces the mappings in state when its reply arrives, but Add Mapping stays enabled during the load, so a mapping added before the reply is lost. After a server switch the previous server's mappings also stay editable until the new reply arrives. Found by an Opus review of test fixes for PR #5884; the bug is older than that release.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 Add Mapping, and every control that edits or saves auth template mappings, cannot be used until the template reply arrives
- [ ] #2 A failed template load leaves the controls usable and shows the error
- [ ] #3 Switching servers during a load never shows, edits or saves another server's mappings
- [ ] #4 A test with a delayed reply fails before the fix and passes after it
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. Small UI state fix that changes no interface, storage or policy.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->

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
