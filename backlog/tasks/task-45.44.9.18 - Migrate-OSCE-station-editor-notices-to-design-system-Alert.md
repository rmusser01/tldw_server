---
id: TASK-45.44.9.18
title: Migrate OSCE station editor notices to design-system Alert
status: In Progress
labels:
- design-system
- webui
- extension
- product-state
- quiz
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Replace the five product-state AntD alerts in OsceStationEditor with shared Alert. Preserve the warning copy, announcements, and existing conflict controls and save behavior. Independent dev slice of https://github.com/rmusser01/tldw_server/issues/1666.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 All five editor notices render shared Alert with preserved copy, announcement roles, and action behavior.
- [ ] #2 Focused tests cover privacy guidance, both conflict choices and overwrite confirmation, ambiguous creation, and required-field validation.
- [ ] #3 The product-state guard reports no live editor finding or new exception. Leave the shared baseline and queued Tab PRs untouched.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. Applies the existing Alert contract (Docs/Design/tldw_web_design_system_component_examples.md) without changing shared APIs or durable rules.
Plan: add red coverage to the editor tests, migrate the five render branches, verify the scoped guard and independent PR, and update #1666.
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
