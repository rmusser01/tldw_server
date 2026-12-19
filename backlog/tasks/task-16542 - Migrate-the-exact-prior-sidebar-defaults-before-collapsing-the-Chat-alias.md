---
id: TASK-16542
title: Migrate the exact prior sidebar defaults before collapsing the Chat alias
status: Done
labels:
- webui
- settings
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
The former full sidebar default contains both chat and chat-workspace. Alias normalization drops a row before the equality check and makes the migration unreachable. Keep customized selections intact.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 The exact prior and legacy defaults both migrate to the current ordered shortcuts.
- [x] #2 Custom selections, including the prior list without the alias and a reordered version, keep their order after alias normalization.
- [x] #3 Verify the sidebar settings and adjacent shortcut behavior.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Follow-up to TASK-12928. ADR assessment: no new decision. The existing sidebar defaults and the consolidated Chat route in ADR-151 are unchanged. Reproduce the old-default failure, compare before alias normalization, then validate custom and historical settings.
The previous full default failed on dev. The repaired settings suites passed 42 tests, including the exact list, legacy list, alias removal and reordering. Both touched files passed scoped TypeScript and the project ESLint baseline. No Python changes for Bandit. No settings schema or public API changes.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Migrate the exact previous defaults before Chat alias normalization. Preserve custom selections and keep the legacy default migration unchanged.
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
