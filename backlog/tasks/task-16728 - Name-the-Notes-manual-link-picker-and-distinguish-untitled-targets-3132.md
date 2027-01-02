---
id: TASK-16728
title: Name the Notes manual link picker and distinguish untitled targets (#3132)
status: Done
labels:
- frontend
- accessibility
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Give keyboard and screen reader users readable link choices without exposing internal note IDs.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Provide a translated accessible name for the target combobox.
- [x] #2 Distinguish duplicate titles and label blank titles without raw IDs.
- [x] #3 Verify the intended target is saved and unavailable targets stay excluded.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. Reuses Notes translation, picker and graph conventions with unchanged persistence.
Vitest run --maxWorkers=1 NotesManagerPage.stage6.manual-links.test.tsx NotesManagerPage.stage5.graph-panels.test.tsx reproduced the missing name then passed 18/18. Manual links passed 4/4 again after switching to nonvirtual options and asserting the actual listbox. Playwright Chrome 360px isolated picker with real Ant Select and English locale verified keyboard selection of the second duplicate and no hidden ID text. No native screen reader run. Copy lint tests 19/19 and both scans passed. Shared hooks lint, strict tsc, strict ratchet, scoped UI tsc and git diff --check passed. No Python changes for Bandit. No separate documentation needed.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Named the Notes manual link picker, reserved existing titles when numbering duplicates, and kept internal IDs out of blank titles and accessible options while saving the chosen ID.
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
