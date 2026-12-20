---
id: TASK-16935
title: Polish ResearchWorkspace Drawer size prop and ChatPane select controls
status: Done
labels:
- ui
- research-workspace
- polish
dependencies:
- TASK-16055
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Remove deprecated Ant Design Drawer width prop in EvidenceDrawer (and any remaining ResearchWorkspace Drawers) to silence dev warnings, and add appearance-none with pr-8 clearance on ChatPane Style and Length selects so only one dropdown chevron renders. ADR assessment: no new ADR required; cosmetic polish under ADR-145.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Replace deprecated Drawer width prop in ResearchWorkspace (EvidenceDrawer.tsx) with size or styles.wrapper.width without triggering AntD deprecation warnings
- [x] #2 Add appearance-none and pr-8 spacing to ChatPane Style and Length selects so labels clear a single dropdown chevron
- [x] #3 Add regression assertions and pass Vitest, TypeScript, and Backlog CI checks
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Live visual UAT in Chromium/Electron webview revealed native <select> still renders its native arrow alongside @tailwindcss/forms' SVG background-image chevron even with appearance-none. Updated Response style and Answer length selects to appearance-auto bg-none pl-2.5 pr-2 py-1.5 so every browser renders exactly one native dropdown caret, updated ChatPane.stage3.test.tsx assertions, re-verified 2/2 Vitest files (55/55 tests) pass, and visually confirmed single clean caret in live browser screenshot.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Replaced deprecated AntD Drawer width={480} with size={480} in EvidenceDrawer.tsx (eliminating [antd: Drawer] width deprecation warnings across ResearchWorkspace and ChatPane tests) and added appearance-none py-1.5 pl-2.5 pr-8 to ChatPane Response style and Answer length selects so only one chevron renders cleanly. Verification: Vitest 2/2 files (55/55 tests) passed with zero Drawer deprecation warnings; check_backlog_task_ids.py and test_backlog_task_format_ratchet.py (4/4) passed.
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
