---
id: TASK-16780
title: Document the shared Chat and Notes workspace design for review (#3132 S6)
status: Done
labels:
- docs
- frontend
- accessibility
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
The S6 trial guide describes five experiments but does not connect them to the proposed shared layout, existing architecture decisions, dependencies and approval criteria. Supply a design for review without enabling rollout.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Map the five workspace regions and mobile behavior to current surfaces and accepted ADRs.
- [x] #2 Separate implemented trials from pending migration, participant feedback and dependency verification.
- [x] #3 Link the trial plan and validate references and evidence.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. This proposal preserves the Notes inspector in Docs/ADR/142-notes-workspace-ia-calm-writing-and-lifecycle-boundaries.md and the WebUI workbench in Docs/ADR/151-webui-chat-workbench-consolidation-and-offline-shell.md.
Verified all 19 local Markdown links and anchors in the design and trial guide plus five feature flag keys and false defaults using Node assertions. Checked the current workspace components, browser scenarios, accepted ADRs and open #3128 and #3129 requirements via gh. No UI or Python changed. Bandit does not apply. Participant sessions, native listening and review remain pending.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Prepared an S6 proposal for review and linked the existing trial guide. It records how both pages use the shared frame, what is still experimental and how to evaluate migration.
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
