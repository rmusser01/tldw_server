---
id: TASK-17960
title: Plan Research Workspace Claim Ledger, Disagreement Explorer and Interactive
  Briefs
status: Done
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Audit implemented behavior and reuse boundaries, then specify the three features and their phased delivery. Documentation only.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Document existing modules, tests and branch differences separately from proposals.
- [x] #2 Provide a linked PRD and phased implementation plan with acceptance, verification, rollout and ADR checks.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no for this documentation change. ADR paths: Docs/ADR/145-research-workspace-calm-ia-evidence-integrity-and-server-first-persistence.md and Docs/ADR/113-revocable-recipient-share-library.md. Preserve existing boundaries. Assess durable review storage and artifact-only grants before implementation.
Manual check found maximum 16533 across origin/dev and open PRs after gh timeout. Planning artifacts: Docs/Product/Research_Workspace_Evidence_and_Interactive_Briefs_PRD.md and Docs/superpowers/plans/2026-12-17-research-workspace-evidence-and-interactive-briefs.md.
Reviewed local d7a42093b48 and dev c7148732543, including Claims, Studio, workspace storage, Sync, Jobs and Sharing. First validation target is the nested verification report passed to Studio.
ADR required: yes before adopting durable review authority, structured draft boundaries or artifact-only grants. See implementation stages 2A, 3A and 5A. Links and coverage for 22 requirements verified. Three Python examples passed and venv Bandit found no issues in those examples. On local working tree 58 backend checks passed on rerun after one Hypothesis deadline. 42 UI checks passed initially and the three timed-out literature cases passed with a 90s timeout. No product code changed.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Reviewed existing Claims, Research Workspace, Studio, Sync, Jobs and Sharing contracts. Wrote the PRD and five-stage implementation plan linked above, distinguishing existing features from proposed requirements, decision gates, rollout and tests.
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
