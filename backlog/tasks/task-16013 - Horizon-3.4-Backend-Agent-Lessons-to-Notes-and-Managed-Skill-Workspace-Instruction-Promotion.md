---
id: TASK-16013
title: 'Horizon 3.4: Backend Agent Lessons to Notes and Managed Skill/Workspace Instruction
  Promotion'
status: Done
labels:
- chat
- lessons
- skills
- notes
- backend
- horizon-3
dependencies:
- TASK-16012
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Implement X11-X12 backend agent lessons proposals with subagent draft-only guard, ordinary Note commit with expected_version/sha256 anti-replay, Workspace Instructions promotion with root/digest revalidation, and Managed Skill promotion with explicit owner re-trust under Context_Integrity.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 Subagents can draft lessons but cannot foreground-commit (403)
- [ ] #2 Note/instruction/skill version or digest drift rejects stale replay with 409 and promoted skills require explicit owner re-trust
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Implemented AgentLessonsService, /api/v1/agent-lessons endpoints, and owner-bound POST /api/v1/skills/{name}/trust integrated with ContextIntegrityResolver runtime digest approvals. Verified 92/92 pytest (H3.4 + full test_skills_api.py) and Bandit 0 issues.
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
