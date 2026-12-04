---
id: TASK-16031
title: Qualify enforced process isolation for the Chat Macros ACP proof
status: To Do
labels:
- acp
- chat-macros
- isolation
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Stage 1 prerequisite for TASK-13379 under ADR-136. Native OpenCode 1.19.6 runs in the restricted stdio preflight, but failed to initialize in three attempts to enforce per-agent Landlock process I/O. Find one exact agent/runner/backend configuration that both starts the candidate and independently enforces the approved prompt-only restrictions. Do not enable a linked runtime or start Stage 2 from this task alone.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 Reviewed and pinned launch configuration initializes and completes a real ACP turn with a synthetic provider.
- [ ] #2 Negative tests exercise blocked agent-local unrelated reads, writes and exec plus arbitrary egress; provider channel and necessary runtime assets remain narrowly available.
- [ ] #3 Record exact executable/image/policy identities and both successful and denied outcomes; preserve exact-resource teardown and isolation of the host and unrelated sessions.
- [ ] #4 Hand the reviewed configuration and reproducible command back to TASK-13379 for the full nine-check Jobs/API runtime proof, or record the bounded stop reason.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR assessment: no new ADR for qualification against the existing ADR-136 isolation rules. Reassess if a candidate requires a durable new boundary.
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
