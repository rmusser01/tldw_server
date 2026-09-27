---
id: TASK-13379
title: Implement Chat Macros ACP fork execution and retention
status: In Progress
assignee: []
created_date: '2026-09-27 15:14'
updated_date: '2026-09-27 16:08'
labels:
  - chat-macros
  - follow-up
  - acp
dependencies:
  - TASK-13114
references:
  - 'https://github.com/rmusser01/tldw_server/pull/2951'
documentation:
  - Docs/superpowers/specs/2026-07-03-chat-macros-design.md
priority: high
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Complete the deferred ACP-backed macro branch execution and retention workflow from Chat Macros v1/v1.1. Connect real fork/prompt execution, scratch cleanup, explicit keep-forks controls, durable branch lineage and retained-fork links. Begin with architectural brainstorming and requester-approved design before implementation. Native chat fork storage is a separate subsystem; do not expose incomplete native fork APIs or replace ACP session authority.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 A requester-approved design defines retained-fork inspection/continuation, retention policy precedence, lifecycle states, fallback and failure behavior before implementation starts.
- [ ] #2 ACP-selected branches actually execute on owner-authorized, resumable child sessions; chat-native fallback is explicit and required ACP failures do not silently run chat-native.
- [ ] #3 Scratch child lifecycle handles completion, cancellation, timeout, retries and worker recovery without affecting the parent session or creating duplicate children.
- [ ] #4 Keep-forks controls and run detail links reflect real server lifecycle state, obey global privacy/retention limits and handle missing or expired children.
- [ ] #5 Regression coverage exercises execution routing, ownership denial, cleanup failures, retry/recovery, retention controls and retained-fork navigation.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
Architectural brainstorming started 2026-09-27. Baseline origin/dev 9668e1454b. Context inspection found acp_adapter currently selects strategy metadata only; Jobs constructs ChatMacroLLMBranchRunner even for available ACP. Models already expose retain_scratch_branches, retained and acp_child_session_id, but real fork lifecycle is not wired. Preserve the existing default scratch cleanup unless explicitly retained. ADR assessment: ADR-003 governs Jobs ownership; ADR-016 governs ACP persistence. ADR-050 governs separate native chat fork receipts, not permission to reuse unfinished public native forking. New ADR determination remains a design review item for any new durable retention/recovery rule.

2026-09-27 brainstorming decision: the requester wants retained ACP macro forks to reopen and continue with the agent, not only expose saved transcripts/output. Design and implementation approval are still pending. Next clarify runtime lifetime versus persisted continuation, constrained by existing ACP inactivity and retention policy.

2026-09-27 brainstorming decision: retained macro forks stop their agent when the macro completes and restore saved conversation context on explicit reopen, rather than keeping agents running until inactivity expiry. Restoration must be owner-authorized and respect ACP privacy/retention policy. Exact runtime, tool and sandbox state preservation is not yet agreed; current sandbox close destroys the sandbox and its runtime control record, so transcript reconstruction must not be represented as exact runtime resumption. No implementation approval yet.

2026-09-27 brainstorming scope decision: reopening restores conversation history and fork lineage only. Sandbox filesystem contents, tool state and exact native agent/runtime checkpoints are explicitly out of scope. An on-demand fresh ACP runtime must rebuild permitted conversation context without claiming exact agent resumption. Clarifying lifecycle/scope choices are now established; next present architecture approaches and seek design approval.
<!-- SECTION:NOTES:END -->

## Definition of Done
<!-- DOD:BEGIN -->
- [ ] #1 Acceptance criteria completed
- [ ] #2 Tests or verification recorded
- [ ] #3 Documentation updated when relevant
- [ ] #4 Bandit run for touched code when applicable or document non-code/environment skip
- [ ] #5 Final summary added
- [ ] #6 Known skips or blockers documented
<!-- DOD:END -->
