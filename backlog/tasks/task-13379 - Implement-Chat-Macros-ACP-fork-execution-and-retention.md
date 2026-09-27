---
id: TASK-13379
title: Implement Chat Macros ACP fork execution and retention
status: In Progress
assignee: []
created_date: '2026-09-27 15:14'
updated_date: '2026-09-27 19:49'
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
  - Docs/Design/2026-09-27-chat-macros-acp-retention-design.md
  - Docs/ADR/051-chat-macros-acp-history-only-restore.md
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

2026-09-27 design section 1 approved: extend existing macro branch records rather than add a general retained-fork registry. ACP stays the conversation storage authority. Real ACP child branches stop their agents at completion; explicitly retained history and lineage can be reopened into fresh owner-authorized sessions. Repeated reopenings include the continued conversation, not only the original macro output. Expired history is unavailable. Next review controls, failure/recovery behavior, security and tests; full written-spec and implementation-plan approval gates are not yet satisfied.

2026-09-27 requester asked for a source-grounded design review before continuing. Review identified required spec safeguards: (1) closed forks cannot reopen through the existing live-runtime authorization path: runner close removes ownership, and the public fork route requires live ownership; use a separate restore flow with durable branch/session owner and current-scope checks, without weakening live-session access. (2) ACP prompt responses may contain only stopReason while assistant text arrives via session/update; persist ordered, session-scoped conversation text before stop, including interrupted turns, and reject unsupported replay content explicitly. (3) child runtime creation and transcript persistence span separate operations; reserve durable operation identity, persist child/attempt identities immediately, serialize concurrent reopen/cleanup with a DB-backed claim, and recover uncertain creation rather than blindly retry. Existing macro failure upsert omits child ID and can erase it. Keep latest continued-history pointer distinct from the original macro result. (4) sandbox close suppresses runtime-close/cancel/destroy errors and deletes control records; successful close invocation is not sufficient evidence of teardown. Require verified stop/cleanup outcomes plus recoverable pending cleanup on completion, failure, cancellation, timeout and worker restart, preserving parent isolation. (5) rebuild current effective policy and validated tool/workspace configuration; background sessions must not wait for unattached UI approvals or inherit prior approvals, and restore must not replay stale credential/config grants. (6) retention currently relies on periodic purge; enforce expiry atomically before history access/restore and prevent reopen-only activity from extending retention or racing purge. Specify retention precedence at admission and distinguish no-ACP-fork from genuinely saved history in UI. These are design gaps, not regressions introduced by this task. Application files unchanged; runtime tests and Bandit not run because this is a read-only design review plus tracking update. Controls/recovery design approval is conditional on this review; present corrections for approval before writing the spec or implementation plan.

2026-09-27 requester approved incorporating all review safeguards into the written design spec. Proceed with documentation only; written-spec review and implementation-plan approval remain separate gates. ADR required: yes, because durable owner-authorized retained-conversation restore and cross-store operation recovery are new persistence/API rules; draft ADR-051 after checking current dev and active worktrees for number collisions. ADR-003, ADR-016 and ADR-018 continue to govern Jobs, ACP persistence and new endpoint authorization. Canonical new design will live in Docs/Design/ per project instructions, linked to the original Chat Macros spec.

2026-09-27 written spec drafted in Docs/Design/2026-09-27-chat-macros-acp-retention-design.md, with Proposed ADR-051 indexed in Docs/ADR/README.md. Covers all approved review safeguards, source-cut consistency, explicit false retention precedence, current server retention limits, separate history/runtime/execution states, latest continued-history linkage, stream capture, fenced operation receipts, verified teardown and read-time expiry. Self-review tightened first-prompt expiry checks, receipt replay after close, Jobs-backed restore, and cleanup authority after owner deletion/revocation. Background children remain prompt-only at the adapter/policy boundary; interactive reopen uses current ACP permissions for new user turns. This is documentation-only; no application implementation, test changes or full task completion. Next gate is requester review of the written spec and Proposed ADR before implementation planning.

Documentation verification: both new documents passed relative-link existence checks, placeholder scan and ASCII validation; fresh git diff --check passed for tracked edits and no-index checks passed for both new documents. Bandit, pytest and application builds are not applicable to this documentation-only change; no touched application code. Task stays In Progress and acceptance criteria remain unchecked pending written-spec approval and implementation.

2026-09-27 written-spec review requested before continuing. Five remaining design gaps found: P1 Jobs-created runtime/API-worker handoff is unspecified; ACPRunnerClient/get_runner_client owns sessions per process, and Sandbox streams stdin queues are in-process even with optional Redis output fanout. A durable session receipt alone does not make Open in ACP actionable from another process. Require an explicit runtime-owner transport/attach contract and cross-process tests, without weakening ownership checks. P1 prompt-only enforcement cannot be equated with denying Python ACP permission requests: Go runner handles downstream fs/search/git/terminal requests locally, and downstream commands can have their own tools. Specify exact supported agent/backend restriction evidence and include tools/tldw-agent scope where needed; unsupported paths stay unavailable. P1 restored prompts are not explicitly serialized: updates identify the session, not a guaranteed turn identity, and the spec fences reopen/close/cleanup but does not define a single in-flight prompt/first-bootstrap claim. Require prompt admission fencing through persistence/drain and close/cancel coordination, with concurrent-tab/API tests. P2 failed enqueue is incorrectly always described as known pre-launch: lost acknowledgement/process interruption may follow durable Job admission. Bind Job identity to the receipt and reconcile via existing owner-scoped Jobs active/archive identity lookup before retry; distinguish proven rollback from unknown admission. P2 full-history copies and operation receipts have no explicit cumulative storage bound; existing ACP config bounds concurrency/token use/time but not retained-history count/bytes, and disabled purge can retain copies indefinitely. Define bounded retained bytes/count, superseded-head reclamation preserving live references and minimal lineage, plus completed-receipt GC; unresolved cleanup receipts must remain recoverable. Recommend a bounded first-runtime feasibility/proof stage before broad implementation, requiring one actual eligible runtime rather than vacuous all-enabled-runtime checks. Spec/ADR/application files unchanged; only task review notes updated. No runtime tests performed; findings are source-grounded design gaps, not new implementation regressions. Await approval to revise the written spec before planning.

2026-09-27 requester approved revising the written spec and Proposed ADR with all five second-review corrections plus a non-vacuous first-runtime proof gate. This step is documentation only: runtime-owner routing, enforceable agent/backend restrictions, serialized prompt/bootstrap capture, uncertain Jobs admission reconciliation, and finite cumulative storage/receipt bounds. Written-spec approval before implementation planning remains required; no adapter is certified and no application implementation is authorized by this revision.

2026-09-27 approved second-review corrections incorporated into the canonical design and Proposed ADR-051. Added one owner/epoch per runtime with authenticated cross-process control and independent capture; explicit tested agent/backend/version eligibility covering Go-local RPCs and agent process bypasses; durable single-in-flight prompt/first-bootstrap fencing through stream barrier, drain and persistence; scoped Jobs identity bound before enqueue with unknown-admission reconciliation; mandatory finite owner/global history-byte, copy-count and receipt caps with reservations and reference-safe reclamation. Receipt replay is finite; expected_generation plus history revision rejects stale creation after GC, and every admitted create advances generation even if it later fails. Lineage/provenance IDs alone do not pin superseded payloads. First plan stage must prove at least one real adapter configuration before broad implementation; zero eligible runtimes is not completion. Self-review checked lifecycle/permission/storage/receipt consistency and retained the written-spec approval gate. Fresh git diff --check, ASCII/placeholder scan, relative-link existence checks and required-review-section/obsolete-contract checks passed. Changes are documentation/task records only; pytest, builds and Bandit are not applicable and were not run. No runtime proof performed, no backend certified, no application code or implementation plan written. Task remains In Progress awaiting requester review of the revised written spec and Proposed ADR before planning.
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
