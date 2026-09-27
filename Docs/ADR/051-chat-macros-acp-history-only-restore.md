# ADR-051: Chat Macros ACP History-Only Restore

**Status:** Proposed
**Date:** 2026-09-27
**Backfilled from:** not backfilled
**Decision owner:** Human requester; written spec and ADR awaiting review
**Related task:** TASK-13379
**Related spec/plan:** `Docs/Design/2026-09-27-chat-macros-acp-retention-design.md`

## Decision

Retain ACP macro fork conversation history and minimal lineage in ACP persistence,
stop macro-owned runtimes after each attempt, and restore retained history into a
fresh owner-authorized runtime through fenced, durable operation receipts.

## Context

The requester wants to reopen and continue retained macro forks, with agents stopped
when macros finish. Restoration covers history and lineage only, not sandbox files,
tool state or exact native checkpoints. Existing macro branch records carry a child
ID and retained boolean but do not implement this lifecycle.

Current live-runtime ownership checks reject stopped sessions; streamed assistant
text is not necessarily present in prompt results; runtime creation, transcript
persistence and macro references cross store boundaries. Retrying uncertain creation
or prompt dispatch can create duplicate children or repeated side effects. Successful
close invocation is not reliable evidence of sandbox teardown. Periodic purging is
also insufficient to deny expired restores before physical deletion.

ADR-003 governs Jobs ownership, ADR-016 keeps ACP transcripts in shared ACP storage,
and ADR-018 governs new restore ingress. This decision adds a retained-conversation
lifecycle without changing those boundaries or ADR-041's scheduled-execution gates.
ADR-050's native chat fork receipts concern a separate subsystem.

## Alternatives Considered

| Option | Why rejected |
| --- | --- |
| Keep retained agents alive | Conflicts with the requester-selected stop-and-restore model, retains resources and implies runtime state preservation |
| Restore exact agent or sandbox checkpoints | Outside history/lineage-only scope and unsupported by current runtime close semantics |
| Add a general retained-fork registry with transcript copies | Duplicates ACP conversation authority and broadens the feature unnecessarily |
| Reuse the existing live fork route without a new restore boundary | Closed runtime ownership is unavailable; durable owner and current-scope authorization are needed |
| Coordinate only with process locks or blindly retry uncertain calls | Does not survive worker loss, serialize multiple processes or prove the absence of a previously created runtime |

## Consequences

- Macro branch records own stable product references, retention intent and lifecycle
  projections. ACP owns transcripts, minimal lineage and runtime-operation receipts.
- Restore is explicit, owner/current-scope authorized, idempotent and quota-governed.
  It is not exact native resumption and conveys no previous permission approval.
- Background macro children remain prompt-only, with tool/terminal/filesystem
  calls denied at the adapter boundary. Interactive continuation uses current ACP
  permissions for new user turns, without replaying approvals or macro grants.
- Streamed text must be durably captured before stop. Reopened sessions preserve
  continued history without rewriting the original macro result.
- Cross-store writes use monotonic fenced references and reconciliation, not an
  assumed shared transaction. Unknown creation/dispatch outcomes require recovery;
  adapters lacking the necessary contract remain ineligible for this path.
- Runtime shutdown and history retention are independent. Cleanup evidence and
  non-sensitive handles survive failures until teardown is verified.
- Cleanup remains authorized for recorded owned resources after user deletion or
  revocation, but that service authority cannot read history or create new runtimes.
- Expiry is a transactional read/restore predicate; copying or opening a conversation
  does not itself reset its retention anchor. Physical purge remains maintenance.
- The accepted tradeoff is explicit unavailability/recovery rather than pretending
  incomplete history, uncertain runtimes or expired content can be safely reopened.
- This is ordinary explicit macro execution, not certification for Scheduled Tasks
  Agent automation, and does not expose unfinished native chat fork APIs.

## Follow-Up

- Obtain written-spec/ADR approval before implementation planning.
- Implement and verify the bounded lifecycle under TASK-13379.
- Carry this ADR check into the implementation plan and PR description.
