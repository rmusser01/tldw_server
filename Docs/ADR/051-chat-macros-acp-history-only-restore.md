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

Current runner ownership and Sandbox stdin queues are process-local, so durable
session IDs do not provide API-worker control of Jobs-created agents. Python
permission denial does not constrain Go-local downstream RPC handling or tools
built into an agent process. ACP updates may identify only the session, making
overlapping prompts and bootstrap dispatch unsafe without an owner-side turn fence.
Jobs enqueue acknowledgement can be lost after durable admission. Full-history
copies and operation receipts also need finite capacity bounds independent of
age-based purge, which can be disabled.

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
| Treat persisted IDs or output-only fanout as runtime attachment | Does not route control commands to the process that owns the runtime |
| Trust advertised capabilities or Python permission denial alone | Does not restrict locally handled Go RPCs, agent-native tools or direct process I/O |

## Consequences

- Macro branch records own stable product references, retention intent and lifecycle
  projections. ACP owns transcripts, minimal lineage and runtime-operation receipts.
- Restore is explicit, owner/current-scope authorized, idempotent and quota-governed.
  It is not exact native resumption and conveys no previous permission approval.
- Each generation has one authenticated runtime control owner and transport epoch.
  API/Jobs processes route control and stream access to that owner; attaching never
  creates another agent. Stale epochs and uncertain owner loss require recovery.
- Background macro children remain prompt-only through an explicitly tested
  adapter/backend/agent-version allowlist. Enforcement covers downstream Go RPCs,
  agent-local tools/direct process I/O and unauthorized MCP/egress, not just Python
  permission requests or prompt wording. Unsupported configurations stay unavailable.
  Interactive continuation uses current ACP permissions for new user turns,
  without replaying approvals or macro grants.
- Streamed text must be durably captured before stop. Reopened sessions preserve
  continued history without rewriting the original macro result.
- All linked prompt ingress shares a durable single-in-flight turn/bootstrap fence.
  Its claim spans dispatch, terminal event drain and persistence. Close/cancel blocks
  new turns, and unknown dispatch cannot be retried just because a lease expires.
  Owner-issued event identities and barriers prevent late events crossing turns.
- Cross-store writes use monotonic fenced references and reconciliation, not an
  assumed shared transaction. Unknown creation/dispatch outcomes require recovery;
  adapters lacking the necessary contract remain ineligible for this path.
- Restore receipts bind a scoped durable Jobs identity before enqueue. Lost
  acknowledgement is reconciled using existing active/archive identity lookup;
  only proven non-admission permits admission retry, never a fresh duplicate key.
- Runtime shutdown and history retention are independent. Cleanup evidence and
  non-sensitive handles survive failures until teardown is verified.
- Cleanup remains authorized for recorded owned resources after user deletion or
  revocation, but that service authority cannot read history or create new runtimes.
- Expiry is a transactional read/restore predicate; copying or opening a conversation
  does not itself reset its retention anchor. Physical purge remains maintenance.
- Positive finite per-owner/global history-byte, copy-count and receipt limits are
  required before enabling this path, even with age purge disabled. Reserve growth
  and cleanup capacity before launch; reclaim superseded copies only after stopped,
  reference-safe cross-store reconciliation. Never silently evict promised latest
  history or garbage-collect unresolved cleanup handles. Completed receipts have a
  finite replay window; monotonic generation/revision preconditions reject stale
  creation requests after receipt GC without an unbounded tombstone store.
- The accepted tradeoff is explicit unavailability/recovery rather than pretending
  incomplete history, uncertain runtimes or expired content can be safely reopened.
- This is ordinary explicit macro execution, not certification for Scheduled Tasks
  Agent automation, and does not expose unfinished native chat fork APIs.

## Follow-Up

- Obtain written-spec/ADR approval before implementation planning.
- Start the approved plan with a bounded real-runtime proof: at least one exact
  configuration must demonstrate enforced restrictions, cross-process owner access,
  serialized bootstrap/capture, verified teardown and parent isolation. Zero eligible
  runtimes is not feature completion. Split broader prerequisites for separate review.
- Implement and verify the bounded lifecycle under TASK-13379.
- Carry this ADR check into the implementation plan and PR description.
