# ADR-121: Workspace tool profiles narrow live tool admission

**Status:** Accepted
**Date:** 2026-12-01
**Backfilled from:** not backfilled
**Decision owner:** Human requester, accepted 2026-12-15 (architecture only)
**Related task:** TASK-13246
**Related spec/plan:** `Docs/Design/2026-12-01-workspace-tool-profile-binding.md`

## Decision

For server-mediated tool calls in an owned native Workspace chat, use a server-owned MCP Hub profile reference on the current Workspace as a live narrowing constraint, independent of the conversation's saved Persona and startup receipt.

### Authority and freshness

Only the authenticated personal Workspace owner with settings-write authority may bind, replace or explicitly clear. Require an expected Workspace version, and for selection require a reviewed server-issued Hub user profile ID, current revision and use permission for that owner. Listing, use and assignment are distinct. Never import local IDs, grants or approvals. Check ownership again on conditional write. Store the reference and eligibility generation independently of assistant defaults. The Hub read and Workspace write are not atomic: an intervening eligibility change makes the binding unusable, not unbound.

Recheck authenticated conversation ownership, incarnation, scope epoch, Workspace membership and binding revision even for a turn that began unbound. A move and return or bind and clear breaks continuity. Disable, delete or change of owner or scope permanently invalidates the old eligibility generation. Ordinary edits are live and can relax only the optional restriction. A fresh turn after a transient failure still needs current authority.

The continuity checks above also cover initially unbound turns. Stable unbound and global chat retain baseline behavior. For bound, owned, persisted native chat only, start with explicitly reviewed read-only server MCP handlers and their subcalls. Apply current platform, tenant, resource, Hub and Persona policy; intersect allowlists, honor every deny and mandatory confirmation, and reserve against the tightest applicable caps before each invocation. A private conversation disable can only subtract tools for that turn. Preview grants nothing and consumes nothing. Refuse unsupported delegation, client handoff and missing confirmation in both streaming and non-streaming paths. A later one-use approval must match actor, scope, binding, policy and definition revisions, tool, arguments and expiry.

### Recovery boundary

Require offline replacement with externally enforced exclusion. No captured preference, frozen turn, approval or queued authorization may survive recovery as authority. A snapshot can replay every in-database revision, including a prior reset or an eligible profile before revocation. Before readmission, reconcile restored restrictions against trusted evidence outside the rollback set, then require fresh admission. Unknown history blocks release. Online recovery or resumable authority needs a separate design with a non-reused generation outside all restored stores.

This is an admission requirement, not a restore mechanism. Keep managed refusal for protected state. A separate recovery decision and deployment evidence are required before registration. [ADR-079](079-explicit-postgresql-database-recovery-scope.md) defines the proposed whole-database scope, not permission to restore.

## Context

Chatbook lets a workspace carry a named tool profile across chats. Its local profile names and grants do not confer server authority. Server Chat already checks owned conversation scope, while MCP Hub manages permission profiles and may merge grants additively for its own assignments. A profile selected in Workspace settings must not grant authority beyond the caller's existing policies. Clearing a Persona, opting out of a default, or reopening a prior conversation must not remove a Workspace tool restriction.

## Alternatives considered

| Option | Why rejected |
| --- | --- |
| Import local IDs/grants or add a regular Hub assignment | Local authority cannot transfer to the server. Regular grant composition can broaden permissions. |
| Store the tool profile snapshot on the conversation or startup receipt | A stale snapshot could survive revocation or a Workspace move. Startup receipts replay identity, not action authority. |
| Put the only reference inside nullable assistant defaults | Clearing assistant defaults would silently discard an independent tool restriction. |
| Trust a clean session list, a database lock or matching revisions after restore | Detached turns can outlive a connection, controllers can restart workers, and restored rows can repeat old revisions. |

## Consequences

- Resolve the current Workspace binding and Hub policy before dispatch. Existing authorization and explicit denies remain hard ceilings. Refuse a running turn when its scope or binding changes. Live confirmation and caps can further restrict a call.
- The owner consents to a live profile within the existing ceiling. Disable, ownership/scope change, and deletion invalidate the binding until an authorized owner rebinds or clears. Changing the Persona cannot clear it. A temporary read failure refuses the call.
- Keep binding disabled until participating dispatch paths enforce the restriction or refuse the call. Bound chat must not hand unsupported tool calls to the client. Independent standalone and local calls are outside this boundary.
- Revalidation adds a live policy dependency to bound dispatch. It cannot roll back an already admitted call.

## Follow-up

Apply the production recovery requirements in `Docs/Design/2026-12-10-conversation-tool-preference-reader.md` under TASK-13246. Acceptance does not enable schema registration, preview routing, binding writes or dispatch. Review each separately. Retain the receipt boundary in [ADR-057](057-workspace-chat-strict-startup-receipts.md) and the owned Live review boundaries in [ADR-045](045-persona-live-pending-plan-handoff.md) and [ADR-046](046-persona-live-conversation-and-voice-runtime.md).
