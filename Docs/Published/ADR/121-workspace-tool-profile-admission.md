# ADR-121: Workspace tool profiles narrow live tool admission

**Status:** Proposed
**Date:** 2026-12-01
**Backfilled from:** not backfilled
**Decision owner:** Pending requester review
**Related task:** TASK-13246
**Related spec/plan:** `Docs/Design/2026-12-01-workspace-tool-profile-binding.md`

## Decision

For server-mediated tool calls in an owned native Workspace chat, use a server-owned MCP Hub profile reference on the current Workspace as a live narrowing constraint, independent of the conversation's saved Persona and startup receipt.

## Context

Chatbook lets a workspace carry a named tool profile across chats. Its local profile names and grants do not confer server authority. Server Chat already checks owned conversation scope, while MCP Hub manages permission profiles and may merge grants additively for its own assignments. A profile selected in Workspace settings must not grant authority beyond the caller's existing policies. Clearing a Persona, opting out of a default, or reopening a prior conversation must not remove a Workspace tool restriction.

## Alternatives considered

| Option | Why rejected |
| --- | --- |
| Import local IDs/grants or add a regular Hub assignment | Local authority cannot transfer to the server. Regular grant composition can broaden permissions. |
| Store the tool profile snapshot on the conversation or startup receipt | A stale snapshot could survive revocation or a Workspace move. Startup receipts replay identity, not action authority. |
| Put the only reference inside nullable assistant defaults | Clearing assistant defaults would silently discard an independent tool restriction. |

## Consequences

- Resolve the current Workspace binding and Hub policy before dispatch. Existing authorization and explicit denies remain hard ceilings. Refuse a running turn when its scope or binding changes. Live confirmation and caps can further restrict a call.
- The owner consents to a live profile within the existing ceiling. Disable, ownership/scope change, and deletion invalidate the binding until an authorized owner rebinds or clears. Changing the Persona cannot clear it. A temporary read failure refuses the call.
- Keep binding disabled until participating dispatch paths enforce the restriction or refuse the call. Bound chat must not hand unsupported tool calls to the client. Independent standalone and local calls are outside this boundary.
- Revalidation adds a live policy dependency to bound dispatch. It cannot roll back an already admitted call.

## Follow-up

Review the activation and migration plan under TASK-13246. Retain the receipt boundary in [ADR-057](057-workspace-chat-strict-startup-receipts.md) and the owned Live review boundaries in [ADR-045](045-persona-live-pending-plan-handoff.md) and [ADR-046](046-persona-live-conversation-and-voice-runtime.md).
