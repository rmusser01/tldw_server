# ADR-160 — Owned named workspaces in personal sync

Accepted December 11, 2026 for TASK-12464.16. Chatbook's corresponding decision is ADR-382. [Research workspace ownership](https://github.com/rmusser01/tldw_server/blob/dev/Docs/Design/Research_Workspace_Shared_Workspace_Model_Contract_2026_05.md)

The owner can enroll named workspaces in the personal home dataset. This includes an owner's workspaces shared with other people. Writes target the original workspace so authorized collaborators see the owner's current changes through the server's existing sharing surface. Recipient handles, invitations, grants and independent clones keep their existing owners. Each request uses the authenticated owner's product database. The workspace-scoped M3 dataset continues to enforce its own membership rules.

Each native library assigns a durable random portable UUID to an eligible workspace and retains a one-to-one map to its native row. A receiver creates a fresh native identity or uses its previously recorded mapping. Chatbook allocates IDs such as `workspace-local-1` independently on every device. A matching name or native ID gives no authority to adopt a row. A name already used by another active workspace can be held for a rename in its owning library. The synthetic Default workspace, incoming shares, incomplete clones and deleted native workspaces are outside the export scan. Restored copies with diverged history and concurrent edits require review.

The first capability, `owned_workspaces_v1`, exchanges the display name, description and reversible archive state. An empty description represents an unset native description. A passive arrival never activates the workspace, provisions an assistant, changes a share, or binds folders, Git, SSH or tools. Archive and restore retain memberships, and a Chatbook archive of its active workspace returns focus to Default through the native lifecycle. Native server deletion and the cascading effects it can have on conversations and sharing remain independent explicit operations. An absent acknowledged workspace needs a visible hold. Sync may never re-create a server-deleted workspace automatically.

Settings asks separately for each installation. Use the authenticated, per-product conditional exchange established for the other personal libraries. Persist a change and its receipt in the native owner's transaction. Retries replay a staged mutation, first link reads both populated owners, and a stale review must re-read both heads. Only advertise capability on supported native backends. Scope exposes no names or descriptions before enrollment.

## Research content

Local Research and Settings use the same native registry. Source rows need their own portable association identity and an admitted Media target that translates between libraries. Server source order is authored, and selection must distinguish implicit all from an explicit empty set. Chatbook Quick Notes are canonical Notes plus memberships. The server's workspace notes have independent integer IDs and authored fields. Preserve both meanings through explicit typed relations before claiming two-way support. Workspace-scoped Chat conversations also need their own enrollment and target checks. A named workspace record alone carries none of these children. Private Research drafts, local overlays, execution grants and path bindings follow their existing device-local authority.

### Source membership and selection

The separately selected `research_workspace_sources_v1` record belongs to the acknowledged portable workspace. Its ordered entries each carry an association UUID and a Media UUID. An implicit selection travels as null. An explicit selection lists association UUIDs in source order and can be empty. Neither installation can resolve a reference through its native integer ID, a title, or a file path. An unavailable target, duplicate Media association or unsupported native retrieval scope holds the whole list so an incomplete scan cannot detach sources. A conditional write and its receipt commit with the owning workspace records. Unlinking retires the association and preserves the Media item. The owner edits the original shared workspace under its existing permissions.

## Research Quick Notes

The personal Notes owner carries the canonical title, Markdown body, Note identity, Trash state and permanent deletion history. The workspace owner exchanges explicit links to those Notes and their portable tags and provenance. A Note can belong to several owned workspaces. Removing its entry in one server workspace removes that membership. It preserves the library Note and each other membership. Confirmed permanent deletion still follows the existing cross-device Notes ledger.

Chatbook addresses a Note through its acknowledged Notes replica mapping. The home keeps its existing integer workspace-note identities and explicitly binds them to canonical Notes. It must preserve existing authored rows and their versions. A browser save can attach a canonical Note through the workspace the user selected. Historical name tags, content, and native IDs that happen to match provide no authority to merge notes or assign a collaborator's workspace. Private drafts and recovery proofs stay in their original stores.

The device must enroll both personal Notes and owned workspaces on the same account before selecting Quick Notes. An unresolved member, conflicting metadata, unproven provenance, or missing deletion authority holds the affected exchange. New identities and conditional receipts survive retry and restart. A missing projection of a permanently deleted Note cannot republish its former body.

## Research workspace Chat

TASK-1602.16.3 and TASK-12464.16.3 apply the owned workspace contract to separately enrolled `research_workspace_chat_v1` histories. A conditional revision covers one native text conversation and its message graph. This lets independent conversations first link in the same workspace. The original Chat IDs identify messages across devices. A deterministic conversation UUID addresses the exchange. Matching IDs alone never authorize adoption. Verify the original owner, enrolled workspace mapping, conversation and message before using a Quick Note reference. A missing, unacknowledged or deleted target holds that relationship.

The native Chat owner commits its change with its receipt. Local membership is a repairable projection. Hold unfinished turns, open Undo windows and unsupported message sidecars. Preserve native assistant startup and device authority locally. Keep global Chat, recipient conversations and private drafts outside this selection. Soft deletes carry no deleted text. Concurrent or restored histories require review.

### Research Chat details

TASK-1602.16.4 and TASK-12464.16.4 add a separate device consent, `research_workspace_chat_details_v2`, under workspace Chat. Keep one conditional history per conversation. Unchanged text retains its original revision format. Older or text-only devices must hold a rich conversation without replacing its history. Deleted messages carry no sidecar data. Message references continue to require an acknowledged live target.

Use the Chat file descriptor format scoped to the portable workspace, conversation, message and ordered slot. Transfer bounded chunks only under authenticated device and workspace authority. Verify original sizes and digests before applying the conversation. Staging is temporary and conveys no read access to other histories. Commit native files and recorded message details with the conversation receipt. Preserve ordered completed tool calls and results as passive history. Never export provider reasoning, checkpoints, credentials for replay, execution authority or local trajectory records. Keep historical citation snapshots separate from trusted local traces and translate source identities through acknowledged workspace associations. Unsupported or unresolved details hold the conversation. The richer opt-in covers potentially sensitive file contents, tool arguments, results and cited excerpts, including in an owned shared workspace.

Global Chat enrollment does not authorize workspace file transfer. A separate disjoint conversation history would let a text-only edit discard attachments and references. Inline file bodies would defeat bounded metadata scans and retryable transfer.

## Research Studio artifacts

TASK-12464.16.5 and TASK-1602.16.5 extend the owned workspace contract to the native Studio artifact collection. Study publication remains separate under [ADR-150](150-research-workspace-study-publication.md).

The separate device selection `research_workspace_studio_v1` carries a completed Studio output in an acknowledged owned workspace, including a workspace shared by its owner. Each saved item gets a portable UUID. Matching names, titles, local IDs or payloads convey no right to overwrite an existing row. Native writes and conditional receipts commit together. Concurrent changes and diverging restored histories require review. Removing an output hides it in Studio and emits a content-free tombstone for enrolled replicas. It never deletes the source, a separately published Study record or another workspace.

Carry rendered text and structured study items together. Translate references through the acknowledged workspace source association and Media UUID. Unavailable references, unsupported payloads, drafts still being generated and incomplete records cannot replace a saved revision. Keep native version journals, review authority, credentials, generation settings, sharing rules, specialist IDs and export handles at their owner. Receipt of a document never generates a new answer, runs code or enrolls a learner.
