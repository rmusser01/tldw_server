# RPG gameplay and continuity

The user wants a text adventure that remembers a party between sessions. The delivery order is the twelve linked RPG tasks, beginning at TASK-16461. A GM can select an exact committed checkpoint, continue in a new session, consult the current state while talking to a saved character, then check an action and decide which changes become history.

## Continuation

Add an optional `continue_from` object to session creation. It contains a positive `session_id` and nonnegative `expected_snapshot_version`. Check the source in the creation transaction, after checking for a retry. It must belong to this user and campaign and use the same rules adapter and version. A different campaign is indistinguishable from a missing session. A stale checkpoint or incompatible system returns 409. Omission preserves the old empty session and request hash.

Copy the current scene, actors, resources, clocks, quests, NPCs, inventory, locations, factions and unresolved rulings into version zero. Leave the previous session’s notes, dice, references, recap, pending proposals, chat and authority settings behind. Current campaign rule sources still apply. Session events start at sequence one. Version zero is immutable and includes the source ID and version in its diagnostics. Rebuilds reduce the new session's event log from that baseline with no further reads from the original. The cost is one extra copy of the durable state per continuation.

## Chat and gameplay

A saved roleplay chat is an explicit, owner-checked binding. Only a deliberate RPG turn may pass the linked session to a model. Keep ordinary roleplay requests unchanged. Treat user-supplied world data as context, account for it in the existing prompt budget, and separate model proposals from user-authored events. No generated prose grants permission to commit a change.

Prefer relevant entities in a bounded context. Expose the existing dice and check resolvers to REST clients and MCP tools with a stored result on retries. The initial WebUI must make the selected campaign, character and session visible. Later work can build on this contract in the order recorded in Backlog.

ADR check — ADR required: yes. [ADR-333](../ADR/333-rpg-session-continuation.md) proposes the durable replay boundary. [ADR-069](../ADR/069-frontend-api-contract-package.md) governs API artifacts.

ADR check — ADR required: yes. Docs/ADR/334-rpg-roleplay-link.md defines explicit consent and receipt ownership for linked turns.
