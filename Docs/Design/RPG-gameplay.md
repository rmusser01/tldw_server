# RPG gameplay and continuity

A campaign keeps party and world state between sessions. The delivery order is the twelve linked RPG tasks, beginning at TASK-16517. A GM can select an exact committed checkpoint, continue in a new session, consult the current state while talking to a saved character, then check an action and decide which changes become history.

## Continuation

Add an optional `continue_from` object to session creation. It contains a positive `session_id` and nonnegative `expected_snapshot_version`. Check the source in the creation transaction, after checking for a retry. It must belong to this user and campaign and use the same rules adapter and version. A different campaign is indistinguishable from a missing session. A stale checkpoint or incompatible system returns 409. Omission preserves the old empty session and request hash.

Copy the current scene, actors, resources, clocks, quests, NPCs, inventory, locations, factions, unresolved rulings, accepted narrative memory, the active encounter, pinned custom rules and the board into version zero. Leave the previous session’s notes, dice, references, recap, pending proposals, chat and authority settings behind. Current campaign rule sources still apply. Session events start at sequence one. Version zero is immutable and includes the source ID and version in its diagnostics. Rebuilds reduce the new session's event log from that baseline with no further reads from the original. The cost is one extra copy of the durable state per continuation.

## Chat and gameplay

A saved roleplay chat is an explicit, owner-checked binding. Only a deliberate RPG turn may pass the linked session to a model. Keep ordinary roleplay requests unchanged. Treat user-supplied world data as context, account for it in the existing prompt budget, and separate model proposals from user-authored events. No generated prose grants permission to commit a change.

Prefer relevant entities in a bounded context. Expose the existing dice and check resolvers to REST clients and MCP tools with a stored result on retries. The WebUI shows the selected campaign, character and session.

ADR check — ADR required: yes. [ADR-345](../ADR/345-rpg-session-continuation.md) proposes the durable replay boundary. [ADR-069](../ADR/069-frontend-api-contract-package.md) governs API artifacts.

ADR check — ADR required: yes. Docs/ADR/346-rpg-roleplay-link.md defines explicit consent and receipt ownership for linked turns.

## Workspace

The /rpg WebUI route uses the existing authenticated layout. A player can start with a campaign and a rules system, create a session or continue from an explicit checkpoint, and use the journal, dice and rule references while playing. The session metadata selects the exact snapshot to display. The workspace discards local drafts and query state on an account change. An unconfirmed write retains its key for retry. An unconfirmed character turn retains the original message IDs and append receipt until dismissed or the player leaves the session. The linked character chat owns the transcript.

The sheet editor stores a complete sheet in an actor event. Current and maximum resource values travel with the actor. Checks refer to a stable actor ID and a named field in the current snapshot. The server computes its bonus, records the source and retains the usual optimistic and idempotency checks. Generic actors without sheets remain valid.

## AI GM

Opting into the GM mode uses the existing roleplay model, admission, history and response receipts. Lookup retrieves citations and any available excerpts before a turn. A model can request one check before presenting the outcome. A player must explicitly roll. A recorded result goes into a second saved turn, while unconfirmed writes retain the original request IDs. The browser parses a small set of structured suggestions. Unrecognized or mixed commands fail closed. A proposed event batch references the saved reply and observed event sequence. The session owner can dismiss the draft, queue it for review, or reject it in the journal. The transcript can contain rejected suggestions, so committed state takes precedence.

## Encounters

Use the session event log for encounter transitions. One encounter may be active. Its state has a stable encounter ID, ordered actor IDs, the current actor, the round, unavailable actors and timed conditions. Require an existing actor for each participant and at least one available actor while the encounter runs. Availability is explicit. Reaching zero in an arbitrary game resource cannot imply removal from play across every rules system. Conditions expire on round boundaries. Spending a resource changes the sheet in the same event. Continue the active encounter with the party. Retry checks precede state-dependent reduction, so a repeated start or spend returns the original receipt without spending resources again.

ADR check — the existing ADR-345 immutable baseline, ADR-346 chat binding and ADR-325 frontend checks cover these changes. No new database or provider policy is introduced.

## Narrative memory

An authenticated user may draft a deterministic summary of up to 100 committed events. Exclude recap events from subsequent drafts. Only acceptance by a user creates a new memory entry. The event cursor protects against edits after generation. Maintain the latest four accepted ranges in the snapshot, replacing older entries for an identical source and range. This is part of the durable projection under ADR-345. No new architecture decision is required.

## Custom systems

Campaign settings retain up to 100 named immutable definitions. A new session copies the selected rule into version zero. Continuing copies the original version even when the campaign now selects another system. Declarative data controls one dice pool, named bonuses and comparison direction. No code loading is involved. Existing ADR-345 governs immutable starting state and ADR-069 governs the API contract.

## Shared campaigns

The GM invites an existing account into one session at a time and assigns its character IDs. Spectators can only read. A player posts a public action as an assigned character. The GM can privately record information and separately address the table. Concurrent requests carry the current event sequence. A replay retains the same player identity and operation key. A revoked player loses both read and write access. Use a dedicated projection of shared play for guests. ADR required and proposed in [ADR-347](../ADR/347-rpg-explicit-party-projection.md).

## Virtual tabletop

An owner publishes a bounded terrain grid with actor tokens in a `board.set` event. Players can move a visible, assigned token on their turn. Check membership under the same lock as a public message and require the observed session sequence. A `board.moved` event records the new coordinates. Replay validates the geometry and actor references without consulting mutable membership. Private tokens stay in the GM snapshot. Public labels and recent table speakers identify shared turns without exposing other character fields. An active tab polls every five seconds and reuses the session snapshot version. Pending map edits detect conflicting board changes.

ADR-345 governs the continued board and ADR-347 governs player admission and visibility. No additional storage or ownership decision is required.
