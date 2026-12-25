# RPG workspace and runtime

Open `/rpg` in the WebUI to run a campaign. Choose D&D 5e SRD, Pathfinder 2e or Fate Core. Add characters, run an encounter, share a map or link a saved character chat for optional GM assistance. Custom rules support games based on dice totals.

The API stores campaigns, sessions, append-only events, snapshots and reviewable proposals in the owner's ChaChaNotes database through `RPGRepository`. Shared sessions give guests a limited view. See [Web workspace](#web-workspace), [Shared play](#shared-play) and [Virtual tabletop](#virtual-tabletop).

## Storage Model

RPG data lives in the authenticated user's ChaChaNotes database, alongside the rest of the user's local/self-hosted data. `RPGRepository.initialized(db)` ensures the RPG tables exist before use. SQLite uses the owner’s database file. PostgreSQL uses the configured ChaCha content database. All six RPG tables enforce row-level security using the numeric ChaCha tenant ID, including for the table owner. Use a non-superuser role without BYPASSRLS that can create tables and manage their policies. Owner initialization upgrades existing tables transactionally. Shared reads use the GM’s checkout and return only the authorized party projection.

The main tables are:

- `rpg_campaigns`: campaign metadata, default rules adapter, settings, and linked rules pack references.
- `rpg_sessions`: session metadata, adapter version, authority settings, optional linked chat id, snapshot cursor, and event cursor.
- `rpg_session_events`: append-only event log with monotonically increasing `sequence_number` per session.
- `rpg_session_snapshots`: deterministic cached snapshots produced from committed events.
- `rpg_session_proposals`: reviewable event batches that are not yet committed.
- `rpg_idempotency_records`: replay records for mutating campaign, session, event, and proposal operations.

Event appends, proposal creation, and proposal application use optimistic sequence checks. Those requests provide the expected current event sequence, and stale requests fail rather than rewriting history. Campaign creation, session creation, proposal rejection, event appends, and proposal application are idempotent. Replaying the same payload returns the stored result, while reusing a key with a different payload raises `idempotency_key_conflict`.

## Continue a campaign

To carry the party and world into a new session, read the source session's
`current_snapshot_version` and send the following body to
`POST /api/v1/rpg/campaigns/{campaign_id}/sessions` with a new `Idempotency-Key` header.

```json
{"title":"At sea","adapter_key":"fate","continue_from":{"session_id":7,"expected_snapshot_version":3}}
```

Omit `continue_from` to start fresh. Both sessions must belong to the same owner
and campaign and use the same adapter version. A changed checkpoint returns 409.
The new session starts at event sequence zero. Its immutable snapshot zero stores
the current scene, party, resources, inventory, NPCs, quests, clocks, locations,
factions, open rulings, campaign memory, custom rules, the active encounter and the map. Its diagnostics identify the checkpoint. Notes, rolls,
references, proposals, chat links and permissions stay local. Rebuilds start from
this baseline and replay only the new session's events.

## Events And Snapshots

Committed session state is derived from append-only events. Supported event types include scene, actor, NPC, quest, inventory, location, faction, clock, roll, note, rule reference, ruling, encounter, accepted recap, public table message and board updates. Each event has:

- `event_type`
- `event_payload`
- `source_type`: one of `user`, `system`, `mcp`, `model`, or `import`
- adapter and schema version metadata
- a stable id field inside `event_payload` based on the event type

The reducer applies events into `RPGSnapshotState`, which contains structured session fields such as scene, actors, resources, clocks, rolls, notes, quests, NPCs, inventory, locations, factions, rules references, and unresolved rulings.

## Rules Adapters

The bundled adapter registry currently includes:

- `dnd5e_srd`: D&D 5e SRD 5.1 mechanics metadata and citations.
- `pf2e`: Pathfinder 2e Remaster mechanics metadata and citations.
- `fate`: Fate Core mechanics metadata and citations.

Adapters expose actor/check schemas and check resolution helpers. They do not bundle long-form rules prose. Built-in rules lookup is citation-first: it returns reference metadata and citation diagnostics, not copied rulebook text.

## Roll dice and resolve checks

Send a unique Idempotency-Key and the current event sequence with each command.
For example, POST to `/api/v1/rpg/sessions/7/rolls` with
`{"expected_last_event_sequence":0,"expression":"2d6+3"}`. Fate dice use
`4dF` or `4dF+2`. For a d20 check POST to `/api/v1/rpg/sessions/7/checks`
with `{"expected_last_event_sequence":1,"check_label":"Balance","modifier":2,"dc":14}`.
A Fate session takes `ladder_target` and optional `skill_bonus` instead.

A successful response contains a roll ID, result and either a committed event ID
or a proposal ID. The ID and outcome persist on retry, including for a pending
MCP proposal. Reusing a key with a different intent or using a stale sequence
for a new command returns 409. MCP tools take the same input plus `session_id`
and `idempotencyKey` and use the session's MCP authority settings.

## Rules-Pack References

Campaigns and sessions can attach user-owned rules sources by reference. Supported source types are `media_item` and `media_collection`. The RPG tables store only normalized reference metadata such as `source_type`, `source_id`, `display_name`, `enabled`, timestamps, and caller metadata. Extracted rules prose stays in the existing Media/RAG stores and is checked through the user's normal media ownership/readability rules before retrieval.

Campaign rules-pack refs act as defaults for new sessions. When a session is created without explicit active refs, the campaign refs are copied into the session. After session creation, campaign and session lists are independent and are managed through whole-list replacement.

Replacement writes require the target campaign/session `expected_version` and an idempotency key. Successful replacement increments the campaign/session version; stale versions fail instead of merging. Replaying the same idempotency key and payload returns the stored replacement result, while reusing a key with a different payload raises a conflict.

Rules lookup first returns scoped user-provided snippets from enabled attached refs, then appends bundled citation-only adapter references. Disabled refs are retained but skipped. Collections with no ready media items produce diagnostics instead of broad fallback search. `mode="answer"` runs lookup first, then asks the configured chat backend to answer only from retrieved user-provided snippets; generated answers can cite only returned snippet IDs. If no snippets are available, answer generation is skipped.

The bundled adapters remain mechanics metadata and citations. They do not ship long-form copyrighted rules text. User-provided rules content remains under the user's local/self-hosted media databases and is not copied into RPG tables.

## Authority And Proposals

Authority is source-aware:

- `user` and `system` events commit directly.
- `import` events commit only when `import_auto_commit` is enabled.
- `mcp` events commit only when `mcp_auto_commit` is enabled.
- `model` events commit only when `model_auto_commit` is enabled and the event type is allowed.

Otherwise, the service creates a pending proposal. Applying a proposal validates the proposal's session, status, and base event sequence, then commits the proposed events atomically. Rejecting a proposal marks it rejected without appending session events.

New sessions default to conservative authority settings with `model_auto_commit` and `mcp_auto_commit` disabled. Authority settings are mutable after creation: `PUT /sessions/{session_id}/authority-settings` replaces all four fields (`import_auto_commit`, `mcp_auto_commit`, `model_auto_commit`, and the `model_auto_commit_event_types` whitelist) wholesale, requires the session's `expected_version`, and validates that whitelisted event types are known. Unlisted values keep their review-required behavior; the conservative defaults still apply at session creation.

## Saved character turns

PATCH a session with `expected_version` and `linked_chat_id` to link a resumable,
owned global character conversation. Send null to unlink it. Append an action
through the existing roleplay input route. Supply `rpg_session_id` inside
`tldw_roleplay_resume_v1` on `POST /api/v1/chats/{chat_id}/complete-v2` to
include committed session data in that turn. This shares gameplay state with
the character's selected provider. Ordinary turns omit it.

For a new AI GM action, the WebUI checks server capabilities and the active
session link in parallel. Only after both checks pass does it send the query
for rules evidence and read the current chat history fence in parallel. It
waits for both before saving the input, then uses the acknowledged fence for
completion. A narration after a roll reuses the original evidence and the
saved check's fence after verifying the new session sequence.

For linked WebUI GM turns, the server keeps each distinct instruction block
once in the provider prompt and places the latest game state and one reply
example after the action. The model can reuse the unchanged beginning of the
conversation. Actions, recorded rolls, rule excerpts and replies stay in order.
Saved messages and world-book matching still use the full inputs. Other input
formats keep their original prompt layout. Cache reuse depends on the provider.

On llama.cpp, an explicit RPG turn requests `enable_thinking=false` in
`chat_template_kwargs` to avoid waiting for hidden reasoning. Support depends
on the model template. This request leaves server defaults and ordinary chat
turns unchanged. The WebUI uses the configured chat generation timeout for
`complete-v2` (120 seconds in the balanced preset). Session reads and message
writes retain the standard request timeout (10 seconds). If a GM completion
times out, the composer still checks for the matching saved reply.
The GM must include `events: []` for a conclusion without proposed changes.

To record a suggestion, send `chat_id`, `assistant_message_id`, `events` and
`expected_last_event_sequence` with an Idempotency-Key to
`POST /api/v1/rpg/sessions/{session_id}/chat/proposals`. Only saved replies
from the linked RPG turn qualify. The caller supplies structured changes.
Review the resulting pending proposal through the usual apply/reject routes.

## Context Builder

`RPGService.build_context()` creates bounded text context for inference. It combines the title, adapter or custom rules, scene, active encounter, recent table messages, accepted memory, recent notes and optional rules evidence with committed actors, quests, inventory, clocks, locations, factions, resources, NPCs and rulings. Query matches come first. Remaining records interleave by section and stable ID. Records that cannot fit are skipped whole and reported in the omission diagnostics. The context size is bounded between 1,000 and 24,000 characters, and diagnostics report truncation, returned character count, rules result count, and omitted sections.

The map is available in the snapshot. The prompt builder omits map geometry and token positions.

## REST Surface

The REST router is registered under `/api/v1/rpg`. Current endpoints:

| Method | Path | Permission | Purpose |
| --- | --- | --- | --- |
| GET | `/rules/adapters` | `rpg.rules.read` | List bundled rules adapters |
| GET | `/rules/adapters/{adapter_key}` | `rpg.rules.read` | One adapter's mechanics metadata and citations |
| POST | `/campaigns` | `rpg.campaigns.manage` | Create a campaign |
| GET | `/campaigns` | `rpg.campaigns.read` | List campaigns with optional `status` filter and pagination |
| GET | `/campaigns/{campaign_id}` | `rpg.campaigns.read` | Campaign detail with session count |
| PATCH | `/campaigns/{campaign_id}` | `rpg.campaigns.manage` | Update campaign title/description/status (CAS on `expected_version`) |
| POST | `/campaigns/{campaign_id}/sessions` | `rpg.sessions.manage` | Create a session in a campaign |
| GET | `/campaigns/{campaign_id}/sessions` | `rpg.sessions.read` | List a campaign's sessions with pending-proposal counts |
| GET | `/campaigns/{campaign_id}/rules-packs` | `rpg.campaigns.read` + `media.read` | List campaign rules-pack refs |
| PUT | `/campaigns/{campaign_id}/rules-packs` | `rpg.campaigns.manage` + `media.read` | Replace campaign rules-pack refs wholesale |
| GET | `/sessions` | `rpg.sessions.read` | Flat session list, optionally scoped by `campaign_id` |
| GET | `/sessions/{session_id}` | `rpg.sessions.read` | Session detail with authority settings and pending-proposal count |
| PATCH | `/sessions/{session_id}` | `rpg.sessions.manage` | Update session title/status (CAS on `expected_version`) |
| PUT | `/sessions/{session_id}/authority-settings` | `rpg.sessions.manage` | Replace authority settings wholesale (CAS on `expected_version`) |
| POST | `/sessions/{session_id}/chat/proposals` | `rpg.sessions.manage` + `chat.conversations.messages` | Propose events for a saved RPG reply |
| POST | `/sessions/{session_id}/rolls` | `rpg.sessions.manage` | Roll and record dice |
| POST | `/sessions/{session_id}/checks` | `rpg.sessions.manage` | Resolve a check using the session adapter |
| POST | `/sessions/{session_id}/events` | `rpg.sessions.manage` | Append events (auto-commit or proposal per authority rules) |
| GET | `/sessions/{session_id}/events` | `rpg.sessions.read` | Event log with cursor pagination (`after_sequence`) and `source_type`/`event_type` filters |
| POST | `/sessions/{session_id}/rules/lookup` | `rpg.rules.read` + `media.read` | Rules lookup over attached refs, optional answer mode |
| GET | `/sessions/{session_id}/rules-packs` | `rpg.sessions.read` + `media.read` | List session rules-pack refs |
| PUT | `/sessions/{session_id}/rules-packs` | `rpg.sessions.manage` + `media.read` | Replace session rules-pack refs wholesale |
| POST | `/sessions/{session_id}/context` | `rpg.sessions.read` + `rpg.rules.read` + `media.read` | Build bounded context for inference |
| GET | `/sessions/{session_id}/recap` | `rpg.sessions.read` | Draft a recap for an inclusive event range |
| GET | `/sessions/{session_id}/party` | `rpg.campaigns.read` + `rpg.sessions.read` | Read the roster as GM |
| POST | `/sessions/{session_id}/party` | `rpg.campaigns.manage` + `rpg.sessions.manage` | Change one grant as GM |
| GET | `/shared/{owner_id}/sessions/{session_id}` | `rpg.sessions.read` and membership | Read shared play |
| POST | `/shared/{owner_id}/sessions/{session_id}/actions` | `rpg.sessions.manage` and player grant | Post a table message |
| POST | `/shared/{owner_id}/sessions/{session_id}/moves` | `rpg.sessions.manage` and player grant | Move a visible assigned token |
| GET | `/sessions/{session_id}/snapshot` | `rpg.sessions.read` | Current snapshot state, or a historical one via `?version=` |
| POST | `/sessions/{session_id}/snapshot/rebuild` | `rpg.sessions.manage` | Rebuild the snapshot by replaying the full event log |
| GET | `/sessions/{session_id}/proposals` | `rpg.proposals.review` | List a session's proposals with optional `status` filter |
| POST | `/sessions/{session_id}/proposals/{proposal_id}/apply` | `rpg.proposals.review` | Commit a pending proposal's events |
| POST | `/sessions/{session_id}/proposals/{proposal_id}/reject` | `rpg.proposals.review` | Reject a pending proposal without committing |

Campaign/session creation, event recording, proposal review, campaign/session PATCH, authority-settings PUT, and snapshot rebuild REST calls require the `Idempotency-Key` header. Rules-pack replacement calls carry `idempotency_key` in the JSON request body because they use an optimistic whole-list replacement schema. Endpoints use RPG-specific permissions, rate limits, and token-scope guards such as `rpg.rules.read`, `rpg.campaigns.manage`, `rpg.sessions.read`, `rpg.sessions.manage`, and `rpg.proposals.review`.

REST request limits include a maximum of 20 events per event-recording request, 64 KiB per event payload after canonical JSON encoding, 500 characters for rules/context queries, 1,000 to 24,000 characters for context output, 2,000 characters for proposal review notes, and a `limit` between 1 and 100 per page for list and event-log endpoints.

## MCP Surface

The MCP module is optional and disabled by default. Enable it with `MCP_ENABLE_RPG_MODULE`.

Read tools:

- `rpg.adapters.list`
- `rpg.sessions.get`
- `rpg.campaigns.rules_packs.get`
- `rpg.sessions.rules_packs.get`
- `rpg.rules.lookup`
- `rpg.context.build`

Write-classified tools:

- `rpg.campaigns.rules_packs.replace`
- `rpg.sessions.rules_packs.replace`
- `rpg.dice.roll`
- `rpg.checks.resolve`
- `rpg.events.record`
- `rpg.proposals.apply`
- `rpg.proposals.reject`

Database-backed MCP tools require an authenticated request context with a per-user ChaCha DB path. Write tools are categorized as management operations, require idempotency through `idempotencyKey` or `idempotency_key`, and are marked for approval/governance preflight. Direct module execution validates arguments before opening the database so invalid ids, missing idempotency, bad sequence values, and out-of-bounds context/query inputs fail closed.

MCP rules-pack ref tools expose the same whole-list replacement model as REST. GET tools declare `rpg.campaigns.read` or `rpg.sessions.read` plus `media.read`; replace tools declare `rpg.campaigns.manage` or `rpg.sessions.manage` plus `media.read`. The RPG MCP module enforces those declared domain permissions from the authenticated context before opening databases. Replace calls validate `expected_version`, `refs`, and idempotency before opening databases. If enabled attached refs require dereferencing but the MCP context has no media DB path, lookup and replacement fail closed instead of treating sources as empty.

MCP write calls enforce a 256-character idempotency key limit. MCP rules/context queries share the 500-character query limit, lookup answer options support `mode`, `provider`, `model`, `temperature`, and `max_tokens`, context requests share the 1,000 to 24,000 character output bound, and proposal review notes share the 2,000-character limit.

For `rpg.rules.lookup` with `mode="answer"`, the mounted HTTP routes (`/api/v1/mcp/request`, `/api/v1/mcp/request/batch`, and `/api/v1/mcp/tools/execute`) require an authenticated principal matching the tool user. Each answer must pass the same `chat.completions` permission, bearer token scope, LLM budget, and `chat.create` rate checks as REST. The host marks only that call as authorized. A tool argument cannot grant access, and a successful call cannot authorize another item in a batch. Each answer rechecks the virtual-key budget even when middleware has admitted the HTTP request. A failed budget read blocks generation by default. Caller-specific permission and quota denials do not count as failures of the shared RPG module. Hosts without trusted generation controls deny answers before lookup or generation. Plain lookup continues to require only its normal tool and read permissions.

## Scope

Archive a campaign or session to retain history. The runtime keeps historical snapshots and event records. It has no hard-delete or compaction controls. MCP supports the operations listed above. Use the REST endpoints for campaign browsing and shared play.

## Web workspace

Open `/rpg`, create a campaign and choose its rules system. Create a new session or select **Continue in new session** to copy the displayed checkpoint. Record notes, roll dice, resolve a check or look up a rule. The journal shows pending changes separately for review. Archiving keeps the history available.

Choose **Link chat** to select an eligible saved character conversation. **Send action** sends committed state along with the player action to that chat’s configured model. **Retry turn** reuses the same message IDs if the connection drops. If you leave during a request, check the saved chat before resending. The in-page turn list lasts only while the linked session is open.

## Character sheets

In **Character sheets**, create a character or edit an actor, then save the full sheet. The workspace sends an `actor.upserted` event with a permanent `actor_id`, a display name and a `sheet`. For example, a Fate character can use this payload.

```json
{
  "actor_id": "pilot",
  "name": "Mira",
  "sheet": {
    "system": "fate",
    "attributes": {"Notice": 3, "Sail": 2},
    "level": 1,
    "resources": {"fate_points": {"current": 2, "maximum": 3}},
    "abilities": ["Read the tide"]
  }
}
```

| System | Attributes | Advancement | Required pool |
|---|---|---|---|
| D&D 5e SRD | str, dex, con, int, wis, cha scores from 1 to 30 | Level 1–20 | hp |
| Pathfinder 2e | The same six modifiers from −5 to 10 | Level 1–20 | hp |
| Fate Core | Named skills from −4 to 12 | Milestones 0–1000 in the level field | fate_points |

Use whole numbers. Current resources must fall between zero and the maximum. Up to 20 pools, 50 named skills and 50 abilities are supported. Keep each name under 81 characters. A new sheet replaces the previous sheet for that actor. Ordinary actor updates can omit the sheet. Check the event cursor before editing. Resource spending and advancement are explicit edits and appear in session history.

For a check send `actor_id` and `attribute` together with the label, expected sequence and target. For example, use `{"actor_id":"pilot","attribute":"Sail","check_label":"Cross the sound","ladder_target":2,"expected_last_event_sequence":1}` on the session's checks route. The server derives the modifier from the saved attribute and rejects dice or bonus overrides. D&D uses the ability score modifier. Pathfinder and Fate use the stored rating directly. Proficiency, feats and passive effects remain manual.

## AI GM turns

Choose the GM option in a linked character chat. This shares your action, committed game context, and relevant rule references with the saved character’s configured model. The instructions and any selected evidence are part of the saved conversation. Built-in rules can be citations only. The GM panel accepts a complete JSON object, either bare or in one Markdown JSON block. Surrounding prose, multiple blocks and invalid suggestions remain in the chat and cannot change the session.

A GM may request one check. **Roll check** records it and requests narration using the result. Use **Queue for review** for suggested changes, then inspect and apply or reject them under **Pending changes**. Dismissing a suggestion or rejecting a proposal leaves the recorded dice and chat transcript in place. A retry after a dropped response reuses the original operation while this session stays open.

## Encounters

Choose up to 100 actors, set their order, and select **Start encounter**. New encounters start with the first participant in round one. **Next turn** skips unavailable participants. Taking the current actor out advances immediately. At least one participant must remain available. A condition lasting one round expires at the next round boundary. Applying the same condition again refreshes its duration. Spending a resource debits that actor’s sheet and has no automatic effect on availability.

Clients use the normal events endpoint. Each command requires the same `encounter_id` throughout play.

| Event | Additional payload fields |
|---|---|
| encounter.started | order (list of distinct actor IDs) |
| encounter.advanced | None |
| encounter.availability | actor_id and available (boolean) |
| encounter.condition | actor_id, name and rounds (1–100) |
| encounter.spend | actor_id, resource and amount (positive integer) |
| encounter.ended | None |

Only active encounters carry over to a new session. The current actor, remaining conditions and turn order are included in the bounded session context when they fit.

## Campaign recaps

In **Campaign memory**, choose a range of up to 100 committed events. Generate a local draft, edit it and accept it. Drafts are deterministic extracts. They require no model credentials and do not spend tokens. Refresh a stale draft before accepting it. Replacing a range updates the memory entry and retains both versions in history.

The read-only route `GET /api/v1/rpg/sessions/{id}/recap?start=1&end=10` returns an inclusive range, source session, text, and base event sequence. Accept the reviewed text with a `recap.accepted` event using the returned sequence, a new `recap_id` and the same source and range. The most recent four accepted ranges, each at most 2,400 characters, travel with the campaign checkpoint. Ordinary notes and unreviewed suggestions stay behind.

## Custom systems

Use **Custom rules** on a campaign to define a named version for future sessions. Each character has 1–12 named attributes (−20 to 20), a level, abilities and a points pool. A check rolls the chosen dice, adds the selected attribute or manual modifier and compares the result to the target using the configured direction. This is a declarative subset for games based on totals. Scripts, arbitrary formulas and automatic feat effects are outside its scope.

For API clients, PATCH the campaign with the expected version and a definition such as `{"expected_version":1,"custom_rules":{"name":"Tidekeepers","version":1,"dice":"2d6","attributes":["Wind","Water"],"comparison":"at_least"}}`. Dice are limited to 1–20 dice of 2–100 sides. Custom targets run from 0 to 2,100 to allow for a full pool and bonus. Built-in d20 targets remain 0–100. Use `at_most` to succeed on a low result. Use a new version to change a rule. Previously selected versions remain immutable and may be reselected using the same definition. Sending null selects the base game again. Session snapshots pin the selected rules, including across continuations and rebuilds. Custom games can use attached rule sources. Built-in references are omitted.

## Shared play

In multi-user mode, the session owner is the GM. Open **Manage party**, enter another existing local account's numeric ID, and invite a spectator or assign one or more actors to a player. Give them the displayed owner/session code separately. No invitation message is sent. Each new session needs its own grants. Guests enter the code in the RPG workspace. They also need the server permission `rpg.sessions.read` to view and `rpg.sessions.manage` to act. Active views check for changes about every five seconds while the tab is in front. Revocation or archiving blocks further access. Polling stops displaying a revoked view once the next access check fails.

The GM's chat, sheets, raw journal, internal events, pending changes, rules, recaps and model context stay private. A guest sees up to 50 public table messages, names of assigned characters and public speakers, the round, the shared map and the current actor when publicly identified or assigned. The map hides private tokens. Hiding a token does not erase public messages or revoke a character assignment. Public messages include the sender's actor ID, so choose IDs suitable for sharing. Players can speak as an assigned actor. Spectators cannot write. The shared view exposes the event cursor so clients can detect changes. The owner may use the separate public message control to address the party.

Use GET/POST on `/api/v1/rpg/sessions/{id}/party` to read or modify membership. Guests read `/api/v1/rpg/shared/{owner_id}/sessions/{id}` and post to its `/actions` child. Writes require an idempotency key and current version or event sequence. The server rechecks membership before retries and isolates each participant's operation keys.

## Virtual tabletop

1. Open a session with at least one character. Choose **Create map**, enter a name and set the grid size. Each dimension can be 3–20 squares.
2. Pick **Grass**, **Water**, **Mountain** or **Wall** and paint cells. Use **Place token** to select a character, then click a square or use the arrow keys and Enter. A map supports up to 50 tokens and one token per character. Multiple characters can share a square.
3. Mark private tokens hidden before choosing **Save map**. Everyone invited can see the map name, terrain and visible token IDs, labels and coordinates. The GM can edit terrain or move any token. A player can move a visible assigned token. During an encounter the player must also have the current turn.
4. Select a token and its destination to move. Terrain is visual. The group adjudicates distance, obstacles and line of sight. A continued session inherits the saved map. Invite players again for the new session.

The owner records `board.set` and `board.moved` through the events endpoint. A board has `board_id`, `name`, `width`, `height`, a `terrain` string per row and `tokens` with `actor_id`, `label`, `x`, `y` and `hidden`. Use `.`, `~`, `^` and `#` for grass, water, mountain and wall. The top-left square A1 is (0, 0). For example, a player's move to C2 uses the shared moves endpoint with an `Idempotency-Key` and the following body.

```json
{"board_id":"harbor","actor_id":"pilot","x":2,"y":1,"expected_last_event_sequence":14}
```

**Refresh table** and **Refresh workspace** let an active session poll finish,
then request a fresh view. Leaving the table or switching modes can cancel
reads for the view that closed.

When a player moves immediately after sending a public action, the workspace waits for the action receipt and uses its confirmed `sequence_number` if the shared view is still behind. If the post fails or the player leaves before confirmation, the queued move is discarded. Another writer can still advance the session. Refresh after a conflict and review the updated board before moving again. On a lost response, retry with the same key and body.
