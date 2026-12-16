# RPG WebUI live playthrough

December 16, 2026 · `codex/rpg-webui-modes` · `af532c6decd`

| Backlog | Mode | Browser result |
| --- | --- | --- |
| TASK-16495 | Play Solo | Partial. The saved chat, player input, roll and reload passed. Live completion was blocked. |
| TASK-16496 | Host a Game | Passed. The DM assigned both characters, posted the human-authored opening and kept the private note and hidden token. |
| TASK-16497 | Join a Game | Passed. Each player posted, moved immediately and saw the same shared state after rejoining. |

## Test conditions

- Next.js served the integrated `/rpg` route. Playwright drove Chromium against the live multi-user FastAPI server. No routes, replies or database calls were mocked. The application retained its default request timeout and PostgreSQL pool settings.
- The standard PostgreSQL fixtures provisioned separate temporary auth and content databases. The content role had neither superuser nor row-level security bypass. An independent process reopened the same content database with the application's PostgreSQL backend and rechecked the saved state.
- Three registered, non-admin accounts signed in separately. The owner played Solo in one campaign and hosted another. Two isolated player profiles joined the latter. The user wrote the DM opening. Browser automation entered it verbatim and operated all three accounts, including both player replies. This was a human-directed session with scripted input.
- Setup used the RPG API for the campaigns, sessions, initial actors, scenes and board. The application character conversation factory saved the solo GM chat. Invitations, linking, narration, player actions, moves, the private journal and dice used the WebUI.
- Fresh accounts lacked permission to create campaigns. The fixture granted RPG read and session management permissions, plus campaign management, proposal review, rules source access and linked-chat permissions for the owner. In-game invitations and actor assignments were still required.
- On the fresh content database the first campaign create and both initial player campaign reads returned HTTP 503 after about 30 seconds. The server watchdog captured PostgreSQL schema migration 58 to 59 during owner initialization. After the schema had initialized, creating both campaigns and reading both empty player lists succeeded without increasing timeouts. Cold initialization remains a separate operational finding.

## Host and Join

The owner opened **Host a Game** in *Greywake Harbor*, used **Manage party** to give one character to each player, and saved a private journal entry about a brass key. The map contained a hidden Keeper at C4. The DM published the following message in table chat.

> At Greywake Harbor, two lanterns flash from an empty ship. Mira, investigate the pier. Rowan, check the lighthouse.

Both players entered the displayed join code in **Join a Game**. Each **Act as** dropdown contained only that player's character. Each selected their own token, posted the action and immediately chose its destination.

| Sequence | Actor | Saved event | HTTP result |
| --- | --- | --- | --- |
| 1–5 | DM | Three actors, scene and board | 200 |
| 6 | DM | Private note | 200 |
| 7 | DM | Public opening | 200 |
| 8 | Mira | Checked the pier for wet footprints | 200 in 572 ms |
| 9 | Mira | A2 to B2 | 200 in 657 ms |
| 10 | Rowan | Climbed the lighthouse steps to look for a second signal | 200 in 896 ms |
| 11 | Rowan | E3 to F3 | 200 in 815 ms |

The timings are server access-log durations for the four writes. All three views showed the opening and both replies once each. Nine player responses sampled during live play excluded the DM note and hidden token. The DM retained both. Fresh profiles and subsequent reloads reproduced all three messages, assignments and positions. Both players explicitly rejoined with the code. A separate application process read the same sequence and confirmed both player views contained exactly two visible tokens.

## Solo

In *The Forgotten Coast*, the owner linked the saved **Harbor Guide** conversation in the WebUI and kept **AI GM** enabled. The action asked what the salt lantern revealed in the fog. Rules lookup returned 200 and the roleplay input was stored with 201.

The llama.cpp service at `http://0.0.0.0:9931` reported `RVN-Q8_0-multilingual-mtp.gguf`. The WebUI's completion request returned 500. A separate provider call using the same configuration reproduced `ChatConfigurationError` because the outbound policy rejects unspecified addresses. The local listener was bound to all IPv4 interfaces on port 9931. The policy remained in effect.

The Solo dice control recorded a Fate roll of +1 from +1, +1, 0 and −1. The linked chat and roll reappeared when the session was reopened.

A separate PostgreSQL read found the initial greeting and player input, with no new assistant message. The chat was still eligible to resume. The requested address is blocked for model inference by ADR-030. No substitute provider was used.

## Decision and scope

No new ADR is required. This run tested the existing contracts in [ADR-030](../../../ADR/030-configured-local-llm-egress-policy.md), [ADR-337](../../../ADR/337-rpg-roleplay-link.md) and [ADR-338](../../../ADR/338-rpg-explicit-party-projection.md). Only evidence and Backlog records changed in the repository. Disposable browser profiles, credentials, server logs and test data are excluded.
