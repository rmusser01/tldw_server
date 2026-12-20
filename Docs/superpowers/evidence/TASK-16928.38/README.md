# TASK-16928.38 — The Watchword of Lantern Quay

On 2026-12-20, Chromium 159 ran the [adventure tools](../../../Design/RPG_Adventure_Tools.md) with two non-admin accounts in separate browser contexts. The GM used Fantasy Quick Play, Fate and a new private character chat. The second account joined as a player. Playwright drove the UI. Direct API calls prepared the Media source and party grants, checked visibility and repeated a combat receipt. A separate RPG service read the stored result.

## Environment

The PostgreSQL fixtures created distinct authentication and content databases. The content connection used the restricted role. The independent read confirmed a pool size of 20 and maximum overflow of 40. The [browser defaults](../../../../apps/packages/ui/src/utils/request-timeout.ts) allowed 10 seconds for ordinary requests and 120 seconds for a saved GM turn. Neither profile had a timeout override.

Port 9931 was idle at setup. The installed llama.cpp server ran the existing `RVN-Q8_0-multilingual-mtp.gguf` with draft MTP on loopback. The server used real model responses and the normal multi-user application path. The test accounts had scoped permissions for the features they exercised. The final run used compiled development routes and a warm model. It measures gameplay after startup.

## Reproduction and observations

1. Ingest a short text via Media. Preview its scene, map, NPC, encounter, treasure and objective on lines 1, 3, 5, 7, 9 and 11. Publish stays disabled before review. Choose table, table, players, hidden, private and table respectively. The saved edition contained six sections. Only the scene, map, NPC and objective reached the player, without Media identifiers.
2. Create a three-by-three region. Mark Starling Pier as shareable after exploration. Travel east across hills and plain. The cost was three. The player saw one cell before travel and the explored first row and pier annotation afterwards. Six other cells stayed unknown.
3. Ask the linked GM for the lantern watchword and the destination. The saved reply named **MARIGOLD** and **Starling Pier**. The GM context and reply excluded the player-only whistle, hidden trap and private treasure. The second browser found the whistle by searching known passages and could see the newly explored waypoint.
4. Create the Reef Warden, place both tokens on a separate four-by-three board and give the Warden initiative. A strike rolled 4 against 2. Nera Vale lost one Fate point. Reposting the identical request with the same idempotency key returned the same receipt and left the whole snapshot unchanged. Moving south to A2 advanced combat to round two.
5. Record version 10 at event 16, then disclose the encounter. The player could now see the trap. Branch from version 10 and reload. The branch retained the hidden encounter, travel, roll and combat state. The source remained at version 11 with 17 events, a resumable two-message chat and no pending proposals. The branch started at version and cursor zero with no events, grants or chat binding. The service compared the complete branch snapshot against the checkpoint continuation with its original rolls and verified both chat references in private provenance.
6. Check access through the shared API. The original player could not open the branch. Demotion to spectator removed the player-only passage. Revocation denied the source as well. The two expected HTTP 404 responses were direct access checks outside the browser trace.

## Final browser trace

| Measurement | Result |
| --- | --- |
| RPG, character and chat responses across both browsers | 123 successful, including 118 HTTP 200 and 5 HTTP 201 |
| Failed or canceled requests on those routes and uncaught page errors | 0 |
| Adventure preview reads | 1 |
| Slowest ordinary request | 1.026 s |
| Saved GM turn | 4.026 s |

Times measure request start to response headers. The first saved GM turn in an earlier campaign took 14.735 s, within the saved-turn budget. The test services stopped, the fixtures closed and the disposable credentials were removed.

## Findings and retests

- **TASK-16928.40** — Publishing succeeded, then a broad refresh started an extra preview that the closing editor canceled. A successful adventure write now refreshes session data while leaving the source preview alone. Explicit preview still reads the source and a changed revision requires new decisions.
- **TASK-16928.41** — The owner could see raw private text and source metadata in generic state and history outside the collapsed editor. The sidebar now leaves the atlas and adventure to their dedicated controls, and the journal summarizes publication and map events. Proposal review retains its details. The shared projection already filtered this information.
- During setup the player's solo landing page correctly denied a rules catalog read until the fixture granted `rpg.rules.read`. A separate navigation canceled an old campaign's periodic read when its view closed. The final script waited for that poll to finish before choosing New campaign. No application timeouts, polling intervals or access controls were changed.

## Regression checks

All 354 RPG backend tests passed, including five PostgreSQL tests. All 198 RPG UI tests passed. ESLint and Ruff passed. The mypy comparison reported no new findings. The workspace UI type check returned the same 69 diagnostics byte for byte as the earlier baseline, all outside the RPG files. Bandit with test assertions excluded reported the same temporary test path and dummy fixture secret present on the parent.

## ADR assessment

[ADR 348](../../../ADR/348-rpg-historical-branches.md) defines historical branching. [ADR 345](../../../ADR/345-rpg-session-continuation.md), [ADR 346](../../../ADR/346-rpg-roleplay-link.md) and [ADR 347](../../../ADR/347-rpg-explicit-party-projection.md) govern continuation, chat opt-in and sharing. The two UI fixes require no new architectural decision.
