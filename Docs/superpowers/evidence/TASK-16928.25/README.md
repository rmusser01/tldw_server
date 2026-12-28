# Solo RPG playthrough on PostgreSQL

TASK-16928.25, TASK-16928.27 and TASK-16928.28 • [Solo adventure design](../../../Design/RPG_Solo_Adventures.md)

## Environment

- Chromium 159 drove the WebUI against a multi-user API. A temporary non-admin player had RPG, linked chat and rules lookup permissions. The player used the Fantasy starter **The drowned tollhouse**, Fate rules and a character named Nera Vale.
- The repository PostgreSQL fixtures provided separate, disposable PostgreSQL 18 authentication and content databases and a restricted content role. The content pool used its default limit of 20 connections. No pool overrides were set.
- Port 9931 was initially idle. The installed MTP-capable llama.cpp server served the existing `RVN-Q8_0-multilingual-mtp.gguf` model on loopback with draft MTP enabled. The WebUI used its saved-turn endpoint. No mocked responses or timeout overrides were used. The browser defaults are [10 seconds for ordinary requests and 120 seconds for saved turns](../../../../apps/packages/ui/src/utils/request-timeout.ts).
- Each run used a fresh browser context with the temporary player's credentials. API timings below measure browser request to response headers. Timings describe individual requests on a development server.

## Issues reproduced and fixed

| Observation | Cause and verification |
| --- | --- |
| Continuing briefly fetched the previous snapshot and chat. | A new ID was selected before the refreshed list contained its row. Campaigns and sessions now keep the confirmed creation row until the list catches up. Regression tests delay the list for both paths. |
| Quick Play refetched adapters and characters as setup closed. | Creation now invalidates campaign and session lists only. The existing owner poll test also verifies that GM callbacks still refresh the session. |
| Applying the final proposal started a read for the disappearing review panel. | Review waits for the owner session before reloading pending proposals. Tests cover both apply and reject at zero pending and a concurrent replacement that leaves the count unchanged. |

Real navigation can still cancel in-flight reads. Opening New campaign immediately during the previous snapshot load exercised this cancellation. The final run opened New campaign after the existing briefing was visible.

## Final browser run

1. Open Quick Play from the previous campaign. Select the Fantasy adventure and Fate, name the hero, and link the GM. The campaign, session, six opening events and one linked conversation were saved.
2. Edit a starter action to ask Sella about the last toll payer and promise to bring the keeper home. Ask for two choices and a note for review. The saved GM response took 24.341 seconds. Queue the proposed note, inspect it and apply it. The browser fetched the pending list once, before review. Select and edit a returned choice without sending it.
3. Record a separate journal promise to bring Sella the silver whistle. Search for it and open its source event. Ask whether the boat is still moored with chance 50 and chaos 6. The d100 landed on 34 for **Yes** at 55% odds. A scene roll of 8 gave **As expected**. The three-entry table returned row 2, **An empty skiff**.
4. Reload and compare the action, journal and roll history. Check the return briefing at 390 CSS pixels wide. Horizontal overflow was zero. Continue into a new session. Confirm Nera Vale and the promise remain visible, with no previous chat or recent rolls.

All 102 observed RPG, character and chat responses succeeded (97 HTTP 200 and 5 HTTP 201). No monitored requests were canceled and no uncaught browser errors were observed. The slowest ordinary request was rules lookup at 1.382 seconds. Page compilation and reload are outside these API measurements.

## Independent persistence check

A fresh RPG service and chat repository read the restricted PostgreSQL content database after the browser exited. The final source session had 11 events, one approved note, one journal entry, three rolls matching the results above, a resumable two-message chat and zero pending proposals. Each of the four source and continuation pairs had identical actors, quests, inventory, NPCs and journal data. Each continuation had zero events, notes and rolls and no linked chat. The temporary databases and test credentials were disposed of after verification.

## ADR assessment

No new ADR is required. The fixes preserve [session continuation](../../../ADR/345-rpg-session-continuation.md), [opt-in roleplay links](../../../ADR/346-rpg-roleplay-link.md) and [explicit party projection](../../../ADR/347-rpg-explicit-party-projection.md). The browser changes affect selection and query timing only.
