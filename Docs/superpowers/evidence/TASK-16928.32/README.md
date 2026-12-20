# Campaign progression playthrough

TASK-16928.32, TASK-16928.34 and TASK-16928.35 • [Feature guide](../../../Design/RPG_Campaign_Progression.md)

## Setup

Chromium 159 drove the WebUI as a temporary non-admin user with RPG, media read and chat permissions. The repository's PostgreSQL fixtures created separate authentication and content databases. Content used the restricted role, a pool size of 20 and maximum overflow of 40. Neither setting was overridden.

The installed llama.cpp server served the existing `RVN-Q8_0-multilingual-mtp.gguf` model on loopback port 9931 with draft MTP. Port 9931 was initially idle. The first server build allocated over 90 GB. It was stopped before gameplay and the installed build from the earlier solo run was used for both campaigns. No inference responses or HTTP routes were mocked. The profile had no timeout overrides. The [browser defaults](../../../../apps/packages/ui/src/utils/request-timeout.ts) allow 10 seconds for ordinary API calls and 120 seconds for saved GM turns.

## What to replay

1. Start **Signal at Salt Pier** from the Fantasy starter using Fate, Nera Vale and a private GM chat. Use guided creation to add Orrin Wake as a Warden and Guardian with a brass signal horn. Advance a milestone, add Night watch and increase Fate points from three to four.
2. Add the Lantern Guild and its pilot Mira Venn. Record that Mira owes Sella. Filter by faction and check the relationship. Open Mira’s profile again from the GM’s narration.
3. Plan **Light the channel** with two steps and a reward of five. Require that plan for **Catch the mail boat** with a reward of three. Confirm that boarding is blocked. Find lamp oil, then light the beacon. Boarding becomes available and the guild awards five points. Record a two-point penalty for borrowing a skiff.
4. Configure Tide and Ember as three-day months. Schedule the fleet for day two and a deadline for the unfinished mail-boat quest on day four. Preview three days of travel and check the warning. Travel to day four. The first reward shows **Earned**, the missed reward shows **Forfeited**, and standing remains three. Rest for one day and spend another day on a decision. Both scheduled entries remain in Past events.
5. Ask the linked GM for the current day, mail-boat outcome and standing without supplying the values. The saved reply correctly reported day six, a failed quest and three reputation. Follow the contact link, reload, check the same outcomes and continue into **The morning tide**. At 390 CSS pixels there was no horizontal overflow in the four progression panels or the document.

## Findings and retest

- In the first campaign the objectives panel still offered the missed reward on completion. TASK-16928.34 uses the failed quest status when displaying the reward. The ledger was already correct.
- A successful GM reply refreshed both navigation lists. Reload interrupted a redundant session-list request in Chromium even though the API logged HTTP 200. TASK-16928.35 scopes a normal reply refresh to the owner session, chat and messages. The final trace showed exactly those three reads between the reply and reload. Polls, rolls, conflict recovery and proposal review retain their existing handling.
- During the first campaign a separate browser navigation timed out while the development server compiled. The Next.js trace showed 108 seconds of server compilation and 200 seconds of client compilation. That attempt issued zero gameplay requests. After the runtime configuration and RPG routes returned 200, the same campaign resumed. No application timeouts changed.

## Final run

| Observed in Chromium | Result |
| --- | --- |
| RPG, character and chat responses | 172 successful, including 167 HTTP 200 and 5 HTTP 201 |
| Canceled requests in those routes and uncaught page errors | 0 |
| Slowest ordinary API response | 1.050 s for the owner session |
| Saved GM response | 26.616 s |

Timings run from request start to response headers. Page compilation and navigation are separate. A fresh RPG service read both campaign pairs from PostgreSQL. Each original had 23 events, a resumable two-message chat and no pending proposals. The two completed objectives produced one reward. The deadline produced none. The three time advances resolved the two entries on days two and four. Each continuation matched the source’s full continuation projection, including the character, equipment, known tie, standings, quest plans and calendar. Each started with zero events and no linked chat. The test processes, databases and credentials were removed after verification.

## ADR assessment

No new ADR is required. The work preserves [continuation](../../../ADR/345-rpg-session-continuation.md), [opt-in roleplay](../../../ADR/346-rpg-roleplay-link.md) and [explicit party projection](../../../ADR/347-rpg-explicit-party-projection.md). The retest fixes change display and client refresh behavior only.
