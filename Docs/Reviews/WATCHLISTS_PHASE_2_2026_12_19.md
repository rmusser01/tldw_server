# Watchlists phase two verification

TASK-16896 · [Design](../Design/2026-12-19-watchlists-phase-2.md) · [Plan](../superpowers/plans/2026-12-19-watchlists-phase-2.md)

## Paired evaluation on merged dev

The frozen protocol paired 32 goals at 390, 1024 and 1440 pixels. It used Chromium, axe, synthetic API responses and a local Qwen3 0.6B policy. One setup timeout before the first action on the second case required resuming the remaining 95 cases. The original calculator and an independent comparison checked all 96 records against protocol `e0bc7ccdc96324e3bd17a3a0827e77fcafb5d14e0e5fe4b4ad977dd496ef5214`.

| Observation | 394d76138b | 5c79c5e4dd |
| --- | ---: | ---: |
| Verified submissions out of 18 | 5 | 6 |
| Mismatches | 3 | 0 |
| Inconclusive submissions | 10 | 12 |
| Browser action errors | 82 of 805 | 57 of 826 |
| Sessions with identical repeated writes | 29 | 12 |
| Terminal screens with axe flags | 27 | 17 |
| Flags on the 82 pairs with content on both screens | 14 | 4 |
| First click on Create rule in 12 eligible attempts | 3 | 3 |

R6-R gained verification. All previously verified cases stayed verified. The three mismatches became inconclusive. All 18 manual report requests opted out of email, Chatbook, speech and audio generation. The other 78 sessions were exploratory. The model claimed completion in all 96 sessions. Its self-report cannot establish user success.

Nine repeat sessions included explicit approval. X1-I and X6-W navigated away before repeating Run now. R7-J retried email twice in a fixture with incomplete Activity data. These traces motivated separate navigation checks using valid run data.

**Follow-up evidence.** Inspect the label in R6-R and keyboard access to scroll regions in R1-R and X4-D. Recheck narrow layouts R2-R, R6-L and X7-C. X12-D had a reload exception. Thirteen terminal screens were empty after the fixture blocked navigation outside Watchlists. Investigate these with real routing before assigning defects. Run a facilitated first-click study for alert creation. These numbers describe the base before this phase's edits.

## Scheduled delivery on local SQLite

An APScheduler tick found one article in a synthetic RSS source. SQLite initially let delivery start before its audio dependency finished. The corrected queue waits for the candidate’s prerequisites. A second failure occurred when eSpeak NG silently shortened a long intermediate WAV path. The final run used the original 214-byte path and no show name. The spoken text included “your briefing” and “1 tracked update.”

FFmpeg produced a 19.174-second MP3 with 153,837 bytes. Audio persisted at 22:58:17.502 UTC and the mock file mailbox recorded one matching message at 22:58:18.364 UTC. The report download and audio metadata returned HTTP 200. There was one attempt per adapter. This run used a temporary owner, local composition and system speech. It did not contact SMTP, Chatbook or a hosted provider.

The scheduler and Watchlists suite passed 138 tests with an existing live-ingestion skip. All 239 audio checks passed. No historical queue entries were changed.
