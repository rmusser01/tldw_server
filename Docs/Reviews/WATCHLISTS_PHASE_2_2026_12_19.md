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
