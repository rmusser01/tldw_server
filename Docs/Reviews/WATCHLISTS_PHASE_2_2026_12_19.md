# Watchlists phase two verification

TASK-16901 · [Design](../Design/2026-12-19-watchlists-phase-2.md) · [Plan](../superpowers/plans/2026-12-19-watchlists-phase-2.md)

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

## Recovery and evaluation records

The run and retry tests covered simultaneous requests, interrupted acknowledgements, account changes, corrected submissions, expiry and explicit repeat actions. During tab navigation, the account-scoped query cache retains recent action notices. A reload can reuse an unacknowledged key from tab storage when the owner is known. The [proposed decision](../ADR/350-watchlists-interactive-operation-receipts.md) explains the limits, including the possibility of an interrupted request remaining pending for 24 hours.

Alert checks count rule and item pairs. They can include repeated matches that do not generate another alert. The inbox separates zero matches from unavailable history, lists notification outcomes and retains up to five recent results. SQLite and restricted PostgreSQL tests exercised owner boundaries. The OpenAPI fingerprint and path checks passed.

## Browser and keyboard checks

Run the existing Playwright workflows in `apps/tldw-frontend/e2e/workflows/watchlists-demo-readiness.spec.ts` and `watchlists-items.spec.ts` with a single worker and the synthetic API fixtures. Use the repository Chromium project. For WebKit, use the same config with a project targeting the same e2e directory and `use.browserName` set to `webkit`. Keep the API origin isolated from live accounts. The tests exercise keyboard entry into rule creation, report selection and generation, responsive navigation, contrast, schedule setup, a script dialog and recovery. The WebKit fixture omits unsupported clipboard grants. Only WebKit’s cancelled Watchlists GETs receive the same treatment as aborted reads in Chromium. Failed writes remain visible.

### Device study still needed · TASK-16901.5.1

1. Give a participant the goal of tracking Cedar releases without showing the navigation. Record their first click, hesitation and eventual rule settings.
2. On a physical phone, open the rule editor. Check whether the keyboard obscures the current field, validation or Save. Rotate the device, change tabs and return to the draft.
3. With VoiceOver or TalkBack, listen to the rule name, pattern, scope and errors. Verify focus order and dismissal in the script dialog.
4. Select twelve updates while two others are queued. Confirm the reader announces which articles will be submitted. Interrupt delivery and check whether the user can recover without sending twice.

Use test recipients and an isolated server. Browser tests and axe do not validate spoken announcements or human first clicks.

## Rule, revision and speech checks

- Trial and runtime matched on five compound-rule cases covering both clause orders, an exclusion, a missing clause and the wrong source. The assistant guards common English operators, explains the single-phrase limit and requires review. This heuristic cannot detect every formulation or language. No remote model was evaluated.
- Both included URLs appeared in the exported Markdown and the excluded URL was absent. After a review and queue change a new version kept both selected IDs and captured the new review state. The first snapshot and original bytes were unchanged. These checks do not establish that every claim is supported or that a remote site will remain available.
- The speech switch describes the requested provider, sample duration and unknowns. Cost, capacity and location depend on deployment. A provider override can differ from the actual engine if the server falls back.

## Final verification

| Check | Result |
| --- | --- |
| Focused UI | 164 tests passed across eight files |
| Workflow suites | 12 passed in Chromium and 12 in WebKit. The script dialog test also passed after a Chromium recheck. |
| Service and API | 46 focused operation checks, 40 alert and database checks, 23 evidence checks passed. A final subset of 28 passed after import sorting. Counts overlap. |
| Static checks | 18 changed shared UI files had zero TypeScript diagnostics. OpenAPI fingerprint and path checks passed. Bandit found no additional non-assert findings across 19 Python files. Existing lint and formatting warnings remain. |

The automated phase is complete. [Design and next product decisions](../Design/2026-12-19-watchlists-phase-2.md) covers the proposed order for comparison, saved views and digest work. Physical testing remains open.
