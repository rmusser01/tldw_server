# RPG journal refresh and two-account replay

December 16, 2026 · TASK-16499 and TASK-16500 · `codex/rpg-gameplay`

**Result** — Chrome received HTTP 200 on all seven journal reads in the new campaign. The GM and player completed two live model turns, continued the campaign and verified revocation. Two canceled session polls were replaced successfully and are tracked separately in TASK-16501.

## Stage 1 — Reproduce the missing status (complete)

The earlier [TASK-16495 replay](../TASK-16495/README.md) recorded a statusless event read at 1.073 s without a browser failure reason. The following matched that symptom on the unchanged client. The original request cannot be diagnosed retrospectively with the same precision.

Start a separate session with a saved note. Listen for Playwright request, response and requestfailed events. Compare Chrome resource timings with API response starts by session, after_sequence and limit. Delay only the probe session's journal GETs by 1.5 s before dispatch, leave session detail reads alone, then save another note.

| Save | Journal requests after the write | Chrome | API |
| --- | --- | --- | --- |
| Before, 1 → 2 | Limits 1 and 2 | Old status 0 at 2.669 s, new 200 | Both 200 |
| Before, 2 → 3 | Limits 2 and 3 | Old `net::ERR_ABORTED` at 3.010 s, new 200 | Old 200 at 3.548 s, new 200 |
| After, 3 → 4 | Limit 4 only | 200 at 2.748 s | 200 |

A write invalidated all queries for the connection. This simultaneously reloaded the session and the already populated journal window. When the new session sequence arrived, `SessionJournal` remounted its entries. The last observer of the old page disappeared and TanStack Query aborted its request. The old request failed at the same instant the new window started. The canceled browser request never received the response headers recorded by the API.

## Stage 2 — Refresh only changing state (complete)

`workspace-data.tsx` marks successful event windows and versioned snapshots static while mounted. Appends change the end sequence or snapshot version in the key. The session still refreshes and the new key still loads. Error states remain refreshable. Connection scoping, zero cache retention after unmount, abort signals and timeouts are unchanged.

**ADR assessment** — No new ADR. The change follows proposed ADR-345's append-only event history and the existing versioned snapshot contract. No new storage, permission or network rules were introduced.

The new workspace regression saw limits 4, 4, 5 before the change and 4, 5 after it. Two controls verify recovery after a failed journal read and cancellation on unmount. The workspace file passed all 21 tests. A parallel run hit the 15 s limit in an existing chat-link test during compilation. A single-worker rerun passed 137/137 across 10 files, including the request-timeout tests, with unchanged test deadlines. ESLint, Prettier, TypeScript diagnostics for both edited files and whitespace checks passed. Bandit skipped the two TSX inputs because it only parses Python.

## Stage 3 — Replay without injected delay (complete)

Two non-admin Chrome profiles used the default 10 s request setting. Companion clients exercised the API on the same accounts. The isolated multi-user profile disabled heavy startup and used separate auth and content databases on PostgreSQL 18.7. The content role had no superuser or row-security bypass privileges. The pool maximum remained 20. The probe delay was removed before creating a separate campaign.

The cold Next.js development build took 11.2 minutes. Two Playwright navigations exceeded the CLI's 60 s wait during recompilation. Both pages subsequently loaded and the controls were checked before gameplay. The API installed the content schema before readiness in 18.649 s. First simultaneous authenticated campaign reads took 6.661 and 6.862 s. Warm reads took 1.269 and 1.302 s.

### Chrome journal reads

| Trigger | after_sequence | limit | Browser duration (ms) | HTTP |
| --- | ---: | ---: | ---: | ---: |
| Open at 17 | 0 | 17 | 1572 | 200 |
| Player action | 0 | 18 | 2300 | 200 |
| Move to D2 | 0 | 19 | 1472 | 200 |
| Publish GM reply | 0 | 20 | 1836 | 200 |
| End encounter | 1 | 20 | 2453 | 200 |
| Older entries | 0 | 1 | — | 200 |
| Newer entries | 1 | 20 | — | 200 |

Resource timing samples through encounter close covered 130 ordinary RPG requests across the two profiles and player reload. Maximum duration was 4.588 s. The last two explicit pagination reads were observed separately via Playwright. A player poll at action commit and an owner poll at GM receipt recovery were superseded at 1.438 s and 0.600 s. Replacement reads of the same session URLs returned 200 in 2.195 s and 2.699 s. TASK-16501 tracks review of these mutable polls. They can predate a write, so freezing them could display stale state.

### Gameplay and GM

- Spectator and turn restrictions, ownership, private notes and hidden tokens passed. A duplicate action was idempotent. A deliberately stale move returned 409. A check, a resource spend, condition expiry and round advancement succeeded.
- The player clicked Send action and D2 within 127 ms. Both writes returned 200 using expected sequences 17 and 18. The player rejoined at D2 with six public messages and one copy of the recovered narration.
- The linked chat made exactly two generation calls to `http://127.0.0.1:9931/v1/chat/completions` using the existing `../../Language_Models/Qwen-38-27B/RVN-Q8_0-multilingual-mtp.gguf` model. Both returned 200. The companion weather turn allowed 120 s for that inference request only and completed in 23.13 s.
- Chrome canceled the initial GM completion POST at 10.047 s. Inference took 40.303 s. The browser replayed the identical body after confirming the saved turn and received the replayed 200 receipt at 44.964 s without another generation. History reached version 5. The GM explicitly shared the bronze bell narration once.
- All 40 concurrent reads succeeded. The API recorded 261 non-preflight RPG requests from campaign creation to shutdown, including 22 background polls of the prior probe, 12 expected 404 responses and the stale 409. No 5xx responses. Pool use peaked at 13 of 20 with 15,114 checkouts and returns across the isolated runtime, zero acquisition or return errors and zero waiters at shutdown.
- The next session started at sequence zero with the same actors, board and remaining fate point. It had no inherited notes, table messages or player grant. Revocation hid the map and actions in Chrome. Reads, writes and replay of an earlier move were denied without advancing the sequence.

The test browsers, API, WebUI and disposable database were stopped. The model remained available on port 9931. Local screenshots are under `output/playwright/rpg-16500/` and are excluded from Git.
