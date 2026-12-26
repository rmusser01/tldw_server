# RPG session refresh during two-account play

December 16, 2026 · TASK-16501 and TASK-16502 · `codex/rpg-gameplay`

## Stage 1 — Reproduce both cancellations (complete)

[The previous replay](../TASK-16500/README.md) recorded Chrome canceling a player GET at action commit and an owner GET at GM receipt recovery. Unlike a fixed event window, a live session can change during a request. Both paths call `useRpgRefresh`. Its broad invalidation asked TanStack Query to cancel and replace a cached read already in progress. Both screens pass the query abort signal to the HTTP client.

The tests hold a five-second interval poll open across the write, then check the abort signal and release a response that can predate the write. The owner test uses the linked composer's refresh callback twice. The player tests use the public action form. All five cases failed the abort assertion before the change.

## Stage 2 — Keep the poll and refresh after it (complete)

Commit `86484b52836` excludes active, fetching owner and shared session queries from the immediate workspace invalidation. All other queries keep their existing behavior. For each excluded poll, the hook waits for that poll alone, then requests a fresh read of the same observed query. Simultaneous refreshes share the follow-up. This avoids losing the write behind a response that started earlier. A slow poll can delay the follow-up until the original request finishes or times out. There is no extra wait for the next polling interval.

A transient failure still permits the fresh read. Leaving the session or switching accounts can intentionally cancel pending work. A revoked shared projection remains hidden. The hook checks query identity, active observation and the account revision before issuing another read.

**ADR required: no.** The scheduling change preserves the linked roleplay and explicit party boundaries in proposed [ADR-346](../../../ADR/346-rpg-roleplay-link.md) and [ADR-347](../../../ADR/347-rpg-explicit-party-projection.md). No API, permission or storage rules changed.

All five new tests passed after the change. During the cold development build six existing workspace tests failed, including render and test timeouts. A full rerun after compilation passed 142/142 in 10 files with the same deadlines and one worker. Prettier, ESLint, scoped TypeScript diagnostics and whitespace checks passed. Bandit skipped all three TSX inputs because its parser expects Python.

## Stage 3 — Live two-account replay (complete)

Two non-admin Chrome profiles with the default 10 s request setting used PostgreSQL 18.7 and the existing llama.cpp model `../../Language_Models/Qwen-38-27B/RVN-Q8_0-multilingual-mtp.gguf` on port 9931. The isolated multi-user profile used separate auth and content databases and disabled heavy startup. No timing delays were injected. The Next.js development build took 13 minutes. Initial concurrent authenticated campaign reads returned 200 in 3.741 and 3.828 s. Warm reads took 1.768 and 1.798 s.

### Browser observations

| Trigger | Poll in progress | Follow-up |
| --- | --- | --- |
| Player action | The write returned 925 ms into a 1,080 ms poll. It finished with 200. | Began 155 ms after the write response and returned 200 in 881 ms. |
| GM receipt | Arrived between polls. | Began 8 ms after the receipt and returned 200 in 1,651 ms. |
| GM clicks Refresh workspace | Click completed at 63 ms. Poll completed at 619 ms with 200. | Began at 620 ms and returned 200 in 325 ms. |
| Player clicks Refresh workspace | Click completed at 48 ms. Poll completed at 943 ms with 200. | Began at 943 ms and returned 200 in 1,058 ms. |

The GM receipt did not naturally coincide with an owner poll in this run. The controlled regression exercised the receipt callback during a poll. The two live Refresh workspace clicks exercised the same refresh hook at known overlap points. Chrome times are measured from Playwright events and rounded to milliseconds.

### Results

- The Playwright lifecycle sample before deliberate revocation covered 57 owner session GETs over 306.1 seconds and 57 shared session GETs over 316.5 seconds. All 114 returned 200. No ordinary RPG request failed or was canceled in either profile. The separate resource timing snapshots, captured at slightly different times and across a player reload, contained 151 ordinary requests with a maximum duration of 4.378 s.
- All six browser journal reads returned 200. The GM saw the history advance from 17 to 19 after two rapid writes, then to 20 and 21. Older and newer page controls reached entries 1 and 21. All 40 concurrent companion reads returned 200.
- The player clicked Send action and D2 within 156 ms. Both writes returned 200 using expected sequences 17 and 18. The GM saw the move. A rejoined player saw Sable at D2 and a single copy of the lantern narration among six public messages. Private notes and hidden tokens were absent.
- The weather and lantern turns generated exactly two requests to `http://127.0.0.1:9931/v1/chat/completions`. Inference took 32.059 and 38.619 s. The companion client allowed 120 s for the first inference request only. It completed in 34.33 s.
- Chrome intentionally ended its first completion POST at the 10 s deadline (10.043 s observed). The GM composer checked the saved chat, replayed the identical body and received the saved receipt at 42.145 s. The receipt replay took 0.419 s server-side. History reached version 5 and the GM explicitly shared each reply once.
- Spectator, actor, turn, private-state, duplicate and stale-move checks passed. The encounter advanced to round two after a check, a resource spend and condition expiry. A new session carried the actors, board and one remaining fate point into a fresh history without importing notes, table messages or player grants. Revocation hid the map and action form. Further reads, actions, moves and replay of a prior move were denied without advancing the sequence.
- The API recorded 252 non-preflight RPG requests during the replay. These included 12 expected 404 responses and one deliberately stale 409. There were no 5xx responses. Content pool usage peaked at 13 of 20, with 11,911 checkouts and 11,911 returns across the isolated runtime. There were no acquisition or return errors and no waiters at shutdown.

The two test browsers, WebUI, API and disposable database were stopped. The original model remained available on port 9931. Local screenshots are in `output/playwright/rpg-16502/` and excluded from Git.
