# Two-account RPG replay with a slow local GM

December 16, 2026 · TASK-16495 · codex/rpg-gameplay

**Result** — The GM and player completed the encounter and continued the campaign. The browser recovered a delayed GM reply without manual retry, duplicate generation or automatic publication. Both profiles used the default 10-second request setting and the PostgreSQL content pool retained its 20-connection maximum.

## Setup and startup

Two non-admin accounts used separate Chrome profiles and companion API clients on an isolated multi-user server with heavy startup disabled. PostgreSQL 18.7 held separate auth and content databases. The content role had neither superuser nor row-security bypass privileges. Temporary timing probes recorded server response times, completion replay headers, the inference destination and pool checkouts. Gameplay used the model already served on port 9931. The model ID matched on 0.0.0.0 and 127.0.0.1.

| Check | Observation |
| --- | --- |
| Concurrent owner opens before the change | A second initializer hit the 30 s advisory lock deadline on both empty and Media-first fixtures. |
| TASK-16493 | Fresh installation now performs four sequence passes. The loaded Media-first fixture completed concurrent opens in 26.96 and 26.99 s. Warm opens took 1.37 and 1.49 s and performed no sequence passes. |
| Split database setup before TASK-16497 | Startup followed the auth URL. Both first requests outlasted the 10 s client budget. The server finished them in 29.58 s, including a 28.78 s schema installation. |
| Fresh content after TASK-16497 | The shared content schema installed in 20.961 s **before readiness**. The two authenticated first campaign reads returned 200 in 6.912 and 7.028 s. Subsequent reads took 1.338 and 1.342 s. Neither owner repeated sequence maintenance. |

The cold measurements include variable contention on the development machine. The speedup in the request path comes from installing the correct database before accepting requests. The installation itself can take longer than a browser request.

## GM turns

The linked Table Narrator chat used provider `llama.cpp` and model `../../Language_Models/Qwen-38-27B/RVN-Q8_0-multilingual-mtp.gguf`. The API issued exactly two nonstreaming generation requests to `http://127.0.0.1:9931/v1/chat/completions`.

| Operation | Inference | API response | Result |
| --- | ---: | ---: | --- |
| Linked weather action via companion API client | 30.201 s | 31.908 s | Thick gray fog and cold mist. |
| Linked buoy action via Chrome | 39.315 s | 40.486 s | A barnacled iron key rises from the black water. |
| Automatic receipt replay | No inference | 0.177 s | Identical POST body, HTTP 200, `Idempotency-Replayed: true`, saved |

The companion client allowed 120 s for the first inference only. For the second turn Chrome aborted the first POST at 10.010 s, showed progress and read the original conversation until the expected assistant message appeared. At 42.251 s the client replayed the identical request. It received the saved reply at 42.464 s. Chat history advanced from version 1 to 5 with two user inputs and two replies. Neither reply proposed an event. The GM shared each narration explicitly.

TASK-16494 keeps a timed-out GM turn in read-only recovery until the owner, linked session and exact successor history match. If another message advances the chat, recovery stops. After two minutes without confirmation the composer offers **Check for reply**. A client that lost the response cannot tell whether a provider failed without saving a reply. It leaves that result unconfirmed. Closing the composer stops the watcher.

## Gameplay and traffic

1. Created a Fate campaign, private GM chat and encounter. Confirmed that the unassigned player could not join, a spectator could read but could not write, and the player could act only for Sable on her turn. The hidden token and private note stayed private.
2. Replayed an action and move under their original keys and verified a different stale move returned 409. Resolved a Notice check, spent one Fate point and advanced to round two. The Drenched condition expired.
3. Posted the player's next action and selected D2 within 143 ms in Chrome. Both writes succeeded at expected sequences 17 and 18. The GM saw Sable at D2. During play, five bursts of eight concurrent reads returned 40 successes.
4. Rejoined as the player. Both approved narrations and the buoy action appeared once. At event 21, ended the encounter and created a continuation at sequence zero. The board, sheets and remaining Fate point carried forward. Messages, private notes and membership did not.
5. Revoked access. New reads, actions, moves and replay of an earlier move were denied. The player's map and controls disappeared.

Successful GM and player reads spanned 344.8 and 325.4 s respectively. The server observed 218 non-preflight RPG responses during the browser portion, including companion traffic. There were 212 successes and six expected access denials, with no 5xx responses. Of 143 ordinary RPG resource entries captured in Chrome, 142 showed HTTP 200. One GM event read had no status after 1.073 s. Its cause was not established. The longest ordinary resource took 2.955 s. The separate initial GM POST hit the expected browser deadline.

Content usage peaked at 15 of 20 slots. An idle sample had 9,332 checkouts and 9,332 returns with all 15 open connections available. No checkout or return errors were observed.

## Verification and implementation plan

| Stage | Result |
| --- | --- |
| TASK-16493 · Cold owner startup | Completed. Both clean and Media-first restricted owner fixtures passed. After stopping live services, cold pairs took 8.10–8.11 and 9.76–9.80 s. Warm pairs took 0.80–1.19 s. |
| TASK-16494 · Slow GM turn | Completed. The 134 frontend checks included 25 composer cases covering delayed replies, explicit failure, changed history, unmount and time-limited recovery. |
| TASK-16496 and TASK-16498 · Historical tests | Completed. Pinned v52 and v61 routing doubles to their transitions, tested v77 dispatch directly, verified the added scope epoch and supplied the product owner for the search double. All 41 search tests passed. |
| TASK-16497 · Content database selection | Completed. All 28 startup and target tests passed, including explicit AuthNZ and separate content settings. |
| TASK-16495 · Live replay | Completed. The test WebUI, API and temporary PostgreSQL container were stopped. The existing 9931 model was still available. |

The first expanded PostgreSQL run had 107 passes and 20 failures. It began before the Media-first fix, and also exposed outdated fixtures. The v61-to-current test hit its own 30 s pytest limit under contention. A final targeted rerun with the live services stopped passed all 51 cases, including every previous failure, under the original deadlines. A separate 70-case selection covering startup, search and batching passed. These selections overlap. The complete repository suite was not run. Ruff and scoped ESLint passed. Bandit reported no findings on changed lines after test-only assertion annotations.

### ADR assessment

No new ADR is required. The changes implement existing content targeting and connection ownership in [ADR-020](../../../ADR/020-db-management-per-user-paths-and-content-backend.md) and [ADR-080](../../../ADR/080-chacha-postgres-checkouts-owned-by-entry-points.md). The saved-turn and explicit-publication checks follow proposed [ADR-346](../../../ADR/346-rpg-roleplay-link.md) and [ADR-347](../../../ADR/347-rpg-explicit-party-projection.md). See the [prior live replay](../TASK-16492/README.md) for the initial timeouts.
