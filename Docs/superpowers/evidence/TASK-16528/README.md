# TASK-16512 and TASK-16528 · AI GM dispatch and multiplayer replay

December 16, 2026 · RPG branch · WebUI and API on loopback

## 1. Measure the original sequence

Two non-admin accounts played Fog at Gull Rock in separate Chrome profiles against PostgreSQL 18.7. The existing llama.cpp model `RVN-Q8_0-multilingual-mtp.gguf` on port 9931 served every generation. Both profiles showed the default 10-second request and 120-second chat timeouts. The content pool retained its default maximum of 20.

We ran the same opening scene and three browser actions in separate campaigns and fresh linked chats on the same server, first with the original composer and then with the patch. A fourth action in the second campaign produced the public narration. Each campaign also had a short weather turn sent through the API. No artificial delay, provider mock, timeout increase or pool tuning was used.

In each browser trace the start precedes the Playwright click. Dispatch is the first browser POST to `complete-v2`. Completion ends after reading the response JSON. The two intervals add up to click-to-result, excluding any subsequent repaint or state refresh. All times in the tables are milliseconds.

| Action and traffic | Dispatch before | Dispatch after | Completion before | Completion after | Total before | Total after |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Listen, normal polling | 1,804 | 1,061 | 7,879 | 6,780 | 9,683 | 7,841 |
| Buoy material, extra reads during generation | 1,836 | 866 | 7,137 | 5,789 | 8,973 | 6,655 |
| Knot, extra reads during preparation | 5,241 | 1,112 | 5,934 | 4,936 | 11,175 | 6,048 |
| Pull rope, normal polling | — | 988 | — | 4,936 | — | 5,924 |

For each loaded turn, five waves of eight reads exercised both accounts with a five-second pause between waves. The knot test scheduled the first wave around 380 ms after the intended click time. Server timings confirmed overlap with preparation in both runs. The first three actions had a median time to dispatch of 1,836 ms before and 1,061 ms after. The median time to result fell from 9,683 to 6,655 ms. These are small live samples. Server load, cache state and generated text varied. The full difference cannot be attributed to scheduling alone.

## 2. Remove the unnecessary waits

The old composer serialized the capability check, session check, rules lookup and chat read. Each cell below gives the request start offset followed by the duration to response headers. The later input acknowledgement must precede generation.

| Run | Account | Capabilities | Session | Rules | Chat fence | Input |
| --- | --- | --- | --- | --- | --- | --- |
| Listen before | 50 + 113 | 165 + 132 | 298 + 168 | 468 + 684 | 1,154 + 252 | 1,418 + 382 |
| Listen after | 58 + 69 | 132 + 87 | 132 + 167 | 302 + 578 | 302 + 381 | 885 + 172 |
| Material before | 48 + 174 | 224 + 145 | 371 + 223 | 596 + 751 | 1,348 + 158 | 1,508 + 324 |
| Material after | 41 + 56 | 98 + 91 | 98 + 155 | 255 + 465 | 255 + 304 | 722 + 143 |
| Knot before | 60 + 276 | 337 + 535 | 880 + 2,108 | 2,990 + 1,429 | 4,421 + 336 | 4,759 + 467 |
| Knot after | 30 + 61 | 93 + 79 | 93 + 138 | 232 + 716 | 232 + 113 | 949 + 162 |
| Rope after | 40 + 71 | 113 + 106 | 113 + 190 | 304 + 529 | 305 + 352 | 835 + 151 |

All four patched traces show both independent pairs overlapping. For example, the first turn overlapped the full 87 ms capability check and the full 381 ms chat read with other work. The composer still captures account scope first and validates capabilities and the active link before sending action text for evidence. It waits for evidence and the current chat fence, then saves the action once. Only the acknowledged input may start generation. Roll continuations keep the saved check fence and evidence. Retry keys and permission checks are unchanged.

## 3. Replay and verify

- Verified spectator restrictions, turn and actor controls, duplicate action handling, rejected stale movement, a Fate check, resource spending, condition expiry and round two. The player sent an action then moved from C2 to D2 in 65 ms. Both writes returned 200 with expected sequences 17 and 18.
- All nine live inputs returned 201 and all nine completions returned 200 with one model call apiece and no receipt replays. Every browser reply contained narration with an empty event list. The host published the weather and the lantern result once each. The three other GM turns stayed private. Rejoining showed six public messages, Sable on D2 and no hidden actor or GM note.
- Paged the journal across the 20-entry boundary. Ending the encounter and continuing at sequence zero carried the board, actors and remaining Fate point forward. The new session omitted messages, notes and party access. After revocation the table and controls disappeared, the shared read and writes were denied, and the event sequence stayed at 21.
- TASK-16529 covered a baseline campaign-list cancellation after 86 ms when the player immediately switched to Join a Game. A controlled test confirmed that unmounting the Solo view retires its read. The new table still loads. No production change was needed for this case.
- TASK-16530 covered a different cancellation. During manual Refresh table the original player control replaced a live poll after 36 ms. It now uses the same refresh scheduling as the host. In the retest the active player read ended at 429 ms and the new read began at 429 ms. Both returned 200. All four refresh races per account passed after the fix. From the first successful retest, Chrome recorded 72 host reads over 304.9 seconds, including 60 session polls, and 60 player reads over 300.9 seconds, including 58 session polls. All returned 200. The slowest took 2,900 ms.
- The content pool peaked at 11 of 20. Across setup, both games and shutdown it recorded 24,203 checkouts and 24,203 returns, zero errors and no remaining waiters. Both browser profiles, the test API, WebUI and isolated PostgreSQL container were stopped. The original model remained online.

## Verification and scope

Two new composer tests failed before the scheduling change. A separate regression test failed on the original player refresh. All 238 tests in 12 files passed across the RPG components, request timeouts and roleplay resume hooks. Focused TypeScript checks included the frontend's installed Node declarations for the test imports. The five changed TSX files passed TypeScript, Prettier and ESLint. Bandit scanned the RPG UI directory and found zero Python lines. Its checks do not cover TypeScript. No Python code changed.

No new ADR is required. This preserves the boundaries of proposed [ADR-345](../../../ADR/345-rpg-session-continuation.md), [ADR-346](../../../ADR/346-rpg-roleplay-link.md) and [ADR-347](../../../ADR/347-rpg-explicit-party-projection.md). This record replaces the working plan for the completed measurement, change and replay stages.
