# Linked GM prompt processing and live multiplayer

December 16, 2026 · TASK-16509 and TASK-16510 · `codex/rpg-gameplay`

## Stage 1 — Measure the prompt (complete)

The [previous live run](../TASK-16506/README.md) spent 9.968 and 10.621 seconds evaluating the two browser prompts. Two things made the work grow. Each saved WebUI GM action includes a full copy of the check and event instructions. Also, the server used to insert the transient game state before the newest action. When that action became history, the state disappeared from that position and the provider could lose prefix reuse starting there.

For the controlled comparison, use the same Table Narrator, weather exchange, frozen round-two Fate state, actions and saved replies on both paths. Generate WebUI inputs with `gmInput`, include the committed scene through `SessionContextBuilder`, and compare the former state-first layout with the new server projection. The four actions ask about the object on the rope, its sound, its shape and its color. Each request goes directly to the same llama.cpp model on port 9931. The synthetic fixture holds the replies constant to avoid feeding differences in generated text into the next comparison.

Only cold diagnostic requests used `cache_prompt=false`. The server configuration stayed unchanged. The warm rows repeat the identical input immediately. Rows 2–4 advance the conversation with normal caching. Durations are seconds. The cache and evaluation columns count input tokens.

| Turn | Input before → after | Cached before → after | Evaluated before → after | Prompt before → after | Decode before → after | Request before → after |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 cold | 763 → 765 | 0 → 0 | 763 → 765 | 12.772 → 4.541 | 2.499 → 3.753 | 17.371 → 8.451 |
| 1 warm | 763 → 765 | 759 → 761 | 4 → 4 | 0.166 → 0.145 | 2.015 → 1.739 | 2.198 → 1.894 |
| 2 | 1,137 → 867 | 566 → 249 | 571 → 618 | 2.442 → 3.306 | 1.476 → 2.333 | 5.805 → 5.650 |
| 3 | 1,502 → 960 | 566 → 535 | 936 → 425 | 8.800 → 2.436 | 1.347 → 1.228 | 10.194 → 3.669 |
| 4 | 1,865 → 1,051 | 935 → 632 | 930 → 419 | 4.089 → 2.435 | 1.228 → 0.911 | 5.382 → 3.354 |
| 4 warm | 1,865 → 1,051 | 1,861 → 1,047 | 4 → 4 | 0.137 → 0.135 | 1.279 → 1.211 | 1.433 → 1.353 |
| 4 cold | 1,865 → 1,051 | 0 → 0 | 1,865 → 1,051 | 8.088 → 5.551 | 1.061 → 1.093 | 9.184 → 6.651 |

At turn four the input shrank by 44% and the provider evaluated 55% fewer tokens on the advancing turn. The benefit comes from less repeated work as history grows. A cold first turn still has to evaluate the full instructions and state. Slot reuse varies, as turn two shows. All four slots reported idle before each request. Queue time was unavailable separately. Elapsed time outside reported prompt and decoding was 0.018–2.101 seconds before and 0.006–0.157 seconds after, including transport and any waiting. The cold first-turn time difference cannot be attributed to the code change.

The strict diagnostic required exactly a nonempty narration and empty events, with no private markers. Seven of seven baseline responses and six of seven revised responses passed. The first revised cold response failed this check. Its text was not captured, so the reason is unknown. All nine follow-up requests passed, including three cold first turns (5.095–5.288 seconds) and a cold fourth turn (6.697 seconds). The follow-up run could reuse entire prompts and is excluded from the table.

## Stage 2 — Correct the provider prompt (complete)

For a linked turn with a recognized WebUI data line and GM directions, keep the first copy of each distinct instruction block in place. Move the common reply example to the end, after the current state and a reminder of the current check mode. Keep the original action JSON, evidence, recorded results and assistant replies in order. Only the detached provider view changes. World-book scanning still receives the full previous layout. Client inputs, stored history, receipt replay, strict output checks, budgets and permissions are unchanged. Ordinary and unrecognized inputs retain the original layout.

ADR required: no. The change follows proposed [ADR-346](../../../ADR/346-rpg-roleplay-link.md) and [ADR-347](../../../ADR/347-rpg-explicit-party-projection.md). It introduces no shared cache, persistence or new sharing rule.

The new regression checks verify the exact saved actions, fresh state, common prefix, unchanged lore input, preserved distinct check instructions, stable guardrail input, deduplicated output example and replay without another provider call. Generated actions cover quotes, backslashes, newlines, controls and multilingual text. An unrestricted Unicode draw took 2.77 seconds during the first full run and triggered a Hypothesis input generation health check. The revised generator focuses on the escaping and encoding boundaries while retaining the health checks.

### Recovery when saving fails (TASK-16511)

Five concurrent-writer tests and one metadata rollback returned HTTP 500. The fallback response copied the whole request into the strict result model. The request-only `rpg_session_id` failed validation even when null. Running the seven recovery cases against the original endpoint and prompt modules from `c2531fac95c` reproduced the six failures plus a new linked rollback case with an actual session ID. The fix builds the same common response fields as a saved receipt, retaining the original fence, clean generated reply and reason. The dispatch contract and strict result schema remain unchanged. The live run exercised successful commits before this separate recovery correction.

## Stage 3 — Live two-account replay (complete)

Two non-admin users played Fog at Gull Rock in separate Chrome profiles against the WebUI and API in this checkout, on an isolated PostgreSQL instance. The original llama.cpp model `RVN-Q8_0-multilingual-mtp.gguf` served all five requests on port 9931. Both profiles displayed the default 10-second request and 120-second chat timeouts. The observed PostgreSQL pool maximum was 20. No timeout, cache or pool setting was changed for the replay.

| Action | Input | Cached | Evaluated | Prompt s | Decode s | Provider s | API s | Browser POST s | Send to response s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Weather via API | 413 | 409 | 4 | 0.198 | 1.115 | 1.428 | 2.597 | — | — |
| Pull the rope | 783 | 0 | 783 | 4.671 | 1.933 | 6.770 | 8.836 | 8.952 | 17.023 |
| Listen to the chest | 896 | 267 | 629 | 3.282 | 1.618 | 4.927 | 6.881 | 6.910 | 9.919 |
| Inspect the lid | 1,001 | 530 | 471 | 2.122 | 1.830 | 3.961 | 4.939 | 4.985 | 7.602 |
| Wipe away brine | 1,101 | 637 | 464 | 2.274 | 1.478 | 3.766 | 6.279 | 6.305 | 13.421 |

All five replies contained narration and an empty events array. Five input acknowledgments, five provider requests and five successful saves, with no replays or hidden reasoning. The first browser turn coincided with five batches of eight concurrent API reads, all HTTP 200. The full click-to-response times include extra work before the completion POST. The first and fourth clicks took over ten seconds. TASK-16512 tracks that delay, including rule lookup, reading the latest chat and acknowledging the input. The first rules lookup alone took 3.588 seconds at the API.

- Confirmed invitation, spectator restrictions, actor ownership, private notes, hidden actors, turn order, duplicate handling, stale-version rejection, a Fate check, resource spend and condition expiry in round two.
- Posted an action and clicked D2 within 225 ms. The server accepted both writes with expected sequences 17 and 18. Overlapping polls and manual refreshes completed in both profiles.
- Published the weather and chest replies once each. Three later replies remained private. The chat reached version 11, the table had six messages at sequence 20, and a player reload and rejoin retained D2 with a single chest narration.
- Closed the encounter at event 21. All six browser journal reads completed, including both pages across the 20-event boundary. The new session carried the board, actors and one remaining Fate point without prior messages, private notes or access grants. Revocation hid the original table and actions.
- Browser observers recorded 60 GM and 56 player polls across 311 and 313 seconds, with no failed requests. Chrome resource timing recorded 162 ordinary RPG requests with a maximum of 3.703 seconds. The API observed 269 non-preflight RPG requests including direct checks. There were 253 HTTP 200s, three 201s, twelve expected 404s and one expected 409.
- The pool peaked at 11 of 20, with 7,878 checkouts and 7,878 returns, no waiters and no pool errors at shutdown. Closed both Chrome profiles, the disposable API, WebUI and database. The original model stayed online.

Local screenshots are retained under ignored `output/playwright/rpg-16510/` as `map.png`, `narration.png` and `rejoined.png`.

## Stage 4 — Verify recovery and prompt behavior (complete)

The complete RPG directory and saved-roleplay integration file passed all 351 tests (3,062 warnings, 295.69 seconds). This includes the PostgreSQL checks, the seven recovery cases, generated actions and the linked three-turn provider test. The final rerun used the original randomized seed and three workers.

```sh
DISABLE_HEAVY_STARTUP=1 python -m pytest -q \
  tldw_Server_API/tests/Chat_NEW/integration/test_roleplay_resume_completion.py \
  tldw_Server_API/tests/RPG --randomly-seed=2408190312 -n 3 --dist load --tb=short
```

Ruff passed on the five Python files, including format checks on new files and changed ranges. Bandit reported 194 pre-existing B101 assertions in the integration file and no findings on added lines. Backlog format, ID uniqueness and whitespace checks passed.
