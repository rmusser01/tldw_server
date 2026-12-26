# Linked GM latency and two-account replay

December 16, 2026 · TASK-16505, TASK-16507, TASK-16508 and TASK-16506 · `codex/rpg-gameplay`

## Stage 1 — Measure (complete)

The [previous replay](../TASK-16504/README.md) spent 25.331 s in llama.cpp and 27.120 s in the full API request. Chrome ended its initial request at 10.069 s. Recovery succeeded, but it required another request to read the saved receipt.

The same llama.cpp server on port 9931 advertised a template with an `enable_thinking` switch. A short synthetic prompt already contained `/no_think`. Text alone yielded 178 completion tokens and took 20.216 s. With the per-request template switch off, the same input yielded 22 completion tokens and took 3.695 s. Neither call reused a prompt prefix.

A separate linked test campaign used the real GM prompt builder, rules lookup, committed state, character template, model and persistence path. The 50.050 s completion included a 48.474 s model request. Of 726 prompt tokens, 155 were cached. Prefill took 4.155 s and decoding 506 tokens took 43.817 s. The model returned 2,129 characters of hidden reasoning and only 83 visible characters. Only lengths and aggregate timings were used to diagnose the hidden output.

| Model experiment | Cached tokens | Prompt tokens | Output tokens | Model elapsed | Outcome |
| --- | ---: | ---: | ---: | ---: | --- |
| Original linked prompt | 155 | 726 | 506 | 48.474 s | Missing events |
| Direct template, original prompt | 0 | 690 | 26 | 5.998 s | Missing events |
| Direct template, original prompt | 0 | 690 | 29 | 6.231 s | Missing events |
| Direct template, revised prompt | 0 | 690 | 33 | 6.522 s | Both fields |
| Direct template, revised prompt | 0 | 690 | 36 | 6.958 s | Both fields |

For the four uncached comparisons, the local client reused the synthetic provider messages, model, temperature, output limit and non-streaming mode. The last two used the updated GM instructions with the same action, state and rule excerpts. These measurements establish the cost of hidden generation on this model. They cannot guarantee a deadline for every prompt or system load.

## Stage 2 — Correct and verify (complete)

- The server passes `chat_template_kwargs.enable_thinking=false` for llama.cpp only when preparing explicit RPG context. Ordinary character turns, including those using the same linked chat without a session ID, retain the model defaults. No prompt text, credentials, or model names are used to select this option. Other providers receive no new setting.
- TASK-16507 tracks the missing `events` field found during the comparison. The GM instructions end with a complete example of a conclusion without changes. The same strict parser continues to require the array and reject malformed proposals. The GM still reviews proposed changes before applying them.
- The HTTP regression failed on the missing template option before the fix. Both prompt tests failed when the last example was an individual proposal. After the fixes 12 backend integration tests and 145 frontend tests passed, including recovery, version checks and the ordinary request timeout tests.
- Scoped ESLint, Prettier, TypeScript diagnostics, Ruff lint and whitespace checks passed. Ruff's file-wide formatting check identified existing hunks outside the changed lines. The Bandit scan had no production findings. After marking the new test assertions as test-only, the integration test file had 194 existing B101 findings on pytest assertions. No findings were on changed lines.

**ADR required: no.** The existing provider extension mechanism and proposed [ADR-346](../../../ADR/346-rpg-roleplay-link.md) and [ADR-347](../../../ADR/347-rpg-explicit-party-projection.md) cover this change. The API, saved-turn identity, explicit context and publication rules are unchanged.

## Stage 3 — Route generation requests (complete)

On the first replay with direct generation, the opening API turn returned in 8.705 s. The browser turn took 24.359 s at the API. Processing 783 uncached prompt tokens alone took 13.869 s. Generating 28 output tokens took 2.190 s, without hidden reasoning. The provider request took 22.879 s overall. Its timing fields do not explain all the elapsed time. Chrome aborted at 10.026 s and recovered the saved reply using the original receipt at 27.645 s.

The WebUI already has a separate timeout for chat generation. The request resolver recognized `/api/v1/chat/completions` but missed `/api/v1/chats/{id}/complete-v2`. TASK-16508 added the exact saved character route to the existing chat policy. This applies to all character completions on that route. A caller override still wins, then the configured chat timeout, then a configured general timeout, then the generation default. Session reads, input appends, RPG writes and similarly named paths are unaffected. The original matching-tail recovery still applies on a genuine timeout.

Three regression tests reproduced 10,000 ms instead of the configured 75,000 ms. The final selection passed 273 tests across 12 frontend files, including 20 timeout tests, the RPG suite, chat mutations and model outcome handling. ESLint, scoped TypeScript and whitespace checks passed.

## Stage 4 — Replay (complete)

Two fresh Chrome profiles used the two non-admin accounts and a fresh campaign on the same isolated API with separate PostgreSQL 18.7 auth and content databases. The original llama.cpp model on port 9931 was `../../Language_Models/Qwen-38-27B/RVN-Q8_0-multilingual-mtp.gguf`. Both settings screens showed the unchanged balanced preset of 10 s for ordinary requests and 120 s for chat. The companion client used a 10 s timeout during the final replay. The earlier diagnostic recording allowed 120 s so it could measure the original server response. Pool capacity was 20. The isolated server skipped unrelated heavy startup tasks. No artificial delays were added.

### GM timing

| Turn | Prompt tokens (cached) | Output tokens | Prompt processing | Decoding | Model request | API | Browser POST |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Opening weather, companion client | 413 (409) | 23 | 0.107 s | 2.348 s | 2.522 s | 3.629 s | — |
| Lantern, Chrome with concurrent reads | 786 (0) | 27 | 9.968 s | 1.556 s | 11.552 s | 12.555 s | 12.626 s |
| Private follow-up, ordinary polling | 1,171 (183) | 22 | 10.621 s | 1.071 s | 16.715 s | 18.561 s | 18.587 s |

The Chrome measurements from clicking Send through receiving the reply, including preparing the turn and appending the saved input, were 13.769 s and 25.374 s. Both completions exceeded ten seconds. Neither was canceled, neither needed a retry and neither reported hidden reasoning. Each turn produced one input, one inference and one saved reply. Chat history advanced to version 7. TASK-16509 tracks the remaining cost of processing growing history. Keeping all context and using the existing model does not guarantee a sub-ten-second reply.

### Multiplayer and resource checks

- The player sent an action and clicked D2 within 86 ms. Both writes returned 200 at the correct versions. Across more than five minutes the GM and player recorded 62 and 59 session reads, with no failed or canceled reads. Both refresh clicks occurred during active polls. The follow-ups started 1 ms after each poll finished. All six journal reads, including paging back to event 1 and forward to 21, completed.
- Chrome resource timing recorded 161 ordinary RPG requests with status 200 before revocation, peaking at 3.246 s. Playwright independently captured 160 completed requests at its earlier sample. These are overlapping measurements. Five bursts of eight API reads also returned 200.
- The GM published two replies once each. The third stayed private. After reload and rejoin, the player saw six table messages, Sable at D2 and Wick at E3, without the private reply, note or hidden token. Spectator, actor, turn, duplicate and stale-write checks passed. The encounter included a Fate check, resource spend, condition expiry and a second round.
- A continuation carried the actors, board and one remaining Fate point into an empty history with no table messages, notes or inherited grant. Revocation removed the original board and controls. Further reads, writes and replay of an earlier move were denied without changing event 21.
- The final campaign produced 263 non-preflight RPG API requests. There were 247 responses with status 200, three with 201, twelve expected 404s and one deliberate stale 409. There were no 5xx responses. Across the restarted API process, including the first replay, the content pool peaked at 13 of 20 with 15,824 checkouts and 15,824 returns, no pool errors and no waiters at shutdown.

During initial setup, concurrent compilation and test startup coincided with a 14.329 s auth read that outlasted the test client. The next read completed in 0.779 s. The first replay's development page recompile also exceeded Playwright's navigation wait. Both pages finished loading. An attempt to archive that diagnostic campaign after revocation received a version conflict and succeeded after reading the new version. These setup events are separate from the final campaign measurements.

The temporary browsers, development server, API and database were stopped. The original model remained available. Local screenshots are under `output/playwright/rpg-16506/` and excluded from Git.
