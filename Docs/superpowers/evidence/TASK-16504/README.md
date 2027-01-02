# RPG workspace tests during cold compilation

December 16, 2026 · TASK-16503 and TASK-16504 · `codex/rpg-gameplay`

## Stage 1 — Reproduce (complete)

The [previous replay](../TASK-16502/README.md) had six failures in `RpgWorkspace.test.tsx` while Next.js compiled a fresh development build. A warm rerun passed. The failures had different immediate causes.

- The test mounted the workspace synchronously. Campaign selection, session detail, proposals and the snapshot arrive through a chain of React Query notifications. The first DOM lookup could spend its one-second budget waiting for earlier, unrelated renders. The affected targets were the note, Pier proposal and Morgan's character summary.
- The mechanics and chat cases spread ordinary input across many scheduled interaction steps. With JSDOM and the full workspace, timer delays and repeated accessibility queries accumulated against Vitest's 15 s deadline. The chat test also clicked after locating the link button without checking that the selected chat was eligible yet.
- The note test rejected the next HTTP call of any kind. Advancing the existing poll interval after arming the rejection made the GET consume the 409 and the note POST succeed. The missing alert reproduced independently of CPU load.

### Controlled timing experiment

A temporary copy of the test file wrapped the environment's `setTimeout` before each test, counted calls with a delay of exactly zero and gave just those calls a nonzero delay. Positive timeouts, polling intervals and Vitest deadlines were untouched. Both the normal and delayed runs used one worker. The copy and instrumentation were removed before the clean build. These delays test the scheduling dependency. They do not measure how long the host stalled during the original run.

| Case | Zero-delay calls before → after | Original test with delayed timers | Revised test at 650 ms | Revised test during cold build |
| --- | ---: | --- | ---: | ---: |
| Stale note | 59 → 24 | Missing field at 350 ms | 1.635 s | 0.642 s |
| Reject proposal | 41 → 22 | Missing Pier at 350 ms | 1.206 s | 0.458 s |
| Fate check | 72 → 22 | Timed out at 650 ms | 1.196 s | 0.613 s |
| PF2e check | 72 → 22 | Timed out at 650 ms | 1.242 s | 0.675 s |
| Dice and rules | 59 → 30 | Missing Morgan at 350 ms | 3.636 s | 0.411 s |
| Chat link and unlink | 91 → 42 | Timed out at 650 ms | 5.445 s | 2.062 s |

The counts are from the runs with no added delay and include calls that can overlap. At 350 ms both original mechanics tests still passed but took 13.849 and 13.662 s. The 650 ms experiment used those two cases and chat linking on the original suite, and all six on the revised suite. The final test also asserts that a second session GET occurred before the stale note submission.

## Stage 2 — Stabilize and verify (complete)

Only the workspace test fixture and cases changed. The fixture queues React Query notifications as microtasks and awaits React's `act` around the mount. It restores the default scheduler after each test. Future polls and deliberately pending HTTP responses stay under test control. Mock failures are consumed once by method and route. The affected forms use direct changes for complete field values, retain role and label lookups, and wait for chat eligibility. Rule search still submits with Enter, and the keyboard-only campaign creation path still uses user-event.

**ADR required: no.** The existing boundaries in proposed ADR-345 through ADR-347 are unchanged. There is no runtime, build configuration, model, timeout or pool change.

The first concurrent test run passed, but the CSS scan referenced the just-removed timing copy. That build was discarded. A second build started with an empty Next.js output directory and no temporary test files. The following command ran from `apps/packages/ui` while the RPG page compiled.

```sh
./node_modules/.bin/vitest run src/components/RPG src/utils/__tests__/request-timeout --maxWorkers=1
```

All 142 tests in 10 files passed in 146.97 s. The test run started at 17:04:33 Pacific, 11 s after the fresh build started. The RPG page compiled for 407.6 s. All six affected cases passed twice more during the end of the RPG build and the settings build. Those focused runs took 10.40 s and 7.70 s. The workspace alone also passed 22/22. Prettier, ESLint, scoped TypeScript diagnostics and whitespace checks passed. Bandit ran from the project environment but could not parse the TSX input. No Python source changed.

## Stage 3 — Live two-account replay (complete)

Two non-admin Chrome profiles used the isolated multi-user API and PostgreSQL 18.7 with separate auth and content databases. Both browsers displayed the default 10 s request timeout. The content pool maximum stayed at 20. The profile disabled unrelated heavy startup work as in the previous replay. No artificial delay was used. Initial concurrent authenticated campaign reads took 3.894 s and 3.744 s. Warm reads took 1.554 s and 1.692 s.

### Session reads and writes

The player submitted a public action and clicked D2 within 243 ms. Both writes returned 200 using expected sequences 17 and 18. Sable moved from C2 to D2. The following times use the start of each in-flight session GET as zero.

| Trigger | Trigger time | Poll finished | Follow-up started | Follow-up duration |
| --- | ---: | ---: | ---: | ---: |
| Player action response | 1,421 ms | 1,947 ms | 1,950 ms | 2,208 ms |
| Move response | 1,706 ms | 2,208 ms | 2,208 ms | 1,426 ms |
| GM manual refresh click | 75 ms | 1,123 ms | 1,124 ms | 869 ms |
| Player manual refresh click | 76 ms | 789 ms | 789 ms | 605 ms |

Every poll and follow-up above returned 200. The action's follow-up was the poll in flight when the move arrived. All 40 API reads in five bursts of eight, started during the GM turn, returned 200.

### Linked GM and public state

- The existing llama.cpp endpoint on port 9931 served `../../Language_Models/Qwen-38-27B/RVN-Q8_0-multilingual-mtp.gguf`. Its two inference calls took 21.140 s and 25.331 s. The companion API client used a 120 s allowance for the opening generation only. That completion took 23.233 s.
- Chrome ended its initial GM completion POST at 10.069 s. It checked the saved chat, automatically replayed the identical request and received the saved reply at 29.128 s. The receipt took 0.151 s server-side. The original two turns account for both inference calls. Chat history reached version 5, and the GM shared each reply once.
- The player reloaded and rejoined. Sable was at D2, Wick at E3, and all six public messages were present, including the brass bell narration once. Neither the private note nor the hidden token was visible. Journal paging from event 21 back to 1 and forward to 21 returned 200.
- The API checks covered owner, spectator, actor and turn permissions, a duplicate action, a deliberately stale move, a Fate check, a resource spend and condition expiry in round two. Continuing into a new session preserved the actors, board and one remaining Fate point. History started at zero with no notes, messages or inherited grants.
- Revoking the grant hid the board and action form. The former player could no longer read, post, move or replay a previously accepted move. The original session stayed at event 21.

### Measurements and cleanup

The browser observations before revocation covered 143 completed RPG requests, excluding chat completions. All returned 200, with no cancellations or missing statuses. Chrome resource timing peaked at 3.334 s. The GM made 55 session reads over 310 s and the player made 53 over 313 s. The six journal requests also completed, including both directions across the 20-entry boundary.

The API recorded 243 non-preflight RPG requests during gameplay, including the companion client and permission checks. There were 227 responses with status 200, three with 201, twelve expected 404s and one intentional 409. The longest took 4.015 s. The content pool peaked at 12 of 20 connections, with 9,375 checkouts and 9,375 returns over the isolated runtime. There were no pool errors and no waiters at shutdown.

The two test browsers, API, development server and disposable database were stopped. The original model remained available on port 9931. Screenshots of the map, narration and rejoined player are local under `output/playwright/rpg-16504/` and excluded from Git.
