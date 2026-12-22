# Research Radar Phase 4 local deployment rehearsal

21 December 2026 · TASK-17028 · [Operator procedure](research_radar.md) · [Acceptance cases](../Product/Research_Radar_PRD.md#release-acceptance)

**Decision.** Keep shared rollout on hold. Preparation of the 30-day worksheet does not constitute consent, authorization for a provider request or the first observed day.

## Environment and procedure

- Exported candidate `f5a6dbeffd4b718b48182ed69b7a591e32cbe556` into disposable local directories on macOS. The export needs the Python package roots in `pyproject.toml`, including the MCP and profile packages. Initial incomplete exports failed during import. All reported HTTP checks used the corrected export.
- Ran the candidate's FastAPI application through Uvicorn on ephemeral IPv4 loopback ports, with separate SQLite AuthNZ and per-user content catalogs per mode. Enabled Watchlists, workspaces and auth, deferred heavy startup and restricted the harness to local connections. No principal, request, permission, quota or database dependencies were replaced.
- Initialized AuthNZ through the project setup helpers and created two temporary user accounts with the user role in multi-user mode. Used form login to obtain bearer tokens. Used a fresh API key and the fixed user in single-user mode. No production accounts or data were used.
- Reused the [rehearsal seed](../../tldw_Server_API/tests/Watchlists/radar_rehearsal.py) on a fresh owner Watchlists catalog. The seed writes a synthetic retained observation, a validated claim and two simulated occurrences. Created one inactive RSS source, a private research destination and a permitted matching Media item. Kept downloads off. Disabled model spending, ranking, trends, citation watches and external paper actions.
- Read feeds, monitors, matches, exact observation and Workspace status through authenticated HTTP. Repeated the same handoff, comparing match, observation, Media and source identifiers locally. Killed the multi-user process after the confirmed transaction and started a new process against the same storage and continuation key. Tested role removal after restart and then restarted with Radar disabled.

## Observations

| Check | Observed result |
| --- | --- |
| Authentication | Both modes returned 401 for anonymous reads and 200 with valid credentials. The authenticated monitor settings exposed no enabled optional experiments. |
| Account boundaries | The second reader received 404 for another reader’s match and import, both before and after restart. Mismatching the expected account returned 412. After the first reader lost the user role, a fresh login still allowed reading but handoff returned 403. |
| Validation | Both modes rejected an unsupported provider and filter combination with 422. The count stayed at one monitor. |
| Evidence | Each mode showed one match after the two seeded occurrences. The ready card’s exact observation resolved and the claim matched the abstract at the stored offsets. |
| Retry and restart | Both modes reused the personal Media item and returned an identical receipt on repeat. The multi-user process recovered the same identifiers after abrupt termination. One source remained in each destination. |
| Readiness | The source preview returned the expected text. Metadata, extracted text, full-text search and citations were ready. Both sources reported `partially_queryable` with `chunking_pending`. Vector readiness was false. Radar accepts that state for handoff. Full indexing remains unverified. |
| Rollback | Restarting each mode with Radar disabled returned 404 for academic monitors. The authenticated legacy feed listing returned 200 and retained the inactive RSS source. This checked readability, not scheduled feed execution. |

## Supporting tests

The six Watchlists suites below covered scheduling, recovery, replay, daily selection, delivery and evidence handling. Of 74 cases, 73 passed in the first run. The PostgreSQL card replay and budget case was skipped in the sandbox and passed separately with the repository Docker fixture. All 23 offline pilot tests passed. Ruff, Bandit and fast local CI passed on the changed scope.

```sh
python -m pytest -q tldw_Server_API/tests/Watchlists/test_radar_{runs,health,cards,briefing,delivery,scheduler}.py
python -m pytest -q tldw_Server_API/tests/Research/test_radar_pilot.py
```

## Paused pilot

The [preparation tool](../../Helper_Scripts/prepare_research_radar_pilot.py) created the private, Git-ignored worksheet at `.research-radar-pilot/` in the rehearsal worktree. The directory has owner-only permissions. All 30 days are blank, all measurement fields are unknown, consent and launch approval are false and no date, scope or provider is assigned. An empty report fails validation. An existing directory is protected against a second preparation run. No monitor or automation was registered for the pilot.

## Follow-up verification · TASK-17029

The review found three gaps in the first run. The feed was created after the schema change, the process stopped after the transaction committed, and the Workspace status job read readiness flags without testing retrieval. The checks below used disposable SQLite catalogs and separate Python processes on macOS. They used pre-Radar revision `2d889eb3534` and candidate `a2dc28b385f`. No live providers, mail or pilot records were used.

| Check | Result and scope |
| --- | --- |
| Upgrade and rollback | Created an active RSS source, job, run and output using the old code. The candidate initialized the schema twice, retained the source, job scope and artifact, created a new run and found zero Radar monitors. In a second old catalog saved a scheduled job and took a cold copy after process exit. Verified a byte-identical restore. With Radar disabled, the candidate admitted the old schedule ID, cron and revision in both copies. Each pipeline run found one static RSS item and saved one collection item. The harness supplied the scheduled invocation. |
| A1 | Previewed an empty OpenAlex and arXiv fixture before registration. Confirming twice returned the same active monitor. The next occurrence matched the preview at 07:30 UTC. The manual baseline was empty. Keeping 07:30 local and changing to New York moved the October 5 occurrence to 11:30 UTC. Pause disabled the job and persisted schedule. Resume rotated its identifier. Both stale generations were rejected. The fixture ended paused. |
| A2 | Exited the collector process with code 71 immediately after writing the first arXiv observation inside the page transaction. A fresh process saw two OpenAlex works and two observations, with the prior arXiv watermark and an unfinished window. After simulated lease expiry it reclaimed the slot, cancelled the abandoned attempt and read arXiv in reverse order. The committed provider was never fetched again. Three new works had four observations. Replay returned the same run and the next simulated day produced zero new works. |
| A3 | The automated two-day outage case checked repeated health scans, one catch-up per missed slot, one OpenAlex 429 with an hour of backoff, a frozen partial briefing and a later manual recovery. No manual publication occurred. The recovered work appeared exactly once in the next two scheduled selections. Queue submission and publication were mocked. |
| A4 | The card budget and replay fixture used two observations and a one-card daily limit. Processing the first job twice made one mock gateway call, leaving one deferred card. After advancing the clock by one day the second card became ready, with zero pending and no oldest pending timestamp. This gives no deployment latency or paid cost estimate. |
| A5 retrieval | Attached a versioned synthetic paper, chunked it and a distractor locally, encoded with cached MiniLM-L6-v2 on CPU and published to persistent Chroma. After reopening, both semantic queries ranked the intended document and Media ID first. After processing, Workspace status changed from `partially_queryable` to `queryable`. Retry reused the original source and issued no second job. The harness called indexing components directly. The status job alone does not establish retrieval. A Chroma manager destructor emitted a shutdown warning after both reads and explicit context exits. |
| A5 interrupted handoff | The process exited with code 72 after committing the Workspace source and before recording the attachment receipt. A fresh process advanced the claim time by 48 hours. Another owner could not claim the pair. Two retries recovered the same Media and source IDs with one membership and no additional enqueue. This exercised the stores with a synthetic Media item and a mock job manager. It did not exercise a download or elapsed retention period. |
| A6 delivery | Sent one synthetic frozen briefing through the SMTP adapter to an ephemeral loopback receiver. Three delivery calls for that occurrence all reported success. The receiver accepted exactly one message. The user lookup, selection and queue were fixtures. No external mail was sent. Repeat with each configured channel on the target. |

**Regression findings.** A direct caller omitting the optional analysis flag could cancel an entire collection when an abstract arrived. The API already supplies a default. The storage path now treats absence as disabled. The pilot CLI previously accepted plausible measured totals next to a paused worksheet. The [worksheet check](research_radar.md#reconcile-a-completed-worksheet) now distinguishes reconciled and standalone reports. The original private files were left unchanged.

To repeat the focused fixture checks on the integrated branch, run the following from the repository root in the project environment. The interrupted-page regression raises an exception inside the transaction. The separate hard exit above was a local process experiment.

```sh
python -m pytest -q tldw_Server_API/tests/Watchlists/test_radar_runs.py tldw_Server_API/tests/Watchlists/test_radar_briefing.py tldw_Server_API/tests/Research/test_radar_pilot.py
```

The focused run passed all 58 cases. A broader run across the Radar API, store, collection, health, scheduler, briefing, delivery, cards, handoff, Workspace and pilot suites passed 178 cases. The sandbox skipped 13 PostgreSQL cases. All 13 passed separately with the repository Docker fixtures. Ruff, Bandit and fast local CI passed on the changed scope. The four private worksheet files matched their prior SHA-256 checksums. The temporary deployment and its credentials were removed.

## Shutdown and integrated preflight review · TASK-16946

The review of `1e4ff9dd3a1` reproduced the Chroma warning with cleared module globals. A closed or partially initialized manager now skips finalization, and a live manager avoids calling the SDK during interpreter shutdown. Normal closure and fallback cleanup still release the client. A separate process wrote and reopened a persistent collection, read the saved document, closed both managers and exited without an unraisable exception.

The [integrated preflight](research_radar_candidate_checks.md) now exercises preview through queued collection and a retained briefing with duplicate timer and handler invocations. Its controlled clock, upstream and explicit task claim leave actual worker startup and timing open. The keyboard check also exposed lost focus when the first response was dropped. The dialog now moves focus to progress, the error or the results. The reviewer still needs to verify spoken feedback and keyboard access on the deployed candidate.

The worksheet review found that aggregate totals could hide a missing day or a day without any scheduled slots. Reconciliation now rejects both a zero-slot day and an unexplained day without lists. No pilot data was added.

All 104 focused backend checks and 12 handoff component cases passed. Chromium passed the keyboard handoff in both fixture modes. Starting at the paper button, the test now navigates with Tab and Shift+Tab, checks focus after the lost response and successful retry, verifies the original evidence and confirms focus returns to the cleared checkbox. The broader Chroma and worksheet run had 84 passes, one legacy skip, 15 expected failures and two unexpected passes in legacy tests. Both temporary servers were stopped. The paused worksheet retained all four original checksums.

## Integrated worker run and accessibility review · TASK-17030

**Hold.** On 2026-12-21 two temporary macOS deployments ran API revision `ccce154610a5fe939850d3579ef96872fcca4c24` with Uvicorn, normal application startup, test mode off, deferred heavy initialization and separate SQLite catalogs. Each had its own temporary home, auth store, content, Scheduler, recurring schedules, Jobs and continuation secret. The producer, Scheduler consumers, health loop and Jobs poller ran inside each application. This covers in-process workers. It leaves separate hosts and rolling upgrades open.

The test harness restricted outbound Python socket connections to loopback and substituted OpenAlex, arXiv and the chat gateway with local responses. The model target was a fixture with a four-card daily ceiling and a two-card monitor limit. Delivery was unconfigured. No paid requests, messages, live searches or pilot schedules were authorized or needed.

| Observation | Single-user API key | Multi-user JWT |
| --- | --- | --- |
| Authenticated monitor list, preview, repeated confirmation, pause, zone edit and resume | HTTP 200, same monitor ID | Form login and operations returned 200, same monitor ID |
| Manual empty baseline followed by a real 19:01 UTC timer | Scheduled run started at 19:01:01 UTC | Scheduled run started at 19:01:01 UTC |
| Scheduler and health | Dedicated `watchlists_radar_v1` worker started, queue drained, health loop running | Same |
| Retained results per scheduled run | 3 works, 4 observations, 1 ready artifact with 3 selected works | Same |
| Jobs and card verification | One completed `radar_extract_card` job at 19:01:27 UTC | One completed job at 19:01:25 UTC |
| Owner readback | Match and briefing returned 200 with the original quote | Expired token returned 401. Fresh login restored both reads |
| Pause and disable | Pause returned 200 and monitor listing then returned 404 | Same |

Each mode made one synthetic model call. One claim matched the entire original abstract and two papers stayed metadata-only because the fixture omitted their abstracts. The second temporary JWT account received 404 for the other account's match. The nullable latest-briefing endpoint returned 200 without the paper title or claim. The JWT accounts had temporary administrator roles. Repeat with ordinary readers and revoked grants before signing off.

The first inspection incorrectly looked for a briefing on the manual baseline. Reading the scheduled receipt instead verified its retained file under each isolated root. The Jobs worker used the export's default `Databases/jobs.db` despite a SQLite URL override. Both databases stayed isolated. The [candidate checklist](research_radar_candidate_checks.md) now calls for verifying the effective paths. Both services exited successfully with no unraisable Chroma exception.

### A7 observations

The development UI used Next.js 16.1.4 and Chromium 145.0.7632.6 on macOS 26.5.2. Browser checks used the separate local fixture with temporary principals. The [keyboard test](../../apps/tldw-frontend/e2e/workflows/research-radar.spec.ts) passed in both modes. Escape preserved the selection and returned focus to the trigger without submitting. The lost response and retry yielded identical receipts. Tab and Shift+Tab connected the Workspace link and Done, which restored focus to the unchecked paper.

During the multi-user walkthrough the VoiceOver 10 setting was enabled temporarily and verified off again afterward. Keyboard navigation reached the named disclosure and supporting passage, the paper checkbox, private destination and unchecked download option. The accessibility tree exposed the connection error after the dropped response but identified focus as a generic container. Retry focused the ready list and the evidence control exposed the same passage. One forward sequence after expansion reached Chrome's tab controls. With VoiceOver off, reverse navigation from Done reached the Workspace link and Done restored checkbox focus.

**A7 remains open.** The VoiceOver interface timed out. Speech, announcement timing and the system's full keyboard navigation setting were not verified. The native focus sequence needs an independent retest. Include both account modes, setup and invalid preview, Workspace navigation and revoked access. Automated focus assertions cannot substitute for those observations.

### Verification and cleanup

The candidate checklist suite passed 152 tests and skipped eight when Docker was unavailable inside the sandbox. The repeat with the repository's PostgreSQL fixtures passed all 56 selected card, Workspace and handoff tests, including the eight skips. That covers 160 distinct cases across both runs. The runs reported warnings but no unraisable Chroma exception. This does not qualify a PostgreSQL worker deployment.

All 22 setup and handoff component tests passed. ESLint passed for the changed browser spec. Fast local CI passed. Bandit found no issues in the reviewed Python test and worksheet scope with test assertions excluded. No production code changed.

The test servers stopped and the four loopback ports closed. The pilot stayed paused. Its four private file checksums matched the pre-run values.

## Recovery, delivery and evidence review · TASK-17031

**Decision — hold.** These local checks used a disposable export of `f822fc1b838` with the delivery change, then added the health-worker change for the queued restart check. They exercised the recurring service, real SQLite Scheduler and workers with a temporary single-user AuthNZ account, synthetic article and discovery responses, and a loopback-only mail sink. No pilot data or external recipients were used. This was a service-level rehearsal, separate from the earlier Uvicorn qualification.

### Findings and observed outcomes on 2026-12-21

| Check | Result |
| --- | --- |
| Delivery capacity | A regression test showed that a deployment with only the Radar collector had zero consumers for the general delivery queue. Admission now ensures capacity before claiming a delivery attempt. No general worker can claim the dedicated Radar queue. |
| Restart inside cron grace | The service stopped before 20:12 UTC and restarted 24 seconds after the due time. With Radar health grace set to zero, both the scheduled and catch-up tasks reached the dedicated queue. The scheduled task won. Two tasks produced one provider fetch, one new work and one scheduled run after the baseline. The first harness assumption that this would be catch-up only was incorrect. The isolated process denied the SMTP connection and recorded failure. |
| Recovery without cron | In a separate catalog the producer stopped before 20:15 UTC. Only the Scheduler and Radar health loop restarted after the due time. One catch-up collected one work, advanced the next due time by a day and cleared the overdue state. There was no briefing. A second scan queued nothing. |
| Email rejection and retry | A real 20:14 UTC trigger started separate Radar and Watchlists workers. The SMTP receiver rejected the first recipient before accepting any data. The artifact remained ready. An explicit retry changed delivery from failed to delivered. Replaying the delivery left one accepted message for that occurrence. |
| Delivery held across restart | Worker assignments disappeared on restart even though the queued task persisted. A separate process queued an explicit retry of the earlier 20:12 failure with consumers stopped, then exited. A fresh Scheduler started with one default worker, one queued delivery and no recurring producer. The updated health sweep restored a Watchlists consumer. The queue drained to zero, delivery became delivered and a fresh receiver accepted exactly one message. |
| Radar-off rollback | The initial 20:15 RSS job found a link but failed to ingest because the offline fixture omitted its article response. After supplying both transports, the 20:17 cron job found and ingested one item. Both Radar run counts stayed unchanged. No Radar consumer started. This checks legacy scheduling with the flag off. Neither monitor was due during rollback. |

### Handoff accessibility and access

The prior browser run checked a successful expansion only. A regression test reproduced a previous quote appearing immediately on reopen without a fresh authorization decision. The dialog now discards the passage on collapse, aborts outstanding reads and checks the owner again on reopen. The disclosure identifies its controlled element. The connection alert now has an explicit accessible name. These changes do not continuously monitor grants while a passage stays open.

Both Chromium fixture modes passed the direct Tab from expanded evidence to the Workspace link and Shift+Tab back. On a second opening the browser simulated HTTP 403. The alert appeared, the old text was absent from the dialog and the disclosure retained focus. The original lost-response retry still returned the same receipt. The initial browser attempt timed out compiling the development route. Reruns used the warmed route with the original timeout.

The automated checks do not establish what VoiceOver actually speaks. The native focus observation in TASK-17030 still needs independent review. This pass did not change system accessibility settings.

The focused runs passed 89 backend cases and 22 UI component cases. ESLint, fast local CI and Bandit on the changed Python files passed. The temporary services stopped. All four private worksheet hashes were unchanged. No pilot day was recorded.

## Review and dev integration · TASK-17012

**Decision: hold.** On 2026-12-22 the TASK-17031 changes were reviewed and dev `b2cc4bcd42d` was merged into the branch. All data was synthetic. No provider, model or external recipient was contacted.

### Findings

| Finding | Result |
| --- | --- |
| Refused delivery was lost | When the worker pool was full, delivery was refused before any channel ran, but the handoff was still retired. It now stays pending. A test shows a later health sweep sends it once. |
| Queued audio had no consumer after restart | Recovery restored the collection and `watchlists` queues but not `workflows`, so audio and its dependent delivery stayed blocked. All three are now restored. |
| Radar dialogs missed a dev rule | Dev requires `watchlists-portal` on every Watchlists dialog. It was added to the five Radar dialogs. |
| Missing translations | Dev requires every Watchlists string in all 17 other languages. The 277 Radar strings were added. They are machine-written and have had no native review. |
| Extension copy out of date | The English review-changes strings were missing from the extension messages. They were synced with the repository script. |
| Refused audio | Audio refused for lack of workers was never retried, and its delivery was never queued. Fixed after these checks in [TASK-17013](#refused-briefing-audio--task-17013). |

### Checks on the merged code

| Check | Result |
| --- | --- |
| Radar release suites | 575 passed |
| Other Watchlists tests | 1,200 passed, 4 failed, 5 skipped. The same four fail on an unmodified export of the dev revision. |
| Other backend tests changed by the branch, and the API contract | 230 passed |
| Watchlists UI | Every test passed at least once. Under heavy load five hit their own time limits and passed when repeated, two of them only with a longer limit. |
| Browser workflow, Chromium | 7 of 7 passed in each authentication mode |
| Type check | No errors when reading this checkout's API types. The shared `node_modules` link points at another checkout and reports two false errors. |
| ruff and mypy ratchets, Bandit, shared UI lint | No new findings |

The four dev failures are `test_output_with_broken_template`, `test_spool_write_failure_closes_cursor_and_tempfile_before_response`, `test_large_export_bounds_memory_and_releases_spool_on_disconnect` and `test_legacy_for_user_still_initializes_storage`.

The repository's PostgreSQL fixtures used a local server that was already running, and no Radar case was skipped. This does not qualify a PostgreSQL worker deployment.

### Numbers changed on 2026-12-22

Other open pull requests or local branches also used 17 of this branch's task numbers and all six of its proposed ADR numbers (TASK-17055). The Radar copies now have new ones. TASK-16946, TASK-17012 and TASK-17013 did not clash and are unchanged.

Commits on this branch before the change use the old numbers. The table applies to Radar only, because each old number now belongs to other work.

| Old number | New number |
| --- | --- |
| TASK-16928 | TASK-17015 |
| TASK-16929 | TASK-17016 |
| TASK-16930 | TASK-17017 |
| TASK-16933 | TASK-17018 |
| TASK-16935 | TASK-17019 |
| TASK-16936, then TASK-17020 | TASK-17054 |
| TASK-16937 | TASK-17021 |
| TASK-16938 | TASK-17022 |
| TASK-16939 | TASK-17023 |
| TASK-16940 | TASK-17024 |
| TASK-16941 | TASK-17025 |
| TASK-16942 | TASK-17026 |
| TASK-16943 | TASK-17027 |
| TASK-16944 | TASK-17028 |
| TASK-16945 | TASK-17029 |
| TASK-16952 | TASK-17030 |
| TASK-16953 | TASK-17031 |
| ADR-343 | ADR-352 |
| ADR-344 | ADR-353 |
| ADR-345 | ADR-354 |
| ADR-346 | ADR-355 |
| ADR-347 | ADR-356 |
| ADR-348 | ADR-357 |

The scan read every file of all 760 open pull requests, plus dev and the local worktrees. Repeat it just before merging, because another pull request can still take one of these numbers first.

The pilot stayed paused, with consent and launch approval unset. The test servers were stopped and their ports closed.

## Refused briefing audio · TASK-17013

A test with a full worker pool reproduced the gap: the report was saved, the audio was refused, and later health sweeps did nothing. The handoff now stays pending. Once there is capacity, a sweep queues the audio once and then the delivery that depends on it, using the same saved report.

Only a refusal before submission is retried. An uncertain submission, a missing voice configuration and a provider error still wait for an explicit stage retry. Tests cover each case. Retries continue about every ten minutes for as long as no worker is available.

The 23 test files that use the changed modules passed 524 tests, with one skipped because it needs live ingestion. Static checks and Bandit found nothing new.

## Design review · TASK-17053

The owner approved ADRs 352–357 and accepted the machine-written translations on 2026-12-22, and asked for a design review first. It found 13 problems, all with Radar off, so no reader was affected. Each fix has a test that failed before the change:

- **Collection.** Papers indexed late were missed, one untitled record or a changing result count blocked later pages, and an arXiv preprint reported by OpenAlex counted twice. A provider's new update date repeated paid analysis.
- **Briefings and cards.** An interrupted run lost that day's briefing, briefings were sent before their analysis, a short model outage failed many cards, and a record without an abstract could hide a finished analysis. The card query on SQLite read every link for each paper.
- **Handoff.** Saving an analysis or deleting the Media copy left a paper refused for good, with a misleading access message.
- **Trends and ranking.** The partly collected last day looked like a decline, and the reader's own copies of tested papers raised the ranking score.

TASK-17033 and TASK-17041 to TASK-17052 hold the smaller findings.

| Check on 2026-12-22 | Result |
| --- | --- |
| Radar backend suites, PostgreSQL cases included | All passed. One PostgreSQL case first hit the 300-second limit while the machine was busy and passed with a longer one. |
| Discovery suites | All passed, except that one executor test failed once and its run stalled. The 284 executor tests then passed twice on their own. The executor is the same as on dev. |
| Watchlists API and scheduler suites that use the changed endpoint | 145 passed |
| Radar UI and translation tests | 292 passed, 1 timed out under load and passed alone with a longer limit |
| Card query on SQLite, all cards of 1,500 papers | 69 seconds with the old index, 2 seconds with the new one |
| ruff, mypy, guards and Bandit | No new findings |

CI's type check had failed on the previous push. It runs without the application's dependencies, so four findings did not show locally. They are fixed and were checked with `mypy --no-site-packages`.

## Code review and default · TASK-17731

On 2026-12-22 the owner asked for an independent code review and for Radar to be on by default. Two reviewers read the backend and the UI at `a0d3403f343`. They found one critical problem, which only matters with Radar on for everyone:

- **Critical.** The once-a-minute health sweep opened a lasting store for every account and thread. With 40 accounts, none using Radar, and a limit of 1,024 open files, the server failed on the fourth sweep. Idle accounts are now probed through a connection that is closed again. The same setup stays at 167 open files over six sweeps.
- **Collection.** arXiv searched for the exact phrase. An outage at the scheduled minute lost that day's briefing. A full worker pool used up the recovery attempts.
- **Card counts.** Opening Updates with 6,000 papers took 25 seconds. It now takes 1.8 seconds, or none without analysis.
- **UI.** Preview gave up before slow providers could answer. A monitor saved without a model kept a zero card budget. A failed load hid paper monitors without a message. The latest briefing offered "Run now" for paper briefings, which a manual check never makes. Deleted monitors stayed in Briefing.

TASK-17732 holds the remaining review findings. TASK-17733 covers settings reads and function sizes that exceed two ratchets already red on dev.

| Check on 2026-12-22, after the fixes | Result |
| --- | --- |
| Radar backend suites, PostgreSQL cases included | All passed after two reruns. One test expected the next day to run while a failed day was still due, and now follows the retries. One property test hit its speed check on the busy machine and passed alone. |
| Discovery and arXiv suites | 930 passed |
| Startup and worker suites | 7 failed. All 7 fail the same way on an unmodified export of the base dev revision. |
| Import layering | This branch's one new upward import was removed. The other problems are already on dev. |
| Watchlists UI tests | 392 passed, 17 hit time limits under load. The three affected files then passed in full (87 tests) with longer limits. |
| ruff, mypy, guards and Bandit | No new findings |

## Still required before expansion

Use a new [candidate decision record](research_radar.md#first-release-decision-record) on the integrated build. The local checks above complement the existing fixture runs.

- **A1–A3.** Repeat upgrade and rollback on the intended deployment in both modes. Include a restart during a page write, a due Radar monitor during rollback and a two-day outage with one rate-limited provider. Observe two actual daily slots with a consenting owner. The short local slots used separate synthetic monitors.
- **A4–A6.** Rehearse a real 48-hour return, permitted and restricted imports and independently reconciled delivery with the candidate's configured workers. Verify full source processing, queue age and card retry under quota. Repeat on the target PostgreSQL deployment if applicable. The HTTP rehearsal used existing Media, synthetic evidence and SQLite.
- **A7.** Have an accessibility reviewer check spoken alerts, tab order with evidence open, setup validation, destination readiness and revoked access in both modes. Browser fixtures do not provide independent sign-off.
- **Pilot.** Obtain explicit opt-in, withdrawal instructions, approved dated searches spanning two disciplines, provider and cost authorization, local time and time zone. Record a separate launch decision before any live preview or schedule. No real-world performance or cost conclusions follow from this run.
