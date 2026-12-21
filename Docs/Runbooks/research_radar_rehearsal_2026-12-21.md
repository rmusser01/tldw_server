# Research Radar Phase 4 local deployment rehearsal

21 December 2026 · TASK-16944 · [Operator procedure](research_radar.md) · [Acceptance cases](../Product/Research_Radar_PRD.md#release-acceptance)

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

## Follow-up verification · TASK-16945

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

## Still required before expansion

Use a new [candidate decision record](research_radar.md#first-release-decision-record) on the integrated build. The local checks above complement the existing fixture runs.

- **A1–A3.** Repeat upgrade and rollback with the integrated API, producer, queue and worker versions in both authentication modes. Verify a legacy cron firing, a time-zone edit and pause/resume. Observe two actual daily slots, missed-slot recovery and a worker restart. Reconcile provider totals on the target. Local service invocation and simulated time cannot establish deployed scheduler behavior.
- **A4–A6.** Rehearse a real 48-hour return, permitted and restricted imports and independently reconciled delivery with the candidate's configured workers. Verify full source processing, queue age and card retry under quota. Repeat on the target PostgreSQL deployment if applicable. The HTTP rehearsal used existing Media, synthetic evidence and SQLite.
- **A7.** Perform the keyboard and screen-reader walkthrough with an accessibility reviewer. Earlier automated Chromium runs covered keyboard behavior with fixture principals.
- **Pilot.** Obtain explicit opt-in, withdrawal instructions, approved dated searches spanning two disciplines, provider and cost authorization, local time and time zone. Record a separate launch decision before any live preview or schedule. No real-world performance or cost conclusions follow from this run.
