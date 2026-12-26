# Research Radar integrated deployment and accessibility record

**Initial decision — HOLD. Pilot paused.** Copy this record into private deployment notes for each immutable candidate. Leave unobserved rows open. Use separate results for single-user API key and multi-user JWT modes. Passing a fixture never starts a pilot.

Record the revision, date, operator, isolated target label, schema versions, content backend, frontend build, OS, browser, assistive technology versions and an opaque evidence reference. Keep credentials, logs, recordings, queries and participant identifiers out of the repository. Use synthetic papers and temporary accounts. Disable real outbound delivery and paid calls. Keep the private pilot worksheet outside the deployment.

## 1. Local qualification

Activate the project environment, export `PYTHONPATH="$PWD"` from the repository root and run the following.

```sh
python -m pytest -q -ra \
  tldw_Server_API/tests/ChromaDB/unit/test_manager_finalization.py \
  tldw_Server_API/tests/ChromaDB/integration/test_chromadb_integration.py::TestChromaDBManagerIntegration::test_manager_can_reopen_persistent_store_after_final_close \
  tldw_Server_API/tests/Watchlists/test_radar_integrated.py \
  tldw_Server_API/tests/Watchlists/test_radar_{scheduler,runs,briefing,health,delivery,cards,workspace,handoff_api}.py \
  tldw_Server_API/tests/Research/test_radar_pilot.py
```

The [integrated check](../../tldw_Server_API/tests/Watchlists/test_radar_integrated.py) uses the recurring scheduler, SQLite queue, Radar handler, Watchlists and Collections. A fake upstream and a fixed clock let it exercise duplicate dispatch and handler replay without contacting a provider. The test claims the queued task explicitly. Timers, worker startup, real authentication, PostgreSQL and delivery require separate evidence.

Run the [local browser fixture](research_radar.md#rehearsal-and-promotion). For a focused pass add `--grep "keyboard handoff"` to the Playwright command. Restart the fixture with fresh data between account modes. The fixture substitutes principals and upstreams. Never point the test or its fixture keys at a real deployment.

## 2. Integrated deployment

Use a clean isolated deployment of the candidate with its normal startup and authentication paths. The fixture's `TEST_MODE=1` disables normal maintenance defaults. Leave test mode off here. Before enabling the candidate, deny outbound network access except to the approved controlled services. Use an isolated provider fixture or recorded transport. If unavailable, leave provider-dependent rows open. Do not substitute a live search.

Before scheduling, compare the **resolved** Scheduler, recurring schedule, Jobs and per-owner content paths across processes. In SQLite deployments, set the same absolute `JOBS_DB_PATH` for the dispatcher and poller. A SQLite `JOBS_DB_URL` alone does not select the file in [JobManager](../../tldw_Server_API/app/core/Jobs/manager.py). Separate working directories can otherwise produce independent queues. Keep all paths under the isolated deployment root. For PostgreSQL compare the database and schema identifiers without recording connection strings.

Count a manual baseline separately from scheduled runs. Inspect the scheduled run's briefing receipt and artifact. A successful baseline can have no briefing occurrence. Verify the owner can read the paper and claim and the second account receives no evidence. The latest-briefing response can be HTTP 200 with a null body for an account with no matching briefing.

| Required evidence | Single | Multi |
| --- | --- | --- |
| Record build IDs for web, API, recurring producer, Scheduler workers, Jobs, maintenance, delivery and Media indexing. Check that each reads the intended isolated stores. | Open | Open |
| With Radar off, cold-backup and restore legacy catalogs. Start readers first. Read the old briefing and observe a scheduled RSS ingestion. Verify the academic route is unavailable. | Open | Open |
| Check the same continuation secret version on each process without printing the key. Enable only core Radar on this isolated target. Authenticate and inspect `GET /api/v1/watchlists/academic/monitors`. Check optional experiments are off. | Open | Open |
| Verify `WORKFLOWS_SCHEDULER_ENABLED`, a running `research_radar_health` worker and a consumer of `watchlists_radar_v1` for `watchlist_radar_run`. A generic Watchlists worker must never consume a Radar task. | Open | Open |
| For a controlled card run verify `research_radar_cards`, Jobs domain `research_radar`, job type `radar_extract_card`, approved local target and quota. Otherwise keep extraction disabled and leave that check open. | Open | Open |
| A1–A3. Preview, confirm twice, change zone and pause/resume. Replay the [release fixtures](../Product/Research_Radar_PRD.md#release-acceptance) through the actual queue. Reconcile three works, four observations, zero repeats and one warning per missed slot. Restart during a page write. | Open | Open |
| A4–A6. Record pending age, attempts and cost. Verify each displayed claim against the original observation. Retry a permitted and a restricted handoff after 48 elapsed hours. Confirm one Media item and one authorized source. Verify text and semantic retrieval after restart. Check stderr for an unraisable Chroma exception on clean exit. | Open | Open |
| Revoke access and switch accounts. Verify the second reader cannot obtain the first reader's evidence or import receipts. Test shared retention after purge. | N/A for account switch | Open |
| Reconcile each configured channel with independent local sink receipts, including retry. Observe two actual daily slots and a restart with an authorized owner before expansion. Simulated time cannot satisfy these rows. | Open | Open |
| Roll back on the isolated target following the [runbook](research_radar.md#rollback). Confirm legacy cron still fires and Radar no longer dispatches. | Open | Open |

### Recovery and delivery checks

1. Start with a Radar monitor as the only scheduled workload. Confirm the collection queue and the separate `watchlists` delivery consumer. Use a local receiver that rejects the first recipient before accepting any message. Retry only the definite failure. Compare the accepted count with the stored receipt, then replay and check that the count stays at one.
2. Persist a queued delivery and restart before a worker claims it. Check for a consumer on the next health sweep without submitting another job. Verify the original task drains and the receiver sees no extra send.
3. Test a short shutdown inside the recurring scheduler's misfire grace separately from a producer outage. Keep the recurring producer offline for the health-only check. Verify the saved trigger, provider call count, next due time and absence of delivery for a catch-up. Repeat the scan to check for duplicate work.
4. For the rollback run supply both RSS feed and article fixtures. Verify that a real cron trigger results in an ingested item. A count of discovered links alone is insufficient.

## 3. A7 keyboard and screen reader

Use a reviewer with the platform screen reader running. On macOS enable full keyboard navigation and use VoiceOver with the chosen browser. Record the browser and screen reader versions, keyboard mode and any changed settings. Restore the reviewer's settings afterward. Use no pointer. For each row capture focus before and after, the spoken result, pass or fail and an opaque issue reference. Evaluate meaning and timing rather than exact speech.

| Action and expected behavior | Single | Multi |
| --- | --- | --- |
| Navigate from Watchlists setup to academic search, query, providers, schedule and preview. Each field has a name. Preview results and invalid combinations are announced. Cancel without creating a monitor. | Open | Open |
| From Updates, open a paper with Enter. Reach Source abstract, expand it and read the supporting passage. Identify the source and supporting text without relying on highlight color. | Open | Open |
| Use Shift+Tab to return to the named paper checkbox. Select with Space. Navigate to Add to Research Workspace. Confirm the dialog name and that Tab and Shift+Tab stay inside. Escape returns to the trigger and preserves the selection. | Open | Open |
| Reopen, choose a private destination and leave Download eligible full text unchecked. Verify the destination and checkbox state are announced. Submit. Have the operator drop the first response after commit. Hear the error, reach retry by keyboard and verify the destination and consent remain unchanged. | Open | Open |
| Restore connectivity and retry once. Hear the result and expand View evidence. Verify the same passage and one source. Tab to Open Research Workspace and Done. Done restores focus to the paper checkbox and clears the completed selection. | Open | Open |
| On a separate pass follow the Workspace link. Confirm the correct destination, source name, selection and actual readiness. Distinguish readable text from pending vectors. Repeat with a revoked permission and verify no private evidence is announced. | Open | Open |

If keyboard focus appears to leave the dialog, record the last confirmed control and the next observed target. Check both Tab and Shift+Tab. Distinguish the focused element in the browser, the operating system's accessibility tree and what was actually spoken. A live region or a focused container alone cannot establish that the user heard an error or its recovery. Recheck the screen reader setting after restoring it.

## 4. Decision

Record incidents, fixes and reruns for the same build. Any disclosure, missing evidence, lost work, duplicate send, unapproved spend or failed release fixture stops promotion. Keep rollout on hold with any required row open. Record the release operator and accessibility reviewer's independent decisions. Pilot enrollment, search choices and launch approval remain separate under the [pilot procedure](research_radar.md#measure-pilot-usefulness).
