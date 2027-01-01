# Watchlists Smart Folders release and recovery

Use this checklist with the [HTTP contract](../API-related/Watchlists_API.md#smart-folders),
[read-state rules](../Design/Watchlists_Smart_Folder_Read_State.md) and
[upgrade and restore procedure](../Operations/Watchlists_Migration_Notes.md#smart-folder-upgrade-and-recovery).
Keep `WATCHLISTS_SMART_FOLDER_USERS` empty on the serving system throughout rehearsal.

## Repeat browser acceptance

Use an isolated checkout with the project Python environment, Bun dependencies and
Playwright Chromium installed. Start with free loopback ports 38621 and 38622. Use
three PowerShell terminals in the repository root. In **each terminal** run this
process-local setup with the fake test key. Keep real credentials and deployment
settings out of the test environment.

```powershell
$env:TLDW_WEB_URL = "http://localhost:38621"
$env:TLDW_SERVER_URL = "http://127.0.0.1:38622"
$env:TLDW_WEB_AUTOSTART = "false"
$env:TLDW_E2E_ALLOW_OFFLINE = "0"
$env:NEXT_PUBLIC_API_URL = $env:TLDW_SERVER_URL
$env:NEXT_PUBLIC_TLDW_DEPLOYMENT_MODE = "advanced"
$env:NEXT_TELEMETRY_DISABLED = "1"
$env:TLDW_API_KEY = "THIS-IS-A-SECURE-KEY-123-FAKE-KEY"
$env:NEXT_PUBLIC_X_API_KEY = $env:TLDW_API_KEY
$env:NEXT_PUBLIC_API_BEARER = ""
$env:TLDW_E2E_API_KEY = $env:TLDW_API_KEY
```

1. In terminal one start the synthetic API. This test-only process creates an isolated
   SQLite profile and authenticates requests as synthetic owner 15515. It mounts the
   Watchlists, Items and Reading routers and runs the Smart Folder Jobs worker in the
   application lifespan. Test mode otherwise suppresses the normal pollers. Poll
   payloads are synthetic and the embedding transport simulates one outage. Folder,
   reading and filing decisions persist in the temporary stores.

   ```powershell
   . .\.venv\Scripts\Activate.ps1
   python -m tldw_Server_API.tests.Watchlists.smart_folder_browser --port 38622
   ```

2. In terminal two start Next.js. Leave it running between profiles.

   ```powershell
   Set-Location apps/tldw-frontend
   node node_modules/next/dist/bin/next dev -H 127.0.0.1 -p 38621
   ```

3. In terminal three verify the fixture before opening the reader. Warm both routes
   so cold compilation finishes before the browser clock starts.

   ```powershell
   $server = Invoke-RestMethod "$env:TLDW_SERVER_URL/"
   if ($server.version -ne "smart-folder-browser") { throw "Wrong API" }
   $server.fixture.profile
   Invoke-WebRequest "$env:TLDW_WEB_URL/watchlists" -UseBasicParsing | Out-Null
   Invoke-WebRequest "$env:TLDW_WEB_URL/collections" -UseBasicParsing | Out-Null
   bun run --cwd apps/tldw-frontend playwright test e2e/workflows/watchlists-smart-folders.spec.ts --project=chromium
   ```

4. Expect `fresh` and three passing tests. Save the results and inspect
   `group-keyboard.png` and `narrow-reader.png` under the Playwright output directory
   before starting another run. Use Ctrl+C in terminal one to stop the fixture and
   wait for its temporary profile to close. Start the migrated profile in its place.

   ```powershell
   python -m tldw_Server_API.tests.Watchlists.smart_folder_browser --port 38622 --migrated
   ```

5. In terminal three verify the profile and run both suites.

   ```powershell
   $server = Invoke-RestMethod "$env:TLDW_SERVER_URL/"
   if ($server.version -ne "smart-folder-browser" -or $server.fixture.profile -ne "migrated") { throw "Wrong fixture" }
   bun run --cwd apps/tldw-frontend playwright test e2e/workflows/watchlists-items.spec.ts e2e/workflows/watchlists-smart-folders.spec.ts --project=chromium
   ```

   Expect six passes and no skips. The migrated case checks a reviewed archive row
   with legacy read provenance. Stop both servers with Ctrl+C in their terminals.
   For any rerun, start a **new** API process. The scenarios change state and consume
   the simulated outage. Never mount the helper or its shutdown route in a deployment.

## Reader evidence

- [ ] In **Astronomy desk**, a Saved View retains its own filters. A folder for
  “Orbit” previews copies from A and B, counts one unread group and displays the
  original URLs. Space expands the group. J and K move visible focus between rows.
- [ ] Confirm two feed entries and one Collections article. A and B become read.
  C and the independent folder stay unread. Reload, interrupt one page response,
  then use **Refresh** to recover. Review A alone. B still prompts the report warning.
- [ ] Explicit Collections detail and bulk decisions show all three verified copies.
  Watchlists-only mode isolates both directions. Switching back leaves existing
  differences intact.
- [ ] At 390 × 844, the global editor starts with all sources. Navigation and the
  reader fit. Change and remove a copy exception, check focus, pause each mode,
  then resume. An existing match stays unread until the separate complete preview
  and explicit filing confirmation. Inspect the batch and undo it before deleting.
- [ ] Verify zero provider calls before permission. After simulated failure, retry
  recovers matches. Revoke access and rebuild. Prior results remain visible with
  **Awaiting permission** and the request count remains unchanged.

## Current integration limits

Keep `WATCHLISTS_SMART_FOLDER_USERS` empty until the target installation passes the
release checks. Run the 50,000-entry cancellation, restart and rebuild test on
the target database with representative storage. After both reordered arrivals
and a clean rebuild, measure 30 pages of 50 groups. Check that page p95 is below
500 ms and badge p95 is below 250 ms, with at most eight reads per page. See
the [verification record](../superpowers/plans/2026-12-30-watchlists-smart-folders.md#release-follow-up-for-pr-6129).

If first publication stalls on PostgreSQL, inspect the plan for repeated scans
of the full article table or repeated aggregation of the same conflicts.
Inspect pending entries before retrying a rebuild. Never treat a timeout as
permission to publish a partial set or mark a historical match read.

For a saved rebuild or incremental scan, the worker can discard one uncommitted
page per claim and retry from the last committed cursor. This applies only to a
single literal text comparison when the thread lost at least 100 ms off CPU and
used less than 100 ms of CPU. The worker rechecks the owner, lease and current
inputs. It never accepts a late comparison. A retry can repeat work on up to
200 entries. The 100 ms wall deadline and 25 ms regex limit remain in effect.

Previews, samples, regex, phrase, compound and vector rules cannot use this
recovery path. A missing CPU clock or another timeout leaves the ordinary
pending result in place. For an `evaluation_pending` operation, check host load
and rule cost before using Retry. The last publication remains available.

A change to an approved model or its input fields invalidates the prior permission.
A provider may silently change the model behind an unchanged identifier. Pin model
versions where possible. Pause automatic filing before changing a local model or
remote alias, then preview and review historical candidates before resuming.

## Release checklist

- [ ] Record the build, test results, skips and known baseline failures. Run the
  [release checks](../superpowers/plans/2026-12-30-watchlists-smart-folders.md#release-checks)
  including backend, worker lifecycle, UI, accessibility, scale, type, lint,
  coverage, security and both browser profiles. Repeat the migration rehearsals
  on the deployment backend. Use the project's PostgreSQL fixture. A skip leaves
  that backend unverified.
- [ ] Drain old writers. Rehearse restoring coordinated backups of Watchlists,
  Collections and Jobs in isolation. Record per-owner counts, ambiguous links,
  checkpoints and permission status. Retain pending deliveries and newer decisions.
- [ ] Verify both migration checkpoints, reconciled deliveries and pending read
  operations across two restarts. Compare read-only projections and counts with
  retained source entries. Keep unresolved links out of propagation. Investigate any
  unexpected delta before proceeding.
- [ ] After release approval, enable access one ready owner at a time. Verify
  capabilities, a page and badge counts, then an explicit Unified decision.
  Start with deterministic rules and exact grouping. Check Jobs progress. Keep
  automatic filing and remote processing subject to separate opt-ins.

## Incident response

| Symptom | Action |
| --- | --- |
| Stale selection or HTTP 409 | Refresh the entry, group or draft and its versions. Reopen the confirmation with current targets. For a lost acknowledgement, retry the same operation ID with the same command. |
| Missing page or incorrect count | Preserve the operation ID, revision and aggregate counts. Pause processing while investigating. Check membership, scope, retained entries and Jobs progress. Resume and rebuild without filing. Verify the resulting page and badge. |
| Linked decision pending | Check store availability and the verified link. Resume read recovery with the existing operation IDs. Verify the latest explicit decision and independent review flags. Never infer a link from a URL. |
| Unintended filing | Pause automatic filing. Inspect affected batches. Compare recorded skips with current undo eligibility. Review pending writes, newer manual decisions and other contributions before targeted undo. Refresh the batch to see any skips recorded during undo. Keep the folder until undo finishes. |
| Provider outage or wrong authorization | Revoke unsafe access first and verify dispatch stops. Keep existing matches available. Check the provider identity, endpoint and approved fields before seeking new permission. Retry only authorized work. |

For rollback, disable new writes and fence workers before switching builds. Preserve
the decision history, additive schema and pending work. Keep older readers read-only.
Follow [Stop and restore](../Operations/Watchlists_Migration_Notes.md#stop-and-restore)
with matching backups in isolation. Reconcile newer decisions and withdrawn grants
before reopening any writer. Never replay old permissions or overwrite newer choices.
