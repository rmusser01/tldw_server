# Watchlists Migration Notes

Status: Current guidance for moving legacy subscriptions-style workflows to Watchlists.

## Summary

- A dedicated migration CLI is not required.
- Use Watchlists source import/export and job filters for migration and reconciliation.
- Treat legacy "subscriptions" concepts as Watchlists sources and scheduled jobs.

## Recommended Migration Path

1. Export source lists from the legacy environment to OPML where possible.
2. Import sources with `POST /api/v1/watchlists/sources/import`.
3. Re-create inclusion/exclusion behavior with Watchlists job filters.
4. Validate results in Watchlists runs history and item views before cutover.

## Notes

- YouTube source URLs follow the Watchlists normalization and validation rules documented in the Watchlists product docs and API docs.
- For environments with no prior subscriptions data, start directly with Watchlists sources + filters.

## Smart Folder upgrade and recovery

Keep `WATCHLISTS_SMART_FOLDER_USERS` empty throughout the rehearsal. This section covers
existing Watchlists and Collections data. OPML alone cannot restore decisions, identities,
reader state or Jobs. No new migration CLI is required.

### Repeat the checks

Use disposable data on the target class of hardware. From the repository root in PowerShell run

```powershell
. .\.venv\Scripts\Activate.ps1
$tests = "tldw_Server_API/tests/Watchlists"
python -m pytest -q -rP --show-capture=stdout "$tests/test_folder_recovery.py"
python -m pytest -q "$tests/test_watchlists_scale_load_api.py"
python -m pytest -q -rsP --show-capture=stdout "$tests/test_watchlists_postgres_integration.py"
```

The SQLite rehearsals bind both the scale seed and API to the same temporary
Watchlists store and use private Jobs files. Use the project's
`isolated_test_environment` for PostgreSQL. It provisions a disposable
database on the configured test cluster or attempts Docker. A skip leaves PostgreSQL
unverified. Require a successful run on the deployment backend before cutover.

### Upgrade one owner

1. Inventory active writers, including API processes, polling and WebSub receivers,
   content workers and Jobs consumers. Drain them together. Take coordinated,
   restorable backups of Watchlists, Collections and Jobs at the same boundary.
   Use a consistent SQLite backup including committed WAL changes, or a transactionally
   consistent PostgreSQL backup. Record the build, account mapping and last accepted
   deliveries. Validate restoration in isolation before changing the serving stores.
2. Record per-owner source identities, retained entry and linked article counts, unresolved
   items, read, review and briefing flags, exceptions, personal Collections state and
   dismissed alerts. Check another owner's totals separately. Keep article text and
   provider credentials out of the migration log.
3. Replace all old writers together. Opening the owner's Watchlists and Collections stores
   installs the versioned schema. Only migration-aware writers may resume legacy routes
   during backfill. Keep folder work, remote calls and automatic filing disabled.
4. Check `GET /api/v1/watchlists/reader-upgrade` before resuming monitors. Have the owner
   inspect the candidate source-to-group and source-to-Watchlist links. Bind only verified
   pairs. Discard wrong associations and acknowledge the count of read-only historical
   Updates after review. The [API guide](../API-related/Watchlists_API.md#reconcile-a-pre-reader-installation)
   describes the requests. Recheck `blocked` for each owner.
   Run the content worker's delivery recovery. It opens both stores for the same owner and
   calls `DeliveryService.recover(limit=100)` on startup and every 60 seconds. Each pass
   first calls `migrate(limit=100)`. Inspect `folder_reader_ready(db)` for the combined check or `reader_ready(db)` and
   `DeliveryRepository(db, None).migrated()` separately. A zero recovery count can mean
   that migration is still running. Resume the same worker after interruption. Preserve
   staged push receipts and each monitor's decision.
5. Wait for both checks, then verify pending deliveries drain. Reading recovery calls
   `ReadingSync.retry_pending(100)` for the same owner. Repair an unavailable store and
   resume recovery with the existing operation IDs. Confirm the newest explicit choice
   won and no read set review. Inspect unresolved provenance without attaching records by
   integer ID or shared URL. Reconcile the baseline, allowing for captured arrivals,
   deliberate edits and configured retention. Repeat the checks after a second restart.
6. Hold cutover on unexpected differences, pending failures or unverified release gates.
   Once the owner is separately approved, the dedicated folder worker reconciles up to
   100 pending operations per pass. Verify progress and one reader page against the
   retained entries. A rebuild, resumed job or migration supplies no consent for remote
   processing or historical filing.

### Stop and restore

1. Remove folder access for the affected owner. Stop and drain all writers and request
   senders again. Preserve the failed stores and any newer accepted changes for
   reconciliation. Do not clear checkpoints or manually mark work complete.
2. Restore the matching Watchlists, Collections and Jobs backups into isolation.
   Verify owner identities and the baseline before switching back. Keep workers stopped
   until newer decisions, expired records, invalidated work and withdrawn permissions
   have been reconciled. A backup can contain an obsolete grant or lease.
3. For a rollback to the earlier build, use its matching pre-upgrade stores and keep
   folder work disabled. For a forward recovery, reopen the upgraded stores and repeat
   steps 4–6. Never run old writers against an upgraded owner. Verify a second restart
   changes no counts and creates no duplicate decisions.

### Rehearsal results and limits

The SQLite rehearsal used two owners and four legacy entries. Rolling back the schema
savepoint preserved all four rows and both dismissed alerts. The test interrupted
backfill before readiness and again after readiness, then resumed twice. One owner had
two source UIDs, two unresolved legacy outcomes, one accepted occurrence with one
article link and one filtered diagnostic. The two monitors retained opposite decisions.
One historical Collections record remained unresolved with its notes, tags, archived
status, favorite and read time intact. A failed linked write followed by an explicit
unread left both copies unread and unreviewed. The pending receipt survived a restart
and its operation ID stayed unique through two retries on reopened stores.
Restoring flags, links and one exception after deliberate loss matched the audit
twice, including the other owner's data. No filing or inference ran. This exercised
schema rollback and logical restoration.

The separate `test_sqlite_coordinated_restore` rehearsal closed the private SQLite
pools, stopped all writes and used SQLite's backup API for the Watchlists, Collections
and Jobs files at one boundary. It restored those snapshots into fresh paths and
reopened them twice. Three feed entries still linked to one read article. One source
read remained unreviewed and unread in the independent folder. A second entry retained
its independent read and explicit review, leaving its shared state unread. The third
entry remained excluded. One completed job and one queued rebuild retained their IDs.
Neither restart introduced new work, filing or inference. Changing a review in a
separate restored copy produced the expected audit mismatch. Repeat this check with
the deployment's backup procedure. PostgreSQL restoration remains unverified.

Windows 10, Intel Core i5-14500 (20 logical processors), CPython 3.13.3 and SQLite
3.49.1 produced the following service timings with 50,000 synthetic entries across
four feeds, grouped into 25,000 exact URLs. PostgreSQL was unavailable to the fixture.

| Check | Observed | Initial gate |
| --- | --- | --- |
| Warm 50-group pages, 30 continuations | 48.48 ms p95 after arrivals, 50.36 ms after rebuild, at most 7 reads | 500 ms, at most 8 reads |
| Warm badges, 30 refreshes | 37.20 ms p95 after arrivals, 39.79 ms after rebuild, at most 3 reads | 250 ms |
| Page and badge provider calls | 0 | 0 |
| First open plus badges after publication | 88.47 ms after arrivals, 88.56 ms after rebuild | Record separately |
| Read two copies, then reopen with badges | 25.99 ms, then 89.04 ms | Verify 24,999 unread groups |
| Synchronously exclude a 12,500-entry source, then refresh | 3,611.73 ms, then 44.69 ms | Verify immediate withdrawal |
| Restore that source and dispatch rechecks | 217.00 ms | Verify queued work |

The recovery run interrupted a rebuild, took over its lease, replayed a lost
acknowledgement and cancelled a full preview after 400 entries. It expired one old
copy per feed, added four new entries, enriched two old entries and published the
two batches in reverse order before replaying one arrival. Both the incremental and
rebuilt views contained 50,000 matching copies and 25,000 exact groups. One read copy
left its group unread. The test counted 100,520 evaluations and no extra ones during reads.

Samples cap at 50 rows and worker pages at 200. Dedicated Jobs consumers share a cap
of two active scans per owner. An expired lease cannot renew even if an earlier worker
still has its ID. Each running worker rotates through currently eligible owners, using
the configured priority and tie break within each owner. With three continuously
eligible owners, the test reached all three within three turns on one worker and six
combined turns on two. Restarting a worker resets its position.
The owner can have one outbound embedding request, with at most 32 texts including
topics. Its 30-second HTTP deadline is shorter than the 60-second reservation for
crash recovery. Lease loss or cancellation prevents the next batch.

A separate run with 4,096 entries and 2,048 exact representatives of 384 dimensions
built the local similarity index in 81 ms. Each query shortlisted at most 32 neighbors.
Publication took 6.10 seconds including search. The longest transaction took 639 ms.
Rebuilds with no pending arrivals can plan outside the writer lock. Changed evidence,
catch-up, previews and targeted similarity updates can still require grouping under
the lock. Cancellation during planning is checked before publication. Large source
changes or the first open after invalidating a whole folder can also take seconds.
Measure these cases separately from warm pages on the deployment backend.

## Related References

- `Docs/API-related/Watchlists_API.md`
- `Docs/Product/Watchlists/Watchlist_PRD.md`
- `Docs/Product/Watchlists/Watchlists_Subscriptions_Bridge_PRD.md`
- `Docs/Product/Watchlists/Watchlists_Outstanding_Work_Reconciled_2026-02-07.md`
