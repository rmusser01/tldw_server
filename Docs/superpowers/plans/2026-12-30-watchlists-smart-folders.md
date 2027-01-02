# Watchlists Smart Folders Implementation Plan

## Integration review for TASK-18748

ADR required: yes. [ADR-376](../../ADR/376-watchlists-smart-folders.md) records the durable reader, publication and consent boundaries. Earlier task numbers and commit references below describe the isolated implementation only. TASK-18748 supersedes those local records on the current dev branch.

| Stage | Goal and success criteria | Verification | Status |
| --- | --- | --- | --- |
| 1 | Review delivery, matching and reading independently and isolate changes from unrelated local work. | Compare source and target histories and reproduce delayed synchronization failures. | Complete |
| 2 | Carry the feature onto the current Watchlists, Jobs and Collections implementations. Keep signed push validation, owner scope, stable selections and explicit consent. | Run delivery, migration, queue, consent, API and UI regression tests. | Complete |
| 3 | Check the integrated diff, document rollout limits and open a draft against dev. | Check compilation, types, Bandit, focused suites and GitHub base and head. | Complete |

[Draft PR #6129](https://github.com/rmusser01/tldw_server/pull/6129) targets `dev`. Integration verification included both Chromium profiles, 97 focused UI tests, the reader, delivery, WebSub, consent, Jobs and startup suites, and Bandit. The seven SQLite output and companion cases passed together on rerun. At draft creation, a 50,000-entry rebuild stayed pending, the full UI typecheck reported errors outside the touched files and the official PostgreSQL fixture skipped 37 Watchlists tests. See the release follow-up below and the [rollout procedure](../../Runbooks/watchlists_smart_folders.md#current-integration-limits).

## Release follow-up for PR #6129

**ADR check.** ADR required: no additional record. [ADR-376](../../ADR/376-watchlists-smart-folders.md) governs this work. The release fixes retain the existing storage, consent and read contracts.

| Stage | Goal and verification | Status |
| --- | --- | --- |
| 1 | Reproduce the retained inputs and the interrupted rebuild. Check collection without cyclic GC and run the 50,000-entry recovery benchmark without changing deadlines, row counts, query limits or latency targets. | Complete |
| 2 | Run the official Watchlists and feed-binding fixtures against PostgreSQL, resolve any parity failures and verify transaction rollback and ownership. | Complete |
| 3 | Repair the stale TypeScript test fixtures, check the full UI project and run targeted regressions. Resolve the HTTP mock guard and shared React lint failures from GitHub Actions. Update the PR and record any remaining release gate. | Complete |

The 50,000-entry cancellation, restart and rebuild test passed on SQLite and PostgreSQL 18.7. The test times 30 pages of 50 groups after reordered arrivals and again after a clean rebuild. All four measurements used at most seven reads per page. The original page and badge p95 limits are 500 ms and 250 ms. The query-plan and recovery assertions were unchanged.

| Database | Phase | Page p95 | Badge p95 |
| --- | --- | ---: | ---: |
| SQLite | Reordered arrivals | 76.49 ms | 67.64 ms |
| SQLite | Clean rebuild | 78.76 ms | 63.93 ms |
| PostgreSQL | Reordered arrivals | 158.14 ms | 81.76 ms |
| PostgreSQL | Clean rebuild | 204.52 ms | 86.43 ms |

Rule evaluation releases its article input immediately. Folder and cursor predicates can use existing indexes. One additional SQLite run during concurrent work hit the 100 ms rule deadline. The affected entry stayed pending as designed. The exact trigger is unconfirmed. Isolated reruns completed without changing the deadline.

PostgreSQL initially scanned unrelated articles during publication, recomputed conflicts per result and validated the whole folder before paging. The database now checks each occurrence by owner and UID, computes conflicts once, reads the active revision once per page and looks up only the requested keys for pages and small refreshes. Large refreshes retain the set query. The official fixtures passed all 37 Watchlists cases and six PostgreSQL feed-binding cases across focused runs, including the scale test above.

The shared UI typecheck, strict boundary and new-file checks passed. The revised components discard approval on disclosure changes and clear stale Undo actions on a batch change. Focused tests for both failed before the fixes. The CI Python 3.12 checks passed for 117 architecture cases, Ruff and mypy. Bandit reported only test assertions on the follow-up files.

All 90 grouping, scan and semantic cases passed after the final SQL changes. The [first release-fix CI run](https://github.com/rmusser01/tldw_server/actions/runs/53044486523) passed the required checks. See [PR #6129](https://github.com/rmusser01/tldw_server/pull/6129) for the latest checks and rerun details. Keep rollout disabled pending human review, a requester-written change summary and the [target installation checks](../../Runbooks/watchlists_smart_folders.md#release-checklist).

## Concurrent SQLite recovery for PR #6129

**ADR required: no additional record.** [ADR-376](../../ADR/376-watchlists-smart-folders.md) still governs the existing job, transaction and publication boundaries.

| Stage | Goal and verification | Status |
| --- | --- | --- |
| 1 | Inspect the failed row and reproduce a wall-clock interruption on a short title while measuring thread CPU time. | Complete |
| 2 | Exercise the real worker against SQLite. Roll back interrupted local work, recheck ownership and resume at the last committed checkpoint. Verify that repeated and compute-bound timeouts remain unresolved. | Complete |
| 3 | Run the original 50,000-entry recovery test under concurrent load, check focused regressions and Bandit, and record results on the PR. | Complete |

The historical failure occurred in a literal title comparison after the SQLite fetch. A peer thread performing garbage collection reproduced the same failure on the original worker. Its 186 ms pause consumed no measurable CPU on the evaluating thread. The original pause was not instrumented, so its precise cause remains unknown.

The worker rejects every late result. One interrupted page per claim can roll back and start again under the existing owner, lease and input checks. See the [runbook](../../Runbooks/watchlists_smart_folders.md#current-integration-limits) for eligibility. In a separate 50,000-entry worker rehearsal, an intentional 158 ms pause at comparison 19,175 preserved the 19,000-entry checkpoint. The worker re-evaluated 175 entries and published all 50,000 distinct copies in 25,000 groups once. All remained unread and no provider ran.

The unchanged cancellation and restart test exercises direct scan claims separately from worker recovery. With two concurrent readers on the same SQLite database, 13,826 article lookups completed. Page p95 was 106.12 ms after reordered arrivals and 60.50 ms after rebuild. Badge p95 was 76.83 ms and 53.34 ms. Both phases used at most seven reads per page.

The final repeat with 11,810 concurrent lookups also passed. Page p95 was 128.66 ms and 81.77 ms, badge p95 was 54.40 ms and 67.02 ms, and pages used at most seven reads. The 100 ms entry deadline, 25 ms regex limit, timing assertions and exact evaluation counts are unchanged.

Two worker cases failed before the fix, and three missing-clock cases initially raised errors. All 35 tests in `test_folder_jobs.py` passed after the fix. The other 163 cases in the folder rules, scans, semantics, groups and recovery modules passed with the scale test run separately. Python compilation, Ruff and mypy passed. Bandit reported test assertions only. The requester waived the human-written summary for this PR. The repository's automated merge and deployment checks remain in place.

## Original implementation

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Let a person read by topic across feeds, see why articles matched and trust the unread counts in their sources, Smart Folders and linked Collections articles.

**Architecture:** Register each article occurrence once, keep explicit human review separate and apply read decisions to a verified set of targets. One evaluator powers previews and durable membership. Existing Watchlists scheduling collects feeds while Jobs handles bounded scans, retries and semantic work.

**Tech Stack:** FastAPI, Pydantic, WatchlistsDatabase, CollectionsDatabase, SQLite/PostgreSQL, Jobs WorkerSDK, React, TypeScript, Zustand, Ant Design, pytest, Hypothesis, Vitest and Playwright.

**Spec:** [Approved Smart Folders design](../specs/2026-12-30-watchlists-smart-folders-design.md) and [read-state contract](../../Design/Watchlists_Smart_Folder_Read_State.md) at `48bef3a18b`. Planning record TASK-15493, revised after independent review in TASK-15494. Implementation has five dependent stages. Each stage ends at a separately verifiable boundary.

| Stage | Tasks | Ready when |
| --- | --- | --- |
| 1. Reliable reading | 1–5 | Existing articles survive migration and a read cannot certify review. |
| 2. Topic folders | 6–12 | Preview, new arrivals and rebuild agree on exact groups across sources. |
| 3. Safe filing | 13–14 | Independent state and reversible filing work together. |
| 4. Semantic processing | 15–17 | Hybrid rules run within the approved provider boundary. |
| 5. Recovery and rollout | 18–21 | Exceptions, recovery, scale and browser acceptance pass. |

## Global Constraints

- Default to the current Watchlist or all sources from the global reader, deterministic matching, all retained history, shared reads on user action, Unified reading and normalized exact URL grouping. Keep Saved Views separate.
- Historical automatic actions require a complete, explicitly confirmed preview. A preview, migration, resume, rebuild or retry never grants that permission. Read and review are distinct.
- Scope all IDs, queries, Jobs, decisions, grants and caches to the authenticated owner. Use Pydantic and FastAPI dependencies, existing rate limits, Loguru without topic or article text, and SQL only inside DB Management. Use typed, documented Python functions and async handlers with blocking database calls off the event loop. Exercise SQLite and PostgreSQL.
- Prefer local embeddings. No remote Smart Folder request, including a preview, without valid named-provider permission. No silent fallback. Existing ingestion processing retains its own settings.
- Do not duplicate article bodies in folders, alter alert acknowledgments or add folder digests, exports or notifications. Keep existing source, report and Saved View routes compatible.

## Review Focus

1. A recycled integer ID must never reconnect a replacement feed to another feed’s articles or permission. Task 1.
2. WebSub first, two monitors disagree, then a poll arrives. Persist one article, retaining each monitor’s own decision. Task 2.
3. A Collections write for feeds A+B must not bounce to out-of-scope feed C. An explicit Collections action can reach all verified copies. Task 4.
4. Remove and re-add a source while old work is outstanding. The old result cannot clear that source. Task 9.
5. A provider is revoked between batches. The next request and every fallback must stay unsent. Task 15.

---

## File map and working agreements

Paths below use these repository-relative prefixes. A plus sign means create. Other files already exist. The primary path labeled **Test** in each task is a new test. Add provider-specific work only in Stage 4.

| Prefix | Directory | Responsibility |
| --- | --- | --- |
| DB | `tldw_Server_API/app/core/DB_Management` | Existing stores plus identity, migration, folder and filing repositories |
| W | `tldw_Server_API/app/core/Watchlists` | Delivery, reading, evaluation, reconciliation and semantic policy |
| API | `tldw_Server_API/app/api/v1` | Endpoint and schema changes |
| S | `tldw_Server_API/app/services` | Jobs worker and startup/shutdown |
| T | `tldw_Server_API/tests/Watchlists` | Backend regression tests |
| UI | `apps/packages/ui/src` | Reader services, types, store, translations and Collections |
| R | `apps/packages/ui/src/components/Option/Watchlists` | Updates, settings and folder controls |
| E | `apps/tldw-frontend/e2e/workflows` | Browser acceptance |

Run commands from the repo root in PowerShell after `. .\.venv\Scripts\Activate.ps1`. On POSIX use `source .venv/bin/activate`. Use project dev dependencies (`python -m pip install -e ".[dev]"` if missing). Verify `python -m black --version` and `python -m ruff --version` in the activated environment. Use the existing Bun workspaces. Read `apps/tldw-frontend/AGENTS.md` before editing `E/`.

**Test conventions.** Each named test below includes its decisive assertion. Supply the inputs described in the step locally in that test. Use the existing temporary backend pattern in `T/test_watchlist_items_triage_db.py`, authenticated TestClient overrides from `T/test_watchlist_items_triage_api.py`, and the existing app fixtures in `T/conftest.py`. Mock all feed and provider traffic. Never use real reader data. A red run must fail for the named missing behavior. A setup failure is not evidence. Reuse the same command for green. Keep the regression cases added at each gate. When a final acceptance test already passes, record that result and verify its failure path with a controlled fixture. Never break working production code to manufacture a failure.

**Per-task commit gate.** Before editing, find or create a Backlog record for the reviewable unit and link this plan and task number. In each task set `$taskId` to that record’s ID and `$slice` to its listed source, test and documentation paths plus its Backlog record, expanded to repo-relative paths. Use only those paths. For example, map `W/delivery.py` to `tldw_Server_API/app/core/Watchlists/delivery.py`. Update task notes with red, green and any fixture skips. Review the diff, run the applicable checks below and commit the tested slice with the indicated message plus its actual task ID. Update the stage status here at each boundary. Keep this committed plan as the execution record.

```powershell
$py = @($slice | Where-Object { $_ -like '*.py' })
if ($py.Count) {
    python -m black --check $py
    python -m ruff check $py
    python -m bandit -r $py -f json -o "$env:TEMP/bandit_smart_folders.json"
}
git add -- $slice
git diff --cached --check -- $slice
git diff --cached -- $slice
```

Resolve new findings, including in changed tests. For UI work run `bun run --cwd apps/packages/ui tsc --noEmit` and the owning workspace’s lint checks. All relevant checks must pass before the commit. Never bypass hooks. Stage gates below supplement these checks.

### Shared contracts

- New identifiers use server-issued UUIDs. Keep integer API IDs for compatibility. UTC timestamps are display and date inputs. Use a durable per-owner increasing sequence to order deliveries, reviews, scope changes and save boundaries. Use optimistic versions for writes. Reject stale interactive requests with 409, return 404 for foreign objects and 422 for invalid rules.
- In the signatures below, `db` is the authenticated `WatchlistsDatabase` and `collections` is the same owner’s `CollectionsDatabase`. Each service takes its stores by constructor injection. Pass the transaction connection through repository writes. A new type is defined in the task producing it. Map UUIDs to strings in the UI.
- Use `/api/v1/watchlists` as the base for relative HTTP paths. Mount the new static routes before `/{watchlist_id}`. The owner always comes from the authenticated context or Jobs owner. Frozen selections are opaque, owner-bound references to server-side IDs and versions. Never accept client-supplied expansion of their targets.
- The five stage boundaries are delivery gates. Use server capabilities to disable unsupported controls and reject their mutations, including for older clients. Until a gate passes, keep its entry points unavailable to ordinary users. In particular, keep filing off until undo and pause are available and keep remote work off until consent is enforced. Retain legacy routes during backfill with change capture. Cut over one owner at a time. Never run uncoordinated old writers after cutover.

## Stage 1 — Reliable reading

**Status** Complete

**Verification for TASK-15495 through TASK-15499.** SQLite identity, delivery, review, Collections synchronization and reader controls passed targeted tests and independent review. The stage command passed 10 cases. The AuthNZ fixture skipped eight PostgreSQL cases because the database was unavailable. PostgreSQL parity remains unverified. Keep rollout gated per owner. The frontend typecheck passed. The shared UI has the same 48 TypeScript diagnostics as before this change. Verify the full browser journey in Task 21.

**Goal** Give a feed article a durable identity and synchronize reading without losing human review history.

**Exit criteria** A push followed by polling produces one eligible occurrence. Reading it from either product updates exactly the confirmed copies. An unread change cannot certify or revoke report review.

### Task 1 — Migrate stable source and article identities

**Files** `DB/Watchlists_DB.py`, `DB/Collections_DB.py`, `+DB/watchlist_reader_schema.py`, `T/test_watchlists_postgres_integration.py`, `API/schemas/watchlists_schemas.py`, `UI/types/watchlists.ts`. **Test** `T/test_reader_identity.py`.

**Interfaces**

- **Consumes** both stores’ schema initialization and the existing deleted-source and deleted-job payloads.
- **Produces** `ensure_reader_schema(backend: DatabaseBackend) -> None` and `backfill_reader(db: WatchlistsDatabase, *, limit: int) -> int` in `DB/watchlist_reader_schema.py`. Returns processed rows per resumable batch.

- [x] Write `test_recycled_source_does_not_inherit_history`. Delete the highest numbered feed, then create its replacement. Assert `replacement.uid != old.uid`, `old_entry.uid not in visible_ids` and `old_grants == []`. Repeat for group, monitor, changed feed URL and verified restore.
- [x] Run `python -m pytest -q tldw_Server_API/tests/Watchlists/test_reader_identity.py`. Expect red because the current associations can survive reuse of the same integer key.
- [x] Add stable owner-bound UIDs to sources, groups, Watchlists, jobs, scraped entries and Collections items. Key memberships and source-seen lookups by those identities. Preserve stable references in undo payloads. Detach relations on deletion and invalidate work. A restore may reclaim its own relationships without reviving permissions.
- [x] Add immutable ingestion outcome, owner, source UID, optional monitor UID, delivery key, arrival sequence, read state, read version and origin to entries. Permit null job/run on push. Use a transactional SQLite table rebuild preserving IDs, indexes and existing rows where necessary, and equivalent PostgreSQL alterations. Guard migration version and concurrent startup.
- [x] Backfill from verifiable owner and run/source provenance only. Seed reads once from `reviewed`. Keep ambiguous rows unresolved for inspection. Never replace a newer read or change Collections state. Keep the migration resumable and gate new reader writes on owner readiness. Update `ScrapedItemRow`, `ScrapedItem` and UI DTOs for nullable run and job IDs before admitting push-only records.
- [x] Keep legacy writes visible during migration. Journal inserted IDs and changed review decisions in the same owner transaction, or install equivalent database triggers when older writers remain active. Replay through a final high-water mark under a short write lock before setting ready atomically. Let newer explicit reads win. Restart between batches in `test_cutover_replays_late_insert_and_legacy_review` on SQLite and PostgreSQL. Verify both the new entry and changed read survive exactly once, with no filing or embedding work.
- [x] Repeat the same command. Expect green. Exercise interrupted migration twice, compare row counts, indexes, UIDs, existing review and queued flags. Extend the existing PostgreSQL suite using `_pg_backend` and `isolated_test_environment`.
- [x] Apply the commit gate. `git commit --only -m "Preserve article identity across feed replacement and migration ($taskId)" -- $slice`.

### Task 2 — Register each push or poll once

**Files** `W/pipeline.py`, `DB/Watchlists_DB.py`, `API/endpoints/collections_websub.py`, `+W/delivery.py`, `+DB/watchlist_deliveries.py`, `DB/Collections_DB.py`, `W/fetchers.py`, `tldw_Server_API/tests/Collections/test_websub.py`. **Test** `T/test_reader_delivery.py`.

**Interfaces**

- **Consumes** Task 1 identities and `W/filters.py` → `evaluate_filters`. Keep the existing Watchlists scheduler.
- **Produces** `DeliveryService.register(source_uid: UUID, candidate: dict[str, Any], *, monitor_uid: UUID | None) -> UUID | None` in `W/delivery.py`. Return the accepted entry UID or `None`. Expose `article_key(url: str | None) -> str | None` there for Task 12.

- [x] Write `test_push_rejected_by_one_monitor_is_accepted_by_another`. Push one GUID, reject it in monitor A, accept it in B, then poll. Assert `accepted_count == 1`, `decisions == {"A": "exclude", "B": "include"}` and `unread == 1`. Reverse delivery order and race both paths.
- [x] Run `python -m pytest -q tldw_Server_API/tests/Watchlists/test_reader_delivery.py`. Expect red because push currently records a seen key without an eligible Watchlists entry.
- [x] Persist separate monitor decisions, even on repeat delivery. Evaluate all covering active monitors for a push. If no monitor exists, honor an active verified standalone subscription. Refuse the fallback when all monitors are paused. Keep rejected and incomplete candidates eligible for later acceptance as history.
- [x] Persist a bounded, owner/source/subscription-bound WebSub delivery before a successful acknowledgment. On persistence failure return 503. Validate the live subscription and stable identity again on consumption. Persist poll candidates and per-monitor obligations before advancing ETag or Last-Modified. A 304 must still drain pending work. Only stop history at pages fully decided for that monitor, including Atom and WordPress. Recover pending inputs on startup and regularly even without another callback. Clean up staged input on completion or expiration.
- [x] Use source UID plus GUID, else a conservative URL key. Normalize scheme, host case, default ports and allowlisted trackers only. Preserve `ref`, fragments, path parameters, query order, host variants and trailing slash. Separate ambiguous entries. Enforce unique accepted delivery under concurrency. Preserve per-run diagnostics and provenance for accepted monitors.
- [x] Use a feed-specific Collections update that verifies correspondence **before** mutation. A content hash alone never permits replacement. Insert separately when unambiguous or leave an unresolved link. Update only feed-owned metadata on a verified row, including conflict retries. Preserve URL identity, read intent and timestamp, archived/saved placement, notes, tags, favorite and independent saves. Never allow fresh-item defaults to overwrite them.
- [x] Persist the entry, verified Collections mapping and a recoverable pending event before marking seen. Enrich without overwriting reads. Update reader queries to authorize by immutable owner and source provenance, with a left join for optional jobs. Preserve monitor-specific run views. Reconcile retained, verifiable push-only articles as history. Move source retention to occurrences. Unlink expired copies and remove derived data on the last valid reference. Preserve separately saved content.
- [x] In `test_ack_survives_restart` stop after 200, restart and replay the callback. Assert one occurrence and one work event. In `test_304_completes_pending_monitors` interrupt a multi-item 200, poll with 304 under opposing filters and verify every decision. Test a same-URL refresh and distinct URLs with identical summaries against archived, annotated, favorited, read articles. Assert the original personal fields and URL survive both paths.
- [x] Repeat the same command. Expect green. Add no-monitor, all-paused, failed upsert, shared-feed, separate-feed and retention cases. Check `tldw_Server_API/tests/Collections/test_websub.py` with pytest.
- [x] Apply the commit gate. `git commit --only -m "Prevent lost push articles and repeated poll entries ($taskId)" -- $slice`.

### Task 3 — Split explicit review from reading

**Files** `+W/reader_state.py`, `+DB/watchlist_reader_state.py`, `DB/Watchlists_DB.py`, `API/schemas/watchlists_schemas.py`, `API/endpoints/watchlists.py`, `T/test_watchlist_items_triage_db.py`, `T/test_watchlist_items_triage_api.py`. **Test** `T/test_reader_actions.py`.

**Interfaces**

- **Consumes** Task 1 source reads, owner sequence and existing `ScrapedItemRow.reviewed`.
- **Produces** `ReaderService.freeze_entries(ids: list[UUID], intent: SelectionIntent) -> Selection` and `ReaderService.apply(command: ReadCommand) -> ReadResult` in `W/reader_state.py`. `Selection` holds a snapshot ID, owner, target UIDs, versions, expiry and immutable `SelectionIntent(action, origin, folder_uid, revision, tracking_mode, explicit_ids, expanded_ids)`. Resolve membership and expansion server-side. `ReadCommand` carries `operation_id`, `selection_id`, `action` and optional `folder_uid`. `ReadResult` reports changed, unchanged, pending, skipped and failed targets. Define both in the Watchlists schemas.

- [x] Write `test_read_does_not_approve_briefing_evidence`. Queue an unread entry. After `read` assert `item.is_read and not item.reviewed` and `"unreviewed_queued_items" in warning_codes`. Review it then mark unread. Assert `item.reviewed and not item.is_read`.
- [x] Run `python -m pytest -q tldw_Server_API/tests/Watchlists/test_reader_actions.py`. Expect red because the source unread calculation and the report use one flag.
- [x] Implement `read`, `unread`, `review`, `unreview`, `read_and_review` as explicit decisions. Persist versioned source and shared changes with an operation receipt. Store enough prior shared state to resolve an eligibility sequence. A repeated operation ID is idempotent. A new same-value intent records a new decision.
- [x] Bind the operation ID to the exact command and reject conflicting reuse. Only explicitly selected copies may be reviewed or read-and-reviewed. Reject a group read token reused for combined review, or an independent token replayed as a shared read, with no writes. Update triage fixtures to exercise read/unreviewed and unread/reviewed rows independently of the one-time legacy migration.
- [x] Add `is_read` to item DTOs, updates, batch and query scopes. Preserve `reviewed` as the human flag. Make global/push job and run IDs nullable. Use one eligible predicate for counts, paging and sort. Filter out diagnostics and ignored entries from reader defaults while retaining run history. Do not skip review simply because an item is read.
- [x] Repeat the same command. Expect green. Compare ordinary, run detail, page and bulk outcomes including same-value manual actions, human review removal, unread-first sorting and ignored entries.
- [x] Apply the commit gate. `git commit --only -m "Keep feed reads independent of briefing review ($taskId)" -- $slice`.

### Task 4 — Synchronize verified Collections copies once

**Files** `+W/reading_sync.py`, `DB/watchlist_reader_state.py`, `DB/Collections_DB.py`, `W/reader_state.py`, `API/endpoints/items.py`, `API/schemas/items_schemas.py`, `API/endpoints/watchlists.py`, `API/schemas/watchlists_schemas.py`, `API/endpoints/reading.py`, `API/schemas/reading_schemas.py`, `tldw_Server_API/app/core/Collections/reading_service.py`, `+S/reading_sync_recovery.py`, `S/startup_content_jobs_pollers.py`, `S/startup_tail_finalization.py`, `S/shutdown_reading_study_companion_jobs_workers.py`, `tldw_Server_API/tests/Collections/test_items_bulk_api.py`. **Test** `T/test_reader_sync.py`.

**Interfaces**

- **Consumes** Task 2 owner-bound links and Task 3 `ReaderService.apply`. Reading bulk delegates to the unified items handler.
- **Produces** `ReadingSync.freeze(intent: SelectionIntent, ids: list[UUID]) -> Selection` and `apply_linked(selection: Selection, is_read: bool, operation_id: UUID) -> ReadResult`. Extend Task 3’s `Selection` with link versions and preference revision. `GET` and `PUT` on `/reading-sync` return `{mode, version}`. `POST /read-selections` returns an opaque selection ID, expiry and counts. `POST /read-actions` accepts `ReadCommand`.

- [x] Write `test_shared_collections_article_does_not_echo`. Link A, B and C to one Collections article. Read A+B. Assert `source_reads == [True, True, False]` and `collections_writes == 1`. Directly mark the Collections article unread. Assert `source_reads == [False, False, False]`. Repeat with `watchlists_only` and assert `collections_writes == 0` for the folder action.
- [x] Run `python -m pytest -q tldw_Server_API/tests/Watchlists/test_reader_sync.py`. Expect red because the existing handlers update separate stores with no frozen link set.
- [x] Default to `unified`. Confirm multi-copy Collections actions with affected feeds. Guard all links by owner and verified article provenance. Never use numeric ID coincidence, a content hash or the latest source metadata alone. Legacy `set_status=read` expresses read intent. Add explicit unread, keep `read_at` separate from archived or saved placement and leave unrelated fields untouched.
- [x] Port the reading history and preference changes through the same transition service. Persist one direct action with no second hop. Use the shared transaction where possible. Across separate stores commit a pending write before dispatch with the same operation ID and implement `ReadingSync.retry_pending(limit: int) -> int` in this task. Retry only if the selection, authorization, preference and read versions still agree. Invalidate old pending writes on preference change. Never reconcile old discrepancies on toggle or recreate a deleted target.
- [x] Route detail PATCH and bulk, status aliases, list/card controls and single-item updates through one intent handler. Soft delete, archive and restore affect placement only. Expose read state independently. Exercise detail read on three linked copies followed by archive, restore and same-value read in both modes. Start and stop `run_reading_recovery(stop_event)` with the reading service. Drain bounded pending writes at startup and periodically for registered owners and the configured single user. Keep this independent of folder availability and new ingestion.
- [x] Repeat the same command. Expect green. Cover missing links, another user, stale selections, concurrent manual decisions, failed second store, late retry, reading-list alias and archive restore. Simulate a crash after the originating commit, then recover with the folder worker disabled. Assert at most one counterpart transition.
- [x] Apply the commit gate. `git commit --only -m "Scope unified reading to verified article counterparts ($taskId)" -- $slice`.

### Task 5 — Expose distinct reader controls and the account setting

**Files** `UI/types/watchlists.ts`, `UI/services/watchlists.ts`, `UI/services/tldw/domains/collections.ts`, `UI/services/tldw/TldwApiClient.ts`, `UI/components/Option/Items/ItemsWorkspace.tsx`, `UI/components/Option/Collections/ReadingList/ReadingItemsList.tsx`, `UI/components/Option/Collections/ReadingList/ReadingItemCard.tsx`, `R/ItemsTab/ItemsTab.tsx`, `R/ItemsTab/items-utils.ts`, `R/RunsTab/RunDetailDrawer.tsx`, `R/SettingsTab/SettingsTab.tsx`, `UI/assets/locale/en/watchlists.json`, `UI/assets/locale/en/collections.json`, `UI/components/Option/Collections/ReadingList/ReadingItemDetail.tsx`, `R/ItemsTab/__tests__/items-utils.test.ts`, `R/ItemsTab/__tests__/ItemsTab.keyboard-shortcuts.test.tsx`, `R/ItemsTab/__tests__/ItemsTab.batch-controls.test.tsx`, `E/watchlists-items.spec.ts`. **Test** `R/ItemsTab/__tests__/ItemsTab.read-state.test.tsx`.

**Interfaces**

- **Consumes** Tasks 3–4 nullable reader DTOs, selections, read commands and preference API.
- **Produces** `setReadingSync(mode: "unified" | "watchlists_only", version: number): Promise<ReadingSync>` and `applyReaderAction(command: ReadCommand): Promise<ReadResult>` in `UI/services/watchlists.ts`, types mirroring the API.

- [x] Write `keeps review available on an automatically cleared entry`. Render a read but unreviewed row. Assert `expect(screen.getByRole("button", {name: "Mark reviewed"})).toBeEnabled()`. Verify the read and review requests independently.
- [x] Run `bun run --cwd apps/packages/ui vitest run src/components/Option/Watchlists/ItemsTab/__tests__/ItemsTab.read-state.test.tsx --maxWorkers=1 --no-file-parallelism`. Expect red because the toggle and selection logic infer reading from `reviewed`.
- [x] Add separate Mark read, Mark unread, Mark reviewed, Remove review and Mark read and reviewed actions. Keep keyboard review distinct. Filter batch targets by the requested decision. Resolve Saved View Unread through `is_read` and Needs review through explicit review. Preserve other view definitions.
- [x] Show the account switch in Reading settings. Handle verified target counts, confirmation, skipped writes and stale refresh. Invalidate source and Collections counts. Use shared localized controls. Keep archived placement and favorites when toggling read.
- [x] Use the confirmed selection path from the detail editor too. Refresh from canonical server values, including unchanged-boolean intent. Separate review from read in old sorting, keyboard, bulk and browser mocks. Assert a read-but-unreviewed entry appears in Needs review and a reviewed-but-unread entry appears in Unread. Preserve legacy explicit `reviewed=false` separately from `smart_filter=unread`.
- [x] Repeat the same command. Expect green. Test both preference modes and action payloads. Verify that a keyboard review does not clear unread and changing the setting does not rewrite history.
- [x] Apply the commit gate. `git commit --only -m "Make review intent and reading synchronization visible ($taskId)" -- $slice`.

**Stage gate.** Run `python -m pytest -q tldw_Server_API/tests/Watchlists/test_watchlists_postgres_integration.py tldw_Server_API/tests/Collections/test_items_bulk_api.py tldw_Server_API/tests/Watchlists/test_watchlist_reports_evidence.py`. Require round-trip parity using the repository fixture. Record any fixture-reported PostgreSQL unavailability as unverified. Keep unified propagation disabled until migration and retry recovery have passed.

## Stage 2 — Topic folders

**Status** Complete

**Verification for TASK-15500 through TASK-15506.** The final reader, folder and triage run passed 359 tests. Six PostgreSQL checks remain unverified because the fixture could not start the database. All 98 Saved View and related UI checks passed. The accessibility run passed 110 checks and one pre-existing quick-setup timeout passed separately without changes. Frontend typechecking passed and shared UI diagnostics matched the 48 original findings. The reader requires a migrated owner and inclusion in `WATCHLISTS_SMART_FOLDER_USERS` during staged rollout.

**Goal** Create a scoped folder, preview it, collect references continuously and open a reliable reader.

**Exit criteria** Rule previews, incremental results and a clean rebuild agree for the same snapshot. Folder selection never narrows to the current monitor or overwrites a Saved View.

### Task 6 — Evaluate one validated rule tree

**Files** `+API/schemas/smart_folders.py`, `+W/folder_rules.py`. **Test** `T/test_folder_rules.py`.

**Interfaces**

- **Consumes** Task 2 eligible entries with retained title, summary, content, tags, source, URL and publication metadata.
- **Produces** `evaluate(rule: Rule, fields: Mapping[str, Any], scores: Mapping[str, float] | None = None) -> Decision` in `W/folder_rules.py`. `Rule` is a discriminated group or predicate tree. A predicate carries field, operator and value. `Decision` has `truth` (true, false or unknown), reasons and pending semantic clause IDs. `Rule` and `Decision` live in `API/schemas/smart_folders.py`.

- [x] Write `test_missing_author_under_not_stays_unknown`. Negate a missing author match. Assert `decision.truth is None`. Combine with a true OR branch and assert `result.truth is True and not result.pending`.
- [x] Run `python -m pytest -q tldw_Server_API/tests/Watchlists/test_folder_rules.py`. Expect red because monitor filtering cannot represent three-valued nested rules.
- [x] Implement AND, OR, NOT, Unicode case-insensitive text, phrase, prefix, suffix, bounded regex, tags, dates and source selectors. Gate author, language and categories on availability. Use the existing `regex` dependency with a timeout. Start with depth 8, 64 predicates and 25 ms per regex, with a total per-entry budget. These are initial engineering limits to validate in Task 20. Reject empty groups and overly deep or broad trees. Return 422 on invalid patterns. Treat missing fields and timeouts as unknown even when negated.
- [x] Return field-level reasons for both hits and misses. Short-circuit conclusive branches. Keep semantic creation unavailable until Task 15. Include only true results.
- [x] Repeat the same command. Expect green. Use Hypothesis to generate nested rules with missing fields. Pin mixed case, invalid patterns, timeout, published time zones and short-circuit results.
- [x] Apply the commit gate. `git commit --only -m "Evaluate topic rules consistently for previews and matches ($taskId)" -- $slice`.

### Task 7 — Store folder definitions, versions and effective scope

**Files** `+DB/smart_folders.py`, `DB/watchlist_reader_schema.py`, `+W/folders.py`, `API/schemas/smart_folders.py`, `DB/Watchlists_DB.py`. **Test** `T/test_folder_scope.py`.

**Interfaces**

- **Consumes** Tasks 1, 3 and 6 stable UIDs, owner sequences and validated rules.
- **Produces** `FolderService.save(draft: FolderDraft, expected_revision: int | None) -> Folder` and `resolve_scope(scope: Scope) -> set[UUID]`. `Folder` adds UID, owner, revision, active revision and cutoff sequence to `FolderDraft(name, scope, rule, history, file_on_match, independent, grouping)`. Define models in the folder schemas. `Scope` distinguishes explicit all from selected sets of Watchlist, source group and feed UIDs. `FolderDraft.uid` is absent on create and required on edit.

- [x] Write `test_empty_scope_is_not_global`. Select an overlapping Watchlist, group and explicit feed. Assert `resolved == {a, b}` once each. Remove every relation and selector. Assert `resolved == set()` while explicit all still finds both.
- [x] Run `python -m pytest -q tldw_Server_API/tests/Watchlists/test_folder_scope.py`. Expect red because today’s saved views require a single Watchlist.
- [x] Persist scoped definitions and immutable revision snapshots. Resolve the union of live owned selectors once per source, independent of collecting job. Distinguish `all` from an empty selection. Increment eligibility period on complete departure and re-entry. Invalidate old work immediately on removal, deletion or identity change. Keep continuity for remaining alternative selectors.
- [x] Capture `all`, `range` or `future` history using ingestion sequence. Convert the historical range to UTC with an exclusive end. Preserve original cutoffs across edits. Post-cutoff arrivals qualify by time for membership only. Store a separate `filing_from_seq` per effective rule revision and filing enablement. Immediately revoke the prior revision’s filing permission on save. Preserve permission for a name-only change. Track changed rules separately from name edits. Reject revision conflicts.
- [x] Repeat the same command. Expect green. Test a newly added group member, shared source under two monitors, exact cutoff, daylight-saving transition, stale save, deletion and restore. Add PostgreSQL schema runs.
- [x] Apply the commit gate. `git commit --only -m "Keep dynamic folder scope independent of monitor ownership ($taskId)" -- $slice`.

### Task 8 — Build explainable previews and versioned membership

**Files** `+W/folder_scan.py`, `DB/smart_folders.py`, `API/schemas/smart_folders.py`. **Test** `T/test_folder_scan.py`.

**Interfaces**

- **Consumes** Tasks 6–7 `evaluate`, `Folder`, the retained entry stream and versioned scope.
- **Produces** `FolderScanner.scan(request: ScanRequest, cursor: str | None, limit: int) -> ScanPage` and `publish(scan_uid: UUID) -> bool`. Use modes `sample`, `preview`, `incremental`, `rebuild`. Return next cursor, reasons, counts, pending, added, removed and unchanged totals plus the snapshot ID.

- [x] Write `test_preview_matches_incremental_and_rebuild`. Evaluate the same history in different batch orders. Assert `preview_ids == live_ids == rebuilt_ids`, `preview_side_effects == []` and `complete_count == len(preview_ids)`.
- [x] Run `python -m pytest -q tldw_Server_API/tests/Watchlists/test_folder_scan.py`. Expect red because no recoverable membership snapshot exists.
- [x] Use one eligibility predicate and evaluator. Define `ScanRequest` in the folder schemas with scan UID, draft or folder revision, cutoff sequence, mode and scope version. Store owner, folder, revision, entry UID, eligibility period, version and reason with a uniqueness constraint. Index entry-to-folder invalidation and grouped page order. Keep article text in its original store. Samples and previews can write temporary results only. Expire snapshots and user-bound continuation tokens.
- [x] Produce an immediate sample of at most 50 entries with misses, workload estimate, protected targets and a warning when over half the eligible scope matches. Label estimates. Compute exact preview totals separately. Show partial counts during full scans. Stage new membership, replay arrivals since the cutoff, mask removed scope immediately and atomically switch active revision. Keep old results labeled stale on failure. A superseded revision cannot publish.
- [x] Persist the arrival content version, required inputs present at ingestion, original rule revision, filing boundary, scope period and decision versions. Deferred inference on unchanged qualifying inputs can file after publication. Later metadata, newly eligible historical entries, re-entry and restores cannot. Catch up staged membership before publishing and revalidate all permissions atomically.
- [x] Repeat the same command. Expect green. Inject an arrival during publication, compare targeted versus full recomputation, check ignored/restored status and verify no implicit read, fetch or filing on rebuild.
- [x] Apply the commit gate. `git commit --only -m "Keep membership current without side effects from preview ($taskId)" -- $slice`.

### Task 9 — Run recoverable folder work through Jobs

**Files** `+S/smart_folder_jobs_worker.py`, `+W/folder_jobs.py`, `S/startup_content_jobs_pollers.py`, `S/startup_tail_finalization.py`, `S/shutdown_reading_study_companion_jobs_workers.py`, `tldw_Server_API/tests/Services/test_startup_content_jobs_pollers.py`, `tldw_Server_API/tests/Services/test_shutdown_reading_study_companion_jobs_workers.py`, `W/delivery.py`, `W/folders.py`, `DB/smart_folders.py`. **Test** `T/test_folder_jobs.py`.

**Interfaces**

- **Consumes** Tasks 2, 7 and 8 delivery events, revision changes and scan pages. Use `JobManager.create_job` and `WorkerSDK.run` like `S/study_pack_jobs_worker.py`.
- **Produces** `enqueue_scan(owner: str, request: ScanRequest) -> str` returns the job UUID. `async handle_folder_job(job: dict[str, Any]) -> dict[str, Any]` and `async run_smart_folder_worker(stop_event: asyncio.Event | None = None) -> None`.

- [x] Write `test_rejoining_source_rejects_old_work`. Interrupt processing, remove the last selector, rejoin and deliver the old result. Assert `old_result_applied is False`, `new_match.is_history` and `filing_count == 0`.
- [x] Run `python -m pytest -q tldw_Server_API/tests/Watchlists/test_folder_jobs.py`. Expect red because a folder revision alone cannot detect a gap in eligibility.
- [x] Use domain `smart_folders`, queue `default`, durable owner-bound request IDs and idempotency keys including revision, eligibility period, mode and continuation. Persist dispatch intent in the source transaction. After commit dispatch pending delivery, and scope changes. On startup and periodically, reconcile durable pending events for active owners using the server’s registered-user inventory, including the configured single user. No dependency on another feed arrival.
- [x] Register `smart_folder_jobs_task` through `provide_content_jobs_worker_specs` on the Watchlists route and mirror the reading digest start, handle and shutdown paths. Ensure shutdown drains or releases work exactly once. Process bounded pages off the request loop. Check owner, revision, pause, cancellation and permission before each batch and publication. Record progress with `update_job_progress`, safe failure reasons and resumable cursors.
- [x] Fence each attempt with a durable claim generation and current lease. Recheck before every outbound request. Require matching ownership in the transaction updating cursors, publications and effects. Lease loss must disable the old handler even when its renewal loop exits independently. Test two workers by expiring one between pages, letting the second take over and waking the first. Assert that the old handler cannot advance progress, call a provider, publish or file.
- [x] Repeat the same command. Expect green. Exercise duplicate leases, interrupted dispatch, cancellation, restart and missing owner. Run `python -m pytest -q tldw_Server_API/tests/Services/test_startup_content_jobs_pollers.py tldw_Server_API/tests/Services/test_shutdown_reading_study_companion_jobs_workers.py`.
- [x] Apply the commit gate. `git commit --only -m "Recover interrupted folder scans without replaying stale work ($taskId)" -- $slice`.

### Task 10 — Expose folder management and cross-source reader endpoints

**Files** `+API/endpoints/smart_folders.py`, `API/endpoints/watchlists.py`, `API/schemas/smart_folders.py`, `DB/smart_folders.py`, `W/folders.py`, `W/reader_state.py`. **Test** `T/test_folder_api.py`.

**Interfaces**

- **Consumes** Tasks 3–9 selections, definition save, scans, progress and owner-scoped stores.
- **Produces** `FolderService.page(uid: UUID, cursor: str | None, unread_only: bool, limit: int) -> FolderPage` returns `groups`, `next_cursor`, `unread`, `revision` and `health`. Define `FolderPage` with `ArticleGroup(uid, entry_uids, unread, version, representative, copies, reasons)` and `FolderHealth(state, complete, processed, total, last_success_at, reason_code, retryable)` in the folder schemas. Use `ArticleSummary(uid, source_uid, source_name, title, url, summary, published_at, arrival_seq, is_read, shared_read, local_read, reviewed, read_version)` for the representative and represented copies. Include per-copy match evidence, scope and decision versions. Bound copy lists with a group-versioned cursor and GET `/{uid}/groups/{group_uid}/copies`. No per-entry detail requests. Task 12 completes exact grouping before Stage 2 ships.

- [x] Write `test_cross_monitor_selection_is_owner_scoped`. Seed A+B from separate monitors and one push without a job. Assert `len(page["groups"]) == 3`. Mark a snapshot read with no selected Watchlist. Assert `changed == 3` and `other_user_response.status_code == 404`.
- [x] Run `python -m pytest -q tldw_Server_API/tests/Watchlists/test_folder_api.py`. Expect red because the old batch path requires one Watchlist ID.
- [x] Mount `/smart-folders` before dynamic Watchlist paths. Under that prefix add GET list, POST create, POST `/preview`, GET/PATCH/DELETE `/{uid:uuid}`, GET `/{uid}/items`, POST `/{uid}/rebuild`, GET `/operations/{operation_uid}` and POST cancel/retry on that operation. Reuse authenticated DB dependencies, existing rate limiting and typed error mapping. Use 201 on create, 202 for accepted work and 204 on delete.
- [x] Resolve folder, page, group, entry and filtered selections in `/read-selections`. Validate immutable targets again in `/read-actions`. Sort newest first with UID tie-break, derive counts from membership and reject stale cursors. Delete folder-only state and grants, cancel work, leave originals alone. Keep unsupported modes gated.
- [x] Declare static paths before the UUID detail route. Bind the requested action and server-resolved selection intent to every snapshot, including filtered and grouped copies. Test cross-mode replay, explicit review, stable pagination and a populated reader page with no extra detail requests.
- [x] Repeat the same command. Expect green. Check static route order, invalid scopes, foreign operations, changed membership between selection and commit, bulk partial failures and pagination without re-evaluation.
- [x] Apply the commit gate. `git commit --only -m "Serve folder actions across feeds with verified targets ($taskId)" -- $slice`.

### Task 11 — Build the topic folder editor and reader

**Files** `+UI/types/smart-folders.ts`, `+UI/services/smart-folders.ts`, `UI/store/watchlists.tsx`, `R/WatchlistsPlaygroundPage.tsx`, `R/ItemsTab/ItemsTab.tsx`, `+R/ItemsTab/SmartFolderEditor.tsx`, `+R/ItemsTab/SmartFolderReader.tsx`, `UI/assets/locale/en/watchlists.json`. **Test** `R/ItemsTab/__tests__/SmartFolderReader.test.tsx`.

**Interfaces**

- **Consumes** Tasks 5 and 10 preference, read controls and Smart Folder routes.
- **Produces** typed `previewFolder(draft: FolderDraft): Promise<Preview>` and `loadFolderPage(uid: string, cursor?: string, unreadOnly?: boolean): Promise<FolderPage>` using `bgRequest`. Type `Preview` as the server sample plus operation UID, completion flag, counts and change summary. Store a discriminated reader context `source | all | folder` independent of view presets.

- [x] Write `restores the previous source and keeps Saved Views separate`. Create inside one Watchlist and from All sources. Assert `expect(savedScopes).toEqual([currentWatchlistScope, allSourcesScope])` and `expect(saveView).not.toHaveBeenCalled()`.
- [x] Run `bun run --cwd apps/packages/ui vitest run src/components/Option/Watchlists/ItemsTab/__tests__/SmartFolderReader.test.tsx --maxWorkers=1 --no-file-parallelism`. Expect red because no dedicated folder selection exists.
- [x] Add source navigation, badges, a global entry and folder scope labels. Preserve source, page and temporary filters when entering/leaving. Support create, edit, delete, rule testing with an article, date controls, progress, preview diff, reasons, retry and rebuild. Ignore late responses for previous selections.
- [x] Reuse existing reader rows and explicit read/review controls with focus restoration, live regions, keyboard access, original links and All/Unread. Keep automatic filing and semantic controls gated until their stages.
- [x] Render row summaries, source identities, expandable exact copies, reasons, review and per-context read status from the page response. Verify multiple rows load without one request per entry and that selecting a single copy does not expand a review decision.
- [x] Repeat the same command. Expect green. Test stale search responses, zero versus partial counts, accessible keyboard navigation and a cross-Watchlist action without the old “Select a Watchlist first” error.
- [x] Apply the commit gate. `git commit --only -m "Let readers preview and browse topics without changing Saved Views ($taskId)" -- $slice`.

### Task 12 — Group exact copies before paging and counting

**Files** `+W/folder_groups.py`, `W/reader_state.py`, `W/folder_scan.py`, `W/folders.py`, `DB/smart_folders.py`, `DB/watchlist_reader_state.py`, `API/schemas/smart_folders.py`, `API/endpoints/smart_folders.py`, `UI/types/smart-folders.ts`, `R/ItemsTab/SmartFolderReader.tsx`, `R/ItemsTab/__tests__/SmartFolderReader.test.tsx`. **Test** `T/test_folder_groups.py`.

**Interfaces**

- **Consumes** Tasks 2–4 `article_key`, Shared at eligibility, frozen source and Collections links, plus Task 10 paging.
- **Produces** `group_entries(entries: Sequence[Entry], mode: str) -> list[ArticleGroup]` with `Entry(uid, url, arrival_seq, is_read)` and the full Task 10 `ArticleGroup` contract.

- [x] Write `test_exact_group_uses_the_original_visible_copies`. Seed two tracking variants and another copy outside scope. Assert `len(groups) == 1`, `group.unread is True` and `updated == {a, b}`. Assert `article_key(url_a) != article_key(url_b)` for different `ref` values and distinct hash routes.
- [x] Run `python -m pytest -q tldw_Server_API/tests/Watchlists/test_folder_groups.py`. Expect red because fetch normalization conflates potentially different articles.
- [x] Persist conservative group keys for authorized matching entries only. Default to `exact`, support `separate`. Aggregate unread with any unread member before paging. Version group membership. Allow expansion to one copy. A late arrival can reopen a group. Reject growing selections. Explicit review and combined actions require individually selected copies.
- [x] Bind read actions to confirmed group versions, with independent review of selected copies. Read a tracking-variant group and check one badge, two source decisions and a single linked write. Validate counts and expansion before and after a new duplicate arrives.
- [x] Repeat the same command. Expect green. Test mixed statuses, separate entries, disappearing members, stale selections, ambiguous or reused URLs, keyboard expansion and no implicit human review.
- [x] Apply the commit gate. `git commit --only -m "Limit read propagation to represented copies ($taskId)" -- $slice`.

**Stage gate.** Run `python -m pytest -q tldw_Server_API/tests/Watchlists -k "folder or reader or triage"` and `bun run --cwd apps/packages/ui test:watchlists:a11y`. Require the original Saved Views suite to pass. Require exact grouping and verified cross-source actions before release.

## Stage 3 — Safe filing and duplicates

**Status** Complete

**Verification for TASK-15507 and TASK-15508.** All 497 selected SQLite backend tests and 140 Updates UI tests passed. Seven PostgreSQL checks remain unverified because the fixture could not start the database. Confirmed on the worker path that overlapping automatic filings respect newer manual decisions, undo restores only eligible targets and a pause never authorizes the backlog. Saved history requires a fresh full preview after publication. The owner allowlist remains in effect. Frontend typechecking passed and the shared UI diagnostics were unchanged.

**Goal** Allow independent review queues and make automatic filing reversible.

**Exit criteria** All four folder settings combinations work with both account preferences. Undo cannot erase a newer decision or clear an unrelated copy.

### Task 13 — Authorize filing and undo per affected target

**Files** `+W/filing.py`, `+DB/folder_filing.py`, `W/reader_state.py`, `DB/watchlist_reader_state.py`, `W/folders.py`, `W/reading_sync.py`, `W/folder_scan.py`, `W/folder_jobs.py`, `DB/watchlist_reader_schema.py`, `API/schemas/smart_folders.py`. **Test** `T/test_folder_filing.py`.

**Interfaces**

- **Consumes** Tasks 4, 8, 9 and 12 selection snapshots, worker publication checks and grouped read targets.
- **Produces** `ReaderService.local_read(folder_uid: UUID, entry_uid: UUID, eligible_seq: int) -> bool`, `FilingService.file(selection: Selection, *, folder_uid: UUID, preview_uid: UUID | None) -> FilingBatch` and `undo(batch_uid: UUID) -> ReadResult`. `FilingBatch` contains UID, revision, counts, time and eligible target IDs. Store the source and linked article read versions, manual unread protection and independent undo eligibility per target.

- [x] Write `test_overlapping_filings_protect_newer_manual_unread`. File in two folders, undo the first and assert `source.is_read`. Undo the second and assert `not source.is_read`. Repeat after a same-value human decision and assert `undo.changed == 0`. Include a new copy linked to a manually unread Collections article.
- [x] Run `python -m pytest -q tldw_Server_API/tests/Watchlists/test_folder_filing.py`. Expect red because one reviewed flag cannot distinguish independent filing contributions.
- [x] Implement every row of the read-state action table. Seed independent Local from Shared at arrival or historical eligibility, including delayed results. An independent read clears Source and eligible Collections only alongside that Local. Independent unread stays local. Preserve Local across re-entry. Preview changes to tracking, take fresh snapshots on switching to independent and discard private overrides on return to shared.
- [x] Allow only a published member whose original inputs and uninterrupted authority satisfy Tasks 7–8 after its revision’s filing boundary, or a complete, unexpired, explicitly approved historical snapshot. Compare immutable identities and versions, including linked targets and preference. Reject widened or replaced sets. Skip newer decisions. Skip protected targets unless explicitly included in the confirmed snapshot. A newly eligible copy cannot override a protected linked article. Pause writes while revisions are changing or stale.
- [x] Persist prior values, operation IDs and contributions to each source and Collections target. Never change Shared, Local or human review on automatic clearance. End old contributions on manual decisions. Explicit unread protects the linked article even against a later copy. Only a subsequent explicit read or approved historical filing can lift that protection. An undo removes its own contribution. Restore the original state exactly once when the last valid contribution goes away. Never restore an originally read target to unread. Invalidate expired, deleted, disconnected and superseded targets with reasons. Suppress replay after undo.
- [x] Parameterize nine actions, four settings combinations and both preferences. Test `test_edit_retires_prior_filing_authority` with an old-only arrival, a new-only arrival, a previously unmatched historical entry and an old delayed semantic result. Exercise cancellation, failure and retry. Only the new-only arrival may file after publication. Compare delayed inference with missing input later supplied. Only unchanged original inputs may file. Test both orders of a manual read and a delayed result for Local inheritance.
- [x] Repeat the same command. Expect green. Check 1,240 historical matches and 320 unread entries. Normal save changes zero. Verify approved scope only, changed preview, canceled replacement, late retry, expired copy and both undo orders using Hypothesis sequences.
- [x] Apply the commit gate. `git commit --only -m "Make automatic source clearance explicit and reversible ($taskId)" -- $slice`.

### Task 14 — Ship filing controls, history and pause together

**Files** `API/endpoints/smart_folders.py`, `API/schemas/smart_folders.py`, `W/folders.py`, `W/folder_jobs.py`, `UI/types/smart-folders.ts`, `UI/services/smart-folders.ts`, `R/ItemsTab/SmartFolderEditor.tsx`, `R/ItemsTab/SmartFolderReader.tsx`, `+R/ItemsTab/FilingHistory.tsx`, `+R/ItemsTab/__tests__/FilingHistory.test.tsx`, `UI/assets/locale/en/watchlists.json`. **Test** `T/test_folder_filing_api.py`.

**Interfaces**

- **Consumes** Task 13 `FilingBatch` and `ReadResult`. Reuse Task 10 operation status and revision checks.
- **Produces** `POST /smart-folders/{uid}/filing` with `preview_uid`, `GET /smart-folders/{uid}/filing`, `POST /smart-folders/{uid}/filing/{batch_uid}/undo` and `PATCH /smart-folders/{uid}` with `pause: none | filing | processing`.

- [x] Write `test_resume_cannot_file_the_backlog`. Pause filing and ingest. Assert `membership_count == 1 and changed == 0`. Pause processing and assert `provider_calls == 0`. Resume and assert `pending_historical_confirmation is True` for missed filing.
- [x] Run `python -m pytest -q tldw_Server_API/tests/Watchlists/test_folder_filing_api.py`. Expect red because pausing and explicit history authorization have no resource.
- [x] Wire endpoints and reject stale revisions, foreign batches and partial previews. Filing pause keeps membership live. Processing pause fences queued work and provider dispatch while access removal, retention, reading and undo continue. Resume with a new boundary. Never authorize old work implicitly.
- [x] Add `R/ItemsTab/__tests__/FilingHistory.test.tsx` first. Assert `expect(retroactiveCheckbox).not.toBeChecked()`. Verify separate counts, protected entries, partial results, grouped expansion and an undo opportunity before deletion. Run `bun run --cwd apps/packages/ui vitest run FilingHistory.test.tsx` red.
- [x] Implement two independent settings, two pause choices, the unchecked historical option, automatic filing attribution, history, affected rows, undo and confirmation before deleting outstanding history. Refresh counts from the server.
- [x] Repeat the same command. Expect green. Repeat the Vitest command green. Check cross-owner denial, cancel/retry, keyboard focus, leaving articles intact on delete and that no controls are enabled for partial approval.
- [x] Apply the commit gate. `git commit --only -m "Ship filing only with pause, history and undo controls ($taskId)" -- $slice`.

**Stage gate.** Run `python -m pytest -q tldw_Server_API/tests/Watchlists -k "reader or folder or reports"` and `bun run --cwd apps/packages/ui vitest run src/components/Option/Watchlists/ItemsTab --maxWorkers=1`. Rehearse undo before enabling automatic filing. Each folder still defaults to filing on user read.

## Stage 4 — Semantic processing

**Status** Complete

**Verification for TASK-15509 through TASK-15511.** The backend stage check passed 558 tests. The repository fixture skipped nine PostgreSQL checks because the service was unavailable. All 39 consent and reader checks and all 47 combined UI regressions passed. Web typechecking passed. The shared package retained its 48 baseline diagnostics. Transport tests used a real offline encoder and mocked HTTP destinations. No unapproved requests reached the adapter. Independent review covered intervening history, revocation, duplicate names, preview cancellation, direct similarity, stale clusters and tie handling. The editor starts local and uses adjustable relevance and grouping thresholds of 0.8 and 0.9. A remote provider without an immutable model revision requires an authorized rebuild to compare groups across scans. No rollout was enabled.

**Goal** Add semantic rules and optional similarity grouping without broadening remote access.

**Exit criteria** Deterministic rules work offline. No worker can contact an unapproved destination or implicitly clear related stories.

### Task 15 — Enforce named-provider grants before every request

**Files** `+W/folder_embeddings.py`, `+DB/folder_grants.py`, `W/folder_jobs.py`, `S/smart_folder_jobs_worker.py`, `API/schemas/smart_folders.py`, `API/endpoints/smart_folders.py`. **Test** `T/test_folder_grants.py`.

**Interfaces**

- **Consumes** Task 9 owner-scoped Jobs and Task 7 scope versions. Use the existing embedding policy and server-configured provider registry. Use the single-provider executor protocol from `tldw_Server_API/app/core/Embeddings/orchestrator.py`.
- **Produces** `async FolderEmbeddings.embed(request: EmbedRequest) -> list[list[float]]` and `GET /smart-folders/providers`, `POST /smart-folders/grants`, `DELETE /smart-folders/grants/{uid}`. Return server-configured provider choices without credentials. `EmbedRequest` identifies the draft or revision, authorized selector versions, entry references, operation and grant, never raw text in Jobs.

- [x] Write `test_revoke_between_batches_prevents_next_dispatch`. Give the worker two batches. Revoke after one. Assert `destinations == [approved_endpoint]` and `fallback_calls == []`. Force provider failure and repeat with a configured remote default and no grant. Assert `remote_calls == 0` without permission.
- [x] Run `python -m pytest -q tldw_Server_API/tests/Watchlists/test_folder_grants.py`. Expect red because generic embedding jobs resolve provider defaults and can fall back.
- [x] Persist owner, purpose, draft/preview or folder, approved topic and fields, dynamic selectors, historical interval, future permission, exact endpoint identity, provider, model, generation and revocation state. Preview-only grants expire on completion, cancellation or timeout. Changes outside the grant require fresh opt-in. Never accept arbitrary destinations from the browser.
- [x] Use a dedicated folder job type. Resolve text only after checking server policy, current owner, scope, eligibility, revision, pause and grant. Use a pinned single-provider transport with no provider or endpoint substitution. Recheck before each outbound attempt, including retries, and before accepting a response. Discard stale results and redact inputs from errors and logs.
- [x] Exempt verified in-process execution from remote grants. Resolve aliases to their actual transport before deciding. A provider called `local` with an API URL requires explicit named endpoint permission unless the transport is proven local. Fail closed for unknown destinations and refuse redirects. Check Task 9’s current execution claim before every attempt. Reuse vectors only within owner, content version, preprocessing, provider, model revision and dimension. Do not delegate to the text-bearing Collections queue or media fallback path.
- [x] Mount `GET /smart-folders/providers` before the UUID route. Use authenticated TestClient to assert 200 and a provider list. Alias `local` to a mocked off-host endpoint. Assert zero HTTP requests without a grant on preview, creation, retry and similarity grouping. Verify a real in-process adapter works offline.
- [x] Repeat the same command. Expect green. Test expired preview, newly added source under an authorized dynamic selector, expanded history, provider switch, wrong owner, late response, retries and zero remote requests on local failure. Use spies at the actual outbound adapter.
- [x] Apply the commit gate. `git commit --only -m "Bind folder embeddings to current provider consent ($taskId)" -- $slice`.

### Task 16 — Evaluate hybrid rules and group similar coverage

**Files** `W/folder_rules.py`, `W/folder_groups.py`, `W/folder_scan.py`, `W/folder_jobs.py`, `W/folders.py`, `DB/smart_folders.py`, `API/schemas/smart_folders.py`. **Test** `T/test_folder_semantics.py`.

**Interfaces**

- **Consumes** Tasks 6, 8, 12 and 15 pending clauses, authorized vectors and exact groups.
- **Produces** `score_topic(topic: Sequence[float], article: Sequence[float]) -> float` and `cluster_groups(groups: Sequence[ArticleGroup], vectors: Mapping[UUID, Sequence[float]], threshold: float) -> list[Cluster]`. A `Cluster` retains the ordered exact groups, representative and unread article count.

- [x] Write `test_similarity_is_not_read_equivalence`. Use fixed vectors with A near B and B near C but A below C’s threshold. With A first, assert `cluster_ids == [[a, b], [c]]`. Read A and assert `b.is_read is False`.
- [x] Run `python -m pytest -q tldw_Server_API/tests/Watchlists/test_folder_semantics.py`. Expect red because there is no independent semantic or cluster decision.
- [x] Score cosine similarity against the visible topic threshold. Reject zero, non-finite or incompatible vectors as unavailable. Return score and threshold in reasons. Evaluate only pending decisive branches. Unknown, provider failure and missing vectors cannot become positive through negation. Keep previews and jobs on the same path.
- [x] Use a separate similarity threshold and at most 32 candidates per representative from the existing vector search service or an injected bounded test double. Filter by authorized owner, folder revision, model and exact-group IDs before scoring. Order ties by stable UID. Require a direct representative match and deterministically recompute impacted groups on changes. Persist groups before paging. Count unread clusters and unread articles inside them. Keep exact results labeled incomplete when grouping is unavailable.
- [x] Repeat the same command. Expect green. Test threshold equality, shuffled arrivals, edit/removal, rebuild equivalence, OR short-circuit with no calls, and cluster expansion without mutation.
- [x] Apply the commit gate. `git commit --only -m "Separate semantic relevance from read propagation ($taskId)" -- $slice`.

### Task 17 — Display consent and match evidence

**Files** `UI/types/smart-folders.ts`, `UI/services/smart-folders.ts`, `R/ItemsTab/SmartFolderEditor.tsx`, `R/ItemsTab/SmartFolderReader.tsx`, `+R/ItemsTab/FolderProviderConsent.tsx`, `UI/assets/locale/en/watchlists.json`. **Test** `R/ItemsTab/__tests__/FolderProviderConsent.test.tsx`.

**Interfaces**

- **Consumes** Tasks 15–16 grants, scores, cluster pages and provider health.
- **Produces** `grantFolderProcessing(input: GrantRequest): Promise<Grant>` and `revokeFolderProcessing(uid: string): Promise<void>`. Mirror the server’s preview and ongoing purposes and expiry.

- [x] Write `requires separate consent for preview and ongoing processing`. Enter a topic with no local model. Assert `expect(grant).not.toHaveBeenCalled()` and `expect(remotePreview).not.toHaveBeenCalled()`. Permit preview only and assert `expect(ongoingEnabled).toBe(false)` after it ends.
- [x] Run `bun run --cwd apps/packages/ui vitest run src/components/Option/Watchlists/ItemsTab/__tests__/FolderProviderConsent.test.tsx --maxWorkers=1 --no-file-parallelism`. Expect red because the editor has no provider disclosure or purpose-specific controls.
- [x] Add optional semantic clauses, separate relevance and grouping thresholds, local-first selection and deterministic fallback offered to the reader. Explain provider, destination, model, fields sent, history, selected sources, future additions and independent ingestion settings. No preselection. Allow revocation and renewal.
- [x] Show Why matched, reasons for misses, unavailable results and retry. Render expandable similarity clusters with exact subgroups. Require explicit selection to review multiple copies.
- [x] Repeat the same command. Expect green. Test preview expiration, changed destination, disabled grants, keyboard access, no read on expand and provider errors without leaking text.
- [x] Apply the commit gate. `git commit --only -m "Explain semantic matches and require affirmative remote consent ($taskId)" -- $slice`.

**Stage gate.** Run `python -m pytest -q tldw_Server_API/tests/Watchlists -k "folder or reader"` and `bun run --cwd apps/packages/ui vitest run FolderProviderConsent.test.tsx SmartFolderReader.test.tsx`. Require transport spies to show zero unapproved calls. Fail closed if no pinned provider adapter is available.

## Stage 5 — Controls, recovery and rollout

**Status** Implementation complete. Live PostgreSQL verification pending.

**Verification for TASK-15512 through TASK-15516.** The release checks exposed a stale companion review request, missing reader columns on fresh Collections and Media-first installations, and six obsolete Watchlists test expectations. The revised request supplies the observed identity and version. Both bootstrap orders now supply the columns directly. Upgrade tests preserve existing values across restarts. The UI tests use current labels, service responses and viewport controls. Independent task reviews accepted the fixes.

- The combined Watchlists and Collections suite passed 1,433 tests with one unexpected pass on the OPML reimport case. Of 38 skips, 33 needed PostgreSQL and five needed live feeds or ingestion. A separate startup-order and migration run passed 103 checks and skipped two live PostgreSQL tests. The worker lifecycle checks passed 43 tests. Forty additional dependency, schema, lifecycle, lease and quota checks passed. These runs overlap.
- Watchlists core coverage reached 2,735 of 2,909 changed statements (94.02%) and 2,649 of 2,808 statements in new modules (94.34%). The entire package reached 75.27%. Bandit scanned 81 changed Python files with zero scan errors or application findings. The test findings were assertion warnings and ten pre-existing WebSub test credential warnings.
- The shared UI run passed 810 tests in 154 files with a 60-second default timeout. Scale passed 67, formatting and adapter tests passed nine, and accessibility passed 111 on its own after one quick-setup timeout during overlapping runs. The frontend typecheck passed. Shared UI retained the same 48 pre-existing TypeScript diagnostics as before implementation. Web lint had zero errors and 175 existing warnings.
- Chromium passed three fresh and six migrated checks with no skips using isolated SQLite, real API handlers and Jobs, synthetic articles and simulated provider responses. Keyboard focus and narrow-screen layout were checked visually. The Next.js development badge overlapped a line of mobile help. These runs did not exercise a screen reader, production authentication or a real remote embedding service.
- On an Intel Core i5-14500 with Windows, Python 3.13.3 and SQLite 3.49.1, 50,000 retained articles produced warm p95 times of 50.36 ms per page and 39.79 ms per badge refresh, at most seven reads per page and zero provider calls. A 12,500-entry source exclusion held the writer for about 3.61 seconds. Similarity publication for 2,048 vectors of 384 dimensions took about 6.1 seconds with a longest write transaction of 639 ms. The isolated SQLite backup and restore passed two reopens.
- Keep rollout disabled until the PostgreSQL fixture can exercise migration, restore, concurrent workers, query plans and timing. The repository fixture reported no PostgreSQL service or Docker. The SQL contract checks alone cannot establish these properties. See the [runbook](../../Runbooks/watchlists_smart_folders.md).

**Goal** Let users correct matches and diagnose incomplete processing, then prove the workflow survives load and recovery.

**Exit criteria** A clean install and a migrated reader pass the same acceptance journey. There are no duplicate clearances, missing review warnings or unauthorized remote requests.

### Task 18 — Apply manual exceptions with durable precedence

**Files** `DB/smart_folders.py`, `DB/watchlist_reader_schema.py`, `W/folders.py`, `W/folder_scan.py`, `API/endpoints/smart_folders.py`, `API/schemas/smart_folders.py`. **Test** `T/test_folder_exceptions.py`.

**Interfaces**

- **Consumes** Tasks 7–9 effective scope and revision handling, and Task 13 historical safeguards.
- **Produces** `FolderService.set_exception(uid: UUID, target_uid: UUID, kind: str | None, expected_revision: int) -> Folder`. Expose `PUT /smart-folders/{uid}/exceptions/{target_uid}` with `include_entry`, `exclude_entry`, `exclude_source` or null to remove.

- [x] Write `test_include_cannot_override_excluded_source`. Include an entry and exclude its source. Assert `entry_uid not in member_ids`. Remove the source exception, rebuild, then assert `entry_uid in member_ids and filed == 0`.
- [x] Run `python -m pytest -q tldw_Server_API/tests/Watchlists/test_folder_exceptions.py`. Expect red because folder membership currently follows only the rule and scope.
- [x] Enforce owner, retention, eligibility and effective scope before source exclusion, entry exclusion, entry inclusion and finally rule evaluation. Persist exceptions under stable IDs. Never queue provider work for an already resolved exception.
- [x] Version changes, update only affected entries, preserve valid overrides through edit and rebuild and return reasons. Restored matches are history. Delete exceptions with their target or folder.
- [x] Repeat the same command. Expect green. Test inclusion outside scope, conflicting edits, staged results, expired entries, stale group selection and irreversible removal of permissions.
- [x] Apply the commit gate. `git commit --only -m "Let readers correct matches without broadening folder authority ($taskId)" -- $slice`.

### Task 19 — Expose health, exceptions and safe recovery

**Files** `R/ItemsTab/SmartFolderReader.tsx`, `R/ItemsTab/SmartFolderEditor.tsx`, `+R/ItemsTab/FolderHealth.tsx`, `UI/types/smart-folders.ts`, `UI/services/smart-folders.ts`, `UI/assets/locale/en/watchlists.json`, `W/folders.py`, `API/schemas/smart_folders.py`. **Test** `R/ItemsTab/__tests__/FolderHealth.test.tsx`.

**Interfaces**

- **Consumes** Tasks 9–10 operation status, Task 14 pause controls and Task 18 exceptions.
- **Produces** Task 10’s `FolderHealth` in TypeScript with `state`, `complete`, `processed`, `total`, `last_success_at`, `reason_code` and `retryable`. `setFolderException(uid: string, input: ExceptionChange): Promise<Folder>` in the UI service.

- [x] Write `does not report an incomplete queue as empty`. Fail a scan after four groups. Assert `expect(screen.getByText("Provider unavailable")).toBeVisible()` and `expect(screen.queryByText("0 unread")).toBeNull()`.
- [x] Run `bun run --cwd apps/packages/ui vitest run src/components/Option/Watchlists/ItemsTab/__tests__/FolderHealth.test.tsx --maxWorkers=1 --no-file-parallelism`. Expect red because operation progress is not represented in navigation.
- [x] Expose safe status, progress, retry and last successful counts. Label Updating, Filing paused, Processing paused, Awaiting permission and Provider unavailable. Keep prior results usable after failure, with scope removals applied immediately. Stop polling after terminal states and on unmount.
- [x] Offer Always include this article, Exclude this article and Exclude this source with an editable exception list. Show affected copies and reasons. Restore focus after retry, removal and navigation.
- [x] Repeat the same command. Expect green. Test each health state, stale responses, offline recovery, live announcements and removing one grouped copy while preserving the others.
- [x] Apply the commit gate. `git commit --only -m "Expose partial results and explain reader overrides ($taskId)" -- $slice`.

### Task 20 — Rehearse scale, upgrade and rollback

**Files** `T/test_watchlists_postgres_integration.py`, `T/test_watchlists_scale_load_api.py`, `DB/smart_folders.py`, `W/folder_jobs.py`, `Docs/Operations/Watchlists_Migration_Notes.md`. **Test** `T/test_folder_recovery.py`.

**Interfaces**

- **Consumes** Stages 1–4 migration, membership indexes, progress, cancellation and state transitions.
- **Produces** repeatable migration and recovery tests, plus an operator checklist with measured counts and batch limits.

- [x] Write `test_cancel_restart_and_rebuild_match_incremental`. Seed 50,000 synthetic entries across overlapping sources, take a snapshot, interrupt a scan and replay events out of order. Assert `rebuilt == incremental`, `len(applied_operation_ids) == len(set(applied_operation_ids))` and `read_path_provider_calls == 0`.
- [x] Run `python -m pytest -q tldw_Server_API/tests/Watchlists/test_folder_recovery.py`. Check that a crash after the last persisted delivery but before job acknowledgement exposes duplicate processing or a missing checkpoint. If already green, verify that a simulated lost checkpoint is detected.
- [x] Bound samples, worker pages, provider batches and similarity candidates with injected test limits. Count evaluations and database calls. Assert no article text scans or inference during open, paging and badge refresh. Check the SQLite plan uses owner and membership indexes. Repair excess scans and cursor gaps in the owning repository or worker.
- [x] Start with a maximum of two active scans and one outbound embedding request per owner, 200 rows per worker page and 32 texts per request. Share these limits across workers. Assert fairness for a second owner, cancellation by the next batch and zero additional calls after lease loss. On 50,000 retained rows measure 30 warm 50-row pages and badge refreshes on SQLite. Initial p95 targets are 500 ms per page and 250 ms for badges. Record hardware and timings. Require at most eight DB reads per page, independent of article count, and zero outbound requests on either path.
- [ ] Repeat the 50,000-entry workload and verify indexed owner and membership queries, page and badge latency, query counts and zero outbound calls using live PostgreSQL.
- [ ] Run the existing Postgres fixture against a pre-change schema, twice after upgrade, after interrupted backfill and after restore. Compare source/linked UID counts, read and review flags, exceptional decisions, unresolved links, unrelated alerts and per-user isolation. Document exact operator steps and observed outcomes.
- [x] During migration, inject an active reader, a push receipt, two opposing polling monitors and a failed second-store write. Interrupt before and after readiness. Resume twice. Assert one occurrence per delivery, correct per-monitor results, preserved personal state, latest explicit intent and no migration-triggered filing or inference.
- [x] Repeat the same command. Expect green. Repeat with different page sizes, simultaneous readers and mocked provider errors. Run the existing scale and PostgreSQL test modules separately. Record fixture skips and keep the live checks above open.
- [x] Apply the commit gate. `git commit --only -m "Prove rebuild and migration preserve reader decisions ($taskId)" -- $slice`.

### Task 21 — Prove the complete reader journey

**Files** `Docs/API-related/Watchlists_API.md`, `+Docs/Runbooks/watchlists_smart_folders.md`, `R/ItemsTab/SmartFolderReader.tsx`, `UI/services/smart-folders.ts`. **Test** `E/watchlists-smart-folders.spec.ts`.

**Interfaces**

- **Consumes** The full API, reader and Jobs flow. Use `E/watchlists-items.spec.ts` for Playwright fixtures, connection and authentication conventions.
- **Produces** a browser acceptance test with a disposable test user and a documented release checklist. Mock feed and embedding providers. Exercise real folder persistence.

- [x] Write `reads across verified sources without approving the briefing`. Seed A+B, out-of-scope C, one linked article and a separate independent folder. Assert `await expect(unreadBadge).toHaveText("1")` before reading and `await expect(needsReview).toBeVisible()` afterward. Include failure recovery and a reload.
- [x] Run `bun run --cwd apps/tldw-frontend playwright test e2e/workflows/watchlists-smart-folders.spec.ts --project=chromium`. Expect stale counts or missing target confirmation to fail the journey. If already green, confirm a simulated missing response presents a recoverable state instead of a false success.
- [x] Exercise both creation contexts, preview, one-click folder navigation, grouped read, direct Collections detail and bulk unread and Watchlists-only mode. Verify C, the independent queue, report warning, Saved Views and original URLs. Test review of one selected copy only.
- [x] Exercise pause, pending permission, retry, scoped exceptions, undo, deletion, keyboard navigation and narrow layout. Correct integration errors in reader and service. Document API shapes, conflicts, history safeguards, controls, linked reading and recovery using synthetic examples.
- [x] Repeat the same command. Expect green. Require a completed browser run, with no server-unavailable skip. Include the terminal release checks below before recording the stage complete.
- [x] Apply the commit gate. `git commit --only -m "Verify and document Smart Folders across Watchlists and Collections ($taskId)" -- $slice`.

## Release checks

Use an isolated test profile and a disposable database. Mock external services and use the repository PostgreSQL fixture. Start the test API and Jobs worker with the Watchlists route enabled before the browser run. Playwright uses the frontend workspace configuration and can start the WebUI. Preserve the configured authentication mode.

```powershell
python -m pytest -q tldw_Server_API/tests/Watchlists tldw_Server_API/tests/Collections
python -m pytest -q tldw_Server_API/tests/Services/test_startup_content_jobs_pollers.py tldw_Server_API/tests/Services/test_shutdown_reading_study_companion_jobs_workers.py
bun run --cwd apps/packages/ui vitest run src/components/Option/Watchlists src/components/Option/Items src/components/Option/Collections src/services/__tests__/watchlists --maxWorkers=1 --no-file-parallelism
bun run --cwd apps/packages/ui test:watchlists:scale
bun run --cwd apps/packages/ui test:watchlists:a11y
bun run --cwd apps/packages/ui tsc --noEmit
bun run --cwd apps/tldw-frontend typecheck
bun run --cwd apps/tldw-frontend lint
bun run --cwd apps/tldw-frontend playwright test e2e/workflows/watchlists-items.spec.ts e2e/workflows/watchlists-smart-folders.spec.ts --project=chromium
```

Run Bandit over the complete touched Python set in the active project environment. Use `python -m pytest --cov=tldw_Server_API.app.core.Watchlists --cov-report=term-missing tldw_Server_API/tests/Watchlists` and target over 80% coverage for new logic. Record red/green evidence, fixture availability, test counts, observed resource limits, manual accessibility results and any unrelated baseline failures. Fix new failures and findings. Run a whole-branch review against both design documents. The requester supplies the human-written Change summary required before merging an AI-authored PR.

### Final integration review · TASK-15517

**Status** Review complete. Two release blockers assigned to TASK-15518.

At `1127db962c`, independent review found cross-stage cases beyond the individual task tests. These checks apply to this branch before release.

- [x] Verify remote consent through direct source and Watchlist deletion and restore. Verify draft consent against the resolved feeds at approval, including changes between the sample and the queued preview. Use simulated transport and require zero unapproved calls.
- [x] Exercise a real pre-reader schema with a group-only monitor and existing articles. Preserve the owner’s inspection path, identify uncertain memberships and prevent silent changes to collection or automatic decisions.
- [x] Protect active polls against recovery during enrichment, recover abandoned polls, and avoid repeating article fetches for complete entries. Check retention on disabled and retired sources while preserving live copies and personal saves.
- [x] Verify the latest manual action wins per linked target after separate-store handoffs and restarts. Check shared and separate handling of an ignore-and-read patch.
- [x] Close confirmations and reject late selections when the owner changes. Check local midnight counts, Saved View Boolean filters and thread handling on the affected asynchronous routes.
- [x] Rerun affected checks and obtain an independent review of the corrective commits. Record any remaining verification limits.

**Verification for the corrective commits through `2383cc9a81`.** The full Watchlists run passed 1,221 tests and Collections passed 245. Across these runs 34 PostgreSQL checks and five live feed or ingestion checks were skipped. The OPML reimport test unexpectedly passed. Changed Watchlists core statement coverage was 2,812 of 2,991 (94.02%). New modules reached 94.25% and the entire Watchlists core reached 75.46%. The URL query order property passed in the full suite. Separate delivery runs hit an intermittent Hypothesis input generation health check. A bounded generator also stalled, so the original input domain and health checks remain intact.

The affected UI run passed 295 tests across 40 files. Three suites with updated cancellation assertions passed 53 overlapping cases. The frontend typecheck passed and the 48 shared UI diagnostics matched the baseline. Chromium passed all three fresh and six migrated checks with no skips on the corrected reader. Bandit covered 84 Python files, reporting only test assertions and the same ten legacy WebSub test warnings. The earlier stage results above describe their respective checkpoints.

**Upgrade impact.** Affected owners must review historical Updates even if folder rollout is disabled. Monitor runs and WebSub intake wait for them to confirm or discard uncertain group memberships and acknowledge the unverified archive. The archive stays read-only. Unproven ownership requires offline inspection. See the [read-state migration notes](../../Design/Watchlists_Smart_Folder_Read_State.md). The two live database checks in Task 20 remain open.

The independent review confirmed both original consent issues, the upgrade hold, active delivery claims, manual priority, retention and the four minor corrections. It identified two release blockers. A repeated poll can replace an enriched Collections summary with the feed teaser. A detached confirmation can outlive the owner boundary when navigation precedes an account change. TASK-15518 covers preservation of the enriched article and the lifetime of a pending confirmation.

### Release blockers · TASK-15518

**Status** Complete

- [x] Prove repeated polls and copies from a second monitor preserve the enriched title, summary, search text and expected embedding count. Keep per-monitor outcomes and avoid duplicate external work.
- [x] Navigate away while a confirmation is open, switch accounts, then deliver a late confirmation. Require dismissal with no stale submission.
- [x] Verify both paths with their surrounding suites, security checks and scoped diff inspection.

Repeat polls now preserve enriched Collections text when they reuse an article, even if the feed contains an inline snippet. A fresh article body can still update the title, summary and search index. Each confirmation independently observes account changes until it settles, including after navigation. The regression switches accounts after unmount, checks dismissal, then confirms that a late response cannot submit the previous selection.

**Verification for `2426afad1c` and `d485a85bd4`.** Both regressions failed before the fixes. Fifteen focused delivery tests passed with the normal fixtures. A further run of the surrounding polling, delivery, history, media and WebSub scenarios passed 103 checks. Forty reader tests and 68 related UI tests passed. These cases overlap earlier runs. Chromium passed three fresh and six migrated cases without skips or retries. Both profiles used the final confirmation code. The migrated profile also ran the final delivery changes. The frontend typecheck passed, shared UI retained its 48 baseline diagnostics and the final 84-file Bandit check reported zero application findings. The scoped review checked all six changed paths and repository diff whitespace. The full suites and coverage figures above precede these two scoped corrections. Live PostgreSQL verification remains open.

### Safe rollout and rollback

1. Rehearse backup and restore with synthetic data before enabling writes. Record each owner's migration checkpoint, ambiguous links and count deltas. Retry only incomplete batches. Block propagation for unresolved links.
2. Compare read-only folder projections against the original reader, then enable unified decisions for migrated users. Release deterministic folders with exact grouping. Enable automatic filing and remote processing only through their separate opt-ins.
3. On incorrect counts, pause new work, retain diagnostics and rebuild membership without filing. For incorrect filing, stop automatic actions and preview targeted undo. For provider issues, revoke the grant and confirm dispatch stops.
4. For application rollback, fence old Jobs and disable new writes first. Preserve the new decision history and pending operations. Keep additive columns. Older readers cannot express distinct read state, so keep them read-only until compatibility is verified. Rehearse backup restoration in isolation. Never restore over newer manual decisions or replay old grants.
