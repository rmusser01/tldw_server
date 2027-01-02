# How Smart Folders track read status

Part of the [Watchlists Smart Folders design](../superpowers/specs/2026-12-30-watchlists-smart-folders-design.md) · TASK-15492, following TASK-15491 · Proposed for review

## What a reader can count on

An article appears in *Local AI* and *Security*. Local AI automatically files it. By default the source and its linked Collections article leave their unread queues. Both folders still have an unread article. Marking the article read in Local AI clears both folder badges unless Security has independent tracking. The article still needs explicit human review before a briefing can describe it as reviewed.

## Account preference

**Unified reading** is the default. Read and unread actions synchronize between Watchlists and verified Collections articles belonging to the same user. **Watchlists only** isolates Collections in both directions. Source and folder behavior within Watchlists stays the same.

Show the setting in Reading settings and summarize its impact in folder previews. Changing it affects subsequent decisions. It never rewrites history, reconciles mismatched flags in bulk or replays missed actions. Invalidate pending cross-product writes and historical confirmations from the old preference. Switching back on requires a fresh action to synchronize an existing discrepancy.

## Two independent choices per folder

| When the source becomes read | How the folder tracks reads | What a new, unread match does |
| --- | --- | --- |
| On read (default) | Shared (default) | Stays unread in the feed and shared folders until marked read in either place. |
| On filing | Shared | Clears the feed. Stays unread in shared folders until a shared read action. |
| On read | Independent | Stays unread here even if read elsewhere. Reading here also clears the feed. |
| On filing | Independent | Clears the feed and waits for an independent read here. |

Another folder may clear the same source sooner. Multiple automatic matches change a source badge only once. Display **Automatically filed** with the folder name and an undo action wherever the automatic decision still applies.

## Separate reading from human review

Keep the existing `reviewed` flag for explicit human review. The [report readiness check](../../tldw_Server_API/app/core/Watchlists/report_evidence.py) and evidence labels continue to rely on it. **Mark reviewed** and **Remove review** change only this flag. Offer **Mark read and reviewed** as an explicit combined action. Reading, filing, syncing, undoing a filing or removing a review cannot silently change the other decision.

Review applies only to explicitly selected source entries. In a group, expose **Mark reviewed** for the inspected copy. To review multiple copies, expand the group, select the entries and confirm the count. The same selection limit applies to combined read and review. Similarity or a shared URL never expands a review decision.

Track source read status separately, with an origin and a version. Use source read status for the ordinary Unread filter and badges. Use human review for Reviewed, Needs review and report warnings. Preserve existing Saved View definitions. Interpret a saved Unread filter using read state and an explicit review constraint using review state. Distinguish them in API payloads. Keep existing review controls available even when an article is already read. The [reader](../../apps/packages/ui/src/components/Option/Watchlists/ItemsTab/ItemsTab.tsx) must select bulk targets by the requested action.

**Shared** is one reading decision per source entry across shared folders. It starts equal to the original source read status. Preserve it before a source-only change, even if a folder will match later. **Local** is one decision per independent folder and source entry. Initialize it from Shared at eligibility, before automatic filing. For new arrivals use ingestion time. For historical entries use the change that made them eligible. Capture this snapshot or reconstruct it from versioned decisions. A delayed semantic result must not change which state is inherited.

## Action table

Each row describes one action, applied to its verified targets. An automatic source clearance never becomes a human read event. A dash means unchanged. The Collections column applies to linked articles in Unified mode.

| Action | Source | Shared | Local | Collections |
| --- | --- | --- | --- | --- |
| Preview, open a list or expand a group | — | — | — | — |
| Save or rebuild membership | — | — | Initialize once if independent | — |
| Authorized automatic filing | Read | — | — | Read if eligible |
| Mark read or unread in a source, run detail, Saved View or shared folder | Requested state | Requested state | — | Requested state |
| Mark read in an independent folder | Read | — | Read here only | Read |
| Mark unread in an independent folder | — | — | Unread here only | — |
| Mark read or unread directly in Collections, Unified mode | Requested state | Requested state | — | Requested state |
| Mark read or unread directly in Collections, Watchlists only | — | — | — | Requested state |
| Mark reviewed or remove review | — | — | — | — |

Apply explicit intent even when the initiating flag is already at the requested value. For example, choosing **Mark read** on an automatically cleared source must still clear Shared. Record a newer manual decision even if the boolean stays the same. Do not infer a read from selection, scrolling, a browser visit, archiving, tag changes, refreshing a feed or recomputing membership.

An explicit **Mark unread** protects the affected targets from ongoing automatic filing until the user marks them read again or explicitly includes them in a confirmed historical filing. This applies even when a later copy has a new source entry ID. The new copy can clear its own feed, but the linked Collections article stays unread if protected. Show protected targets separately in previews. Manual actions confined to an independent queue leave the other targets alone.

### Linking Collections safely

- **Provenance.** Keep an owner-scoped mapping from stable source occurrence to stable Collections article, recorded at ingestion. Several feed copies can map to one article. Verify that the article still corresponds to the entry before use. The [Collections upsert](../../tldw_Server_API/app/core/DB_Management/Collections_DB.py) can match by URL or content hash and replace source metadata. Its last source ID, a coincidentally equal numeric ID, a similar title or a hash alone cannot establish a link. Keep unresolved matches separate and show the skipped count.
- **One action, one target set.** A Watchlists action updates the selected entries and each distinct, verified Collections counterpart once. A mirrored write never triggers a second action. If feeds A and B are in a folder and C is outside it, reading the A+B group updates Collections once and leaves C alone. A direct user action on the Collections article targets all its current verified copies. Show the affected feeds and count before applying a multi-copy change. Independent queues remain separate.
- **Preserve other state.** Use explicit read intent in [unified item actions](../../tldw_Server_API/app/api/v1/endpoints/items.py) and the reading-list bulk alias. Map legacy `set_status=read` to a read action. Expose a distinct unread action. Keep the read indicator and `read_at` consistent independently of saved or archived placement, favorites, notes and tags. An archive, restore or re-ingestion must never produce a spurious unread event. Never recreate a deleted counterpart.
- **Concurrency.** Freeze target IDs, link versions, preference version and an operation ID. Check ownership and target versions again at commit. Apply state and provenance transactionally in the shared store. If stores differ, persist an idempotent pending write with the originating decision. Retry only while versions and permission still agree. Reject a stale interactive update with a refresh prompt. Skip stale automatic work. Report pending, skipped and failed targets and refresh all affected counts.

## Undo automatic filing

Keep a per-user history of automatic filing batches. Show the folder, time, revision, affected source entries and distinct Collections changes. Offer **View affected articles** and **Undo filing** after a batch and in folder history. Store IDs and prior read values with their versions, without copying article text.

Track which automatic filings still justify each clearance, including overlapping folders that found it already cleared by another filing. Undo removes only that batch's contribution. Restore the prior value only if the last applicable automatic contribution is gone, the same target and link are still valid, the preference permits the write and no newer manual decision intervened. Never turn a previously read article unread. Protect each target separately and explain every skipped change. Undo changes neither membership, Shared, Local nor human review.

A manual decision ends the influence of older automatic contributions on that target. Record undo as a completed action so retries and rebuilds cannot file it again. Undoing twice has no additional effect. Preserve undo for retained targets while the folder exists. Offer undo before folder deletion and make clear that deleting the folder keeps its prior read decisions.

## Grouping and counts

Match and authorize entries before grouping. Use the same targets for individual and bulk actions.

| Interaction | Entries affected |
| --- | --- |
| Read a source entry or one expanded copy | Only that entry and its eligible Collections counterpart |
| Read an exact URL group | Every represented copy in the selected group, plus verified counterparts |
| Expand a similarity cluster | None |
| Read an article in a similarity cluster | Only that article, its represented exact copies and verified counterparts |
| Mark a selection or filtered result read | The confirmed snapshot, with distinct article, source entry and linked Collections counts |

In Watchlists-only mode omit all counterpart writes. A group is unread while any represented copy is unread in that context. Count it once. In similarity mode count unread clusters and show unread articles within each. Separate-entry mode counts each successful occurrence. Sources count their eligible entries. Collections counts its own articles. Never sum folder badges to derive a global total.

An unread copy arriving later can reopen a group without undoing an earlier read on its linked Collections article. If a group grows after selection, use only the confirmed snapshot or refresh and confirm again.

## Migration and changes

- Preserve each existing review. Seed source and shared reads from the legacy flag once, preserving any more recent explicit decisions. Keep existing Collections decisions intact. Never infer human review from Collections. Ambiguous historical matches stay unlinked. Upgrading creates no filing, outbound request or mass synchronization.
- Switching to independent tracking snapshots Shared. Switching back adopts Shared. Preview the badge change. A later switch to independent starts a fresh snapshot. Never copy private decisions into other folders.
- Keep local decisions for retained entries leaving and re-entering scope while independent. A scope removal hides results immediately. Purge state when the entry expires. Turning automatic filing on or off never rewrites the past.

## Consistency checks

1. Queue an unread article for a briefing, automatically file it and then mark it read. The unreviewed warning remains until an explicit review. Repeat with bulk actions and an already-cleared source.
2. Two folders automatically file the same entry. Undo either first, then the other. Restore an originally unread target only after the last contribution is removed. Repeat after a manual read, manual unread, duplicate undo and worker retry.
3. Read the A+B group with another copy in C. Verify one linked Collections write and no change to C. A direct Collections unread action reaches all three verified copies with no echo. Repeat in Watchlists-only mode and with an ambiguous or deleted link.
4. Mark a source read just before and just after a delayed match in two otherwise identical runs. An independent folder remains unread in both. A shared folder shows read. Reading the independent copy clears its source without changing other folders.
5. Change the sync preference while a write is pending. Deliver an old retry after a newer choice. Verify no replay, no cross-user writes and no change to saved or archived placement.
6. A cluster has two distinct reports. Read the first, add a late duplicate and change the grouping. The second stays unread. Group and entry counts agree after refresh.
7. Upgrade existing records with conflicting source and Collections states. Preserve both until the next explicit decision. Verify Saved Views and report evidence retain the intended meaning.
8. Mark a Collections article unread, then ingest a new linked copy that qualifies for filing. Its source clears while Collections stays unread. Review just that copy and verify all other copies still require human review.

## Review historical Updates before cutover

On an upgrade, bare feed and group IDs cannot identify their original endpoints. Editable article statuses cannot prove an ingestion outcome. For each affected owner, the server pauses monitor runs and WebSub intake before applying the new reader rules, even when Smart Folders are disabled. The default Updates API returns HTTP 409 with the recovery route. Use the owner's authenticated API session for the following steps.

1. Call `GET /api/v1/watchlists/reader-upgrade?offset=0&limit=50`. Inspect both lists using successive offsets. The totals count pending group pairs and historical Updates with uncertain outcomes. Only rows with established ownership appear. Unattributed rows stay in the database for offline review.
2. Check the current feed URL and group name. Send `POST /api/v1/watchlists/reader-upgrade` with `{"decision":"bind","source_uid":"…","group_uid":"…"}` for each desired membership. This establishes a new link between the displayed identities. Use `"decision":"discard"` for other pairs, including missing or replaced endpoints. On a stale response, refresh the inventory.
3. After reviewing the historical records, send `{"decision":"acknowledge_history","count":12}` to the same endpoint, replacing 12 with the displayed unresolved item count. Skip this step for an empty history. Acknowledgement leaves the records available from this endpoint. It cannot grant remote access, add them to active Updates, file them or synchronize their read state.
4. Verify that `blocked` is false. Normal recovery finishes the owner backfill on its next passes. Re-run any interrupted monitor. Back up both stores before an upgrade and restore them together if rollback is needed.
