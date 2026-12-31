# Smart Folders for Watchlists

ADR required: yes. [ADR-376](../../ADR/376-watchlists-smart-folders.md) records why durable article identity, owner-scoped reads and consent are shared across services. The current integration record is TASK-18748.

Revised design for owner review · TASK-15492, following TASK-15491 · 2026-12-30

## Purpose

Someone following dozens of RSS feeds wants one place to read about a topic and a reliable answer to “what have I already read?” A Smart Folder continuously collects references to matching Watchlist articles. By default, marking a match read clears the original feed entry, the corresponding Collections article and the same entry in other shared folders. An article can belong to several folders without moving or copying the source content.

For example, *Local AI* can include articles mentioning “Ollama” or “llama.cpp” from a Technology Watchlist and a Research group, excluding sponsored posts. A matching article from two feeds appears once with both sources visible. Marking that row read clears both source entries and updates the linked Collections article once. The article still needs explicit human review if queued for a report. A separate *Security* folder can keep its own queue for a second review.

## Agreed choices

| Choice | Default | Other supported behavior |
| --- | --- | --- |
| Scope | Current Watchlist when created there, all sources from the global reader | Combine Watchlists, source groups and individual feeds. New sources in scope participate automatically. |
| Topic | Deterministic rules | Semantic conditions or a mix of both |
| Embedding provider | Prefer local processing | Explicit opt-in for a named remote provider before preview or processing |
| Reading across products | **Unified** for each user. Sync read and unread actions between Watchlists and corresponding Collections articles | **Watchlists only** keeps Collections independent. This is a user preference, separate from each folder’s settings. |
| When the original becomes read | On a user's read action | Automatically on filing, leaving the folder unread |
| Folder read tracking | Shared across folders | Independent per folder |
| Report review | A separate, explicit human decision | Reading, filing and synchronization never certify review |
| History | Include all available history, preserving reads | A date range or future entries only |
| Applying automatic filing to history | Off, including on edits | Explicit one-time opt-in with a preview |
| Duplicates | Group matching entries by normalized URL | Show every entry or group similar coverage |
| Membership | Stored references updated as articles arrive and rules change | Preview without filing, recalculate affected matches and rebuild on demand |

Saved Views remain separate. They continue to recall reader filters and sorting without background processing, membership or filing actions. Existing views require no migration. Smart Folders leave collection filters, permanent tags, article locations and content alerts unchanged. Folder digests, exports, notifications and downstream workflows are outside this design.

## Approaches considered

| Approach | Benefit | Tradeoff |
| --- | --- | --- |
| Extend Saved Views with live queries | Simple edits, minimal membership storage | Opening folders and computing badges repeatedly evaluates rules. Independent review and automatic filing still need durable state. |
| Store matches at ingestion | Fast article lists and straightforward tracking | Older articles and changed rules require a separate way to compute matches. An ingestion-only implementation can drift from the preview. |
| **Hybrid Smart Folders, selected** | One rule evaluator serves live previews, new arrivals, targeted updates and rebuilds. A stored membership index makes reading and counting inexpensive. | Background work must handle retries, stale results and progress. |

The [read-state rules](../../Design/Watchlists_Smart_Folder_Read_State.md) define which copies change, how to undo automatic filing and how to migrate existing records. The detailed interaction and implementation choices below are proposals for review.

## Reader experience

In Watchlists → Updates, offer **Smart Folders** alongside source navigation with a name, an unread badge and a create action. Keep the Saved Views control where it is. Offer an explicit **All sources** reader entry even when the Watchlist selector normally chooses a Watchlist. Opening a folder always uses its saved scope. Display that scope so a cross-Watchlist result is unsurprising. Returning to a source restores normal reader context.

1. Give the folder a name, pick sources and enter a topic rule. Show the defaults, including the current reading preference. Link to **Reading settings** to change it for the whole account.
2. **Test rule** accepts a specific article or samples matches and misses. Explain which conditions passed, failed or could not be evaluated. Show the semantic score and threshold when available. Estimate the historical workload before processing. **Preview changes** compares added, removed and unchanged matches against the active revision, showing group counts and the separate effects on source and Collections unread counts. Warn when most of the scope would match. A partial sample is labeled as such. Testing never files an article, changes read state or triggers an unapproved remote call.
3. Save the folder. Show progress while older items are evaluated. Incoming items continue to arrive. Make incomplete counts explicit. Allow retry after a failure.
4. Open a folder to see newest matches first with an Unread toggle, expandable source lists, **Why matched?** and links to original entries. Separate **Mark read** from **Mark reviewed**. Reading never removes membership. Read articles remain available under All.
5. After filing, show the affected counts with **View affected articles** and **Undo filing**. Offer edit, preview, pause, resume, rebuild and delete. Rebuilding never replays filing. Before deletion, offer to undo eligible filing first. Deletion removes the folder, its exceptions, jobs, grants and private state, leaving articles and prior read decisions intact.

Keep the existing keyboard review action and label the distinct read action. Announce count and progress changes without moving focus. Keep temporary searches, filters and pagination out of the stored rule.

### Folder controls

- **Exceptions.** Allow **Always include this article**, **Exclude this article** and **Exclude this source**, with a removable list and an explanation on affected results. Key overrides by stable source entry or source identity. For a grouped row show which copies will change. Ownership, retention and scope come first, then source exclusion, article exclusion, article inclusion and finally the rule. An explicit inclusion bypasses the topic rule only. Keep overrides through edits and rebuilds. Reinstating an excluded match never files history automatically.
- **Pause automatic filing** keeps membership and badges current. **Pause processing** also stops new evaluations, provider calls and automatic actions while retaining the last results. Readers can still read, undo and edit. Access removal and deletion take effect immediately. Resume catches up missed matches as history. Show a preview before applying any missed filing actions.
- **Health.** Beside each folder show its unread count and, when relevant, Updating, Filing paused, Processing paused, Awaiting permission or Provider unavailable. Details show progress, last successful update, partial counts, safe error information and retry. A paused or incomplete folder must never imply zero unread just because a job stopped.

## What matches

- **Candidate set.** Start with retained, successful feed and Watchlist entries. Record the ingestion outcome separately from later status changes. Hide ignored items until restored. A reviewed item stays eligible. Run errors, filtered candidates and duplicate fetch attempts are diagnostics, excluded from reader rows, unread counts and folder results. Preserve them in run details. A rebuild uses the stored entries without fetching feeds again.
- **Scope.** Resolve selected Watchlists and groups to their current source IDs and take the union with explicitly selected feeds. Match each eligible entry once even when several selectors include it. A source in two Watchlists contributes regardless of which monitor collected it. Explicit all-sources is different from a selection that resolves to zero. A removed or inaccessible selector never broadens scope. Reevaluate additions and removals, including retained history within the chosen window.
- **Rules.** Allow nested AND, OR and NOT conditions. Support case-insensitive text, exact phrases, prefix, suffix and bounded regular expressions on available title, summary, body and URL, plus tags, source identity and publication dates. Limit nesting, clause count and regex cost. Enable author, language and publisher categories only when the collector retains those fields. Show unavailable fields clearly. Missing data is unknown, including under negation. Admit a result only when the complete expression is true.
- **Semantic conditions.** Compare a topic description to article text using the configured embedding model and a visible threshold. Reuse compatible vectors only when owner, content and model version agree. Keep plain rules usable without an embedding provider. Evaluate cheap conditions first. A conclusive result needs no additional inference. When a required vector is unavailable, show pending or failed evaluation and retry. Never treat a provider failure as a match or silently switch providers. Apply the same privacy settings to previews and background work.
- **Exact groups.** Match and authorize first. Normalize scheme and host case and default ports. Drop only known tracking parameters such as `utm_source`. Preserve potentially identifying components including `ref`, path parameters, hash routes, non-tracking query order, host variants and trailing slashes. The existing fetch normalizer discards some of these. Keep ambiguous, invalid, missing or reused article URLs separate. Group before pagination and count each unread group once.
- **Similarity groups.** Retain the exact groups inside a cluster. Use a separate similarity threshold, compatible vectors and a bounded shortlist of candidates per article. Use deterministic ordering and tie breaks. Require a direct match to the representative, so A resembling B and B resembling C alone cannot join C to A. Never propagate reads based on similarity. If vectors are unavailable, keep the exact groups visible and label the incomplete grouping.

### Permission to use a remote provider

Prefer local embeddings. Selecting a semantic rule, typing topic text or having a remote provider configured grants no permission to send data. Before a remote preview or any remote processing, name the provider and show which topic and article text it would receive. Explain which sources, historical range and future arrivals this covers. Keep folder names and scope settings on the server. Require an affirmative choice with no preselected consent. If local processing is unavailable, offer deterministic rules or wait for the user to opt in.

A preview-only grant expires when the preview ends. Ongoing access requires a clearly identified grant for the saved folder. Bind it to the owner, folder or draft, named provider, endpoint, model, authorized source selectors and history scope. Explain that dynamic selectors include future additions. Expanding the approved selectors, history or data sent, or changing the provider, endpoint or model requires renewed permission. Enforce server policy and recheck the grant before every remote request, including queued work, retries, rebuilds and similarity grouping. Revocation stops further remote calls. Keep existing results visible with a pending status when work cannot proceed. Do not log article text or topic descriptions.

Use a dedicated Smart Folder job for semantic work. Queue owner-scoped references, versions and the permission ID. Resolve text only when executing. Pin the approved destination and model, reject unauthorized fallback and discard late results after revocation. The generic [Collections embedding queue](../../../tldw_Server_API/app/core/Collections/embedding_queue.py) passes text to a [worker](../../../tldw_Server_API/app/core/Embeddings/services/jobs_worker.py) that can resolve defaults. It cannot carry out folder requests unchanged. Folder permission confers no permission on independent ingestion jobs. Make clear that existing ingestion settings govern those jobs separately.

## History and read safeguards

Use the time an item entered Watchlists to distinguish history from new arrivals. Publication time can be an explicit rule but a newly collected, older story is still a new arrival. Capture a durable ingestion boundary at save. All history means retained entries through that boundary plus future arrivals. A chosen date range limits the initial historical slice only. Future-only starts after the boundary. Persist the chosen cutoffs across routine edits and rebuilds. Display dates in the user's time zone and store unambiguous UTC boundaries.

For 1,240 historical matches and 320 unread source entries, normal saving changes **zero** read flags. A separate unchecked control authorizes one historical filing pass. Show affected feed entries and distinct Collections articles even if duplicates collapse into fewer rows. Confirm an immutable set of identities and read versions, including linked Collections targets, tied to the owner, preview, folder revision, scope and sync setting. Require a fresh preview if a target is added or replaced, the rule or preference changes or the preview expires. Skip subsequent manual decisions and report skipped entries. Allow saving an incomplete evaluation without retrospective filing.

Apply the same protection when rules change, a feed joins a group or late metadata makes an old article eligible. New arrivals eligible at ingestion may finish semantic evaluation later. A retry, rebuild, configuration change or second overlapping match must never reapply an earlier automatic action over a later human decision.

## Source identity, ingestion and retention

**Identity.** Use stable, owner-scoped IDs that cannot be reassigned to a different folder, source, group, Watchlist, monitor, entry or Collections article. SQLite may recycle a deleted integer key. Remove stale relationships and invalidate pending actions, direct permissions and selections on deletion. Treat a replacement feed, including an in-place change to a different feed URL, as a new identity. A verified restore can recover the same relationships and prior read choices but never resurrect obsolete work or consent. A genuinely new source may join a dynamic group through a fresh membership.

**One entry per delivery.** Polling and [WebSub push](../../../tldw_Server_API/app/api/v1/endpoints/collections_websub.py) share a durable registration step. Use the source identity and feed GUID or, when absent, the conservative URL rules above. Store a successful occurrence, provenance, verified Collections link where available and recoverable work before marking it seen. Push followed by poll, retries and concurrent deliveries produce one eligible entry. Enrich missing fields in place without resetting status. Keep independent occurrences for different feeds.

**Monitor filters.** Evaluate a push against each active monitor covering that source using its normal polling rules. Record each monitor's decision separately. One acceptance creates the source entry. An exclusion applies only to that monitor's output. Other monitors can still accept it later. When all reject or required input is missing, keep the diagnostic or pending decision without suppressing a later qualifying poll. A retry may skip duplicate storage but must still evaluate unprocessed monitors.

A verified push subscription on an active source with no configured monitor uses the source's collection rules alone. An inactive source or a source with only paused monitors does not qualify for this fallback. Folders still evaluate their own rules over accepted source entries. A delayed acceptance of a previously observed entry counts as history for automatic filing.

**Migration.** Assign stable identities and preserve existing reads before enabling filing. Reconcile retained push-only records with reliable provenance as history. Treat old ambiguous outcomes, conflicting links and records belonging to a deleted identity as unresolved. Report their counts for inspection. Never use a replacement's numeric ID, a mutable source field or a shared content hash alone to attach history. No migration may initiate filing or remote processing.

**Retention.** A folder follows the retained source entry. Apply age and count limits per source occurrence after ingestion. Remove expired occurrences from memberships, groups, exception targets, permissions for that occurrence, queued work, badge totals and undo eligibility. A permanent delete removes derived text and vectors when their last valid reference expires. Pruning a Collections record alone detaches its link and keeps eligible source entries. Expiring one feed copy must not delete another copy or a separately saved article. Rebuilds cannot restore expired history.

## Boundaries in the existing system

| Area | Design responsibility |
| --- | --- |
| [Updates reader](../../../apps/packages/ui/src/components/Option/Watchlists/ItemsTab/ItemsTab.tsx) and [Watchlists page](../../../apps/packages/ui/src/components/Option/Watchlists/WatchlistsPlaygroundPage.tsx) | Separate folder selection from Saved View presets. Use shared UI types and service calls. Refresh affected source and folder counts after actions. |
| [Watchlists endpoints](../../../tldw_Server_API/app/api/v1/endpoints/watchlists.py) and [schemas](../../../tldw_Server_API/app/api/v1/schemas/watchlists_schemas.py) | Add an authenticated, user-scoped Smart Folders resource independent of any one Watchlist ID. Cover CRUD, preview, grouped results, counts, distinct read and review actions, pause, undo, exceptions and rebuild status. Validate rule and scope inputs and reject stale writes. |
| [Watchlists database](../../../tldw_Server_API/app/core/DB_Management/Watchlists_DB.py) | Add SQLite and PostgreSQL storage for versioned folder definitions, unique folder-to-entry membership, match reasons, grouping keys, read state and processing progress. Keep article content in its original record. Index membership in both directions and support unread counts without rescanning article text. |
| [Ingestion pipeline](../../../tldw_Server_API/app/core/Watchlists/pipeline.py) | Register push and poll occurrences independently of optional media ingestion. Serialize duplicate deliveries and preserve filing history. |
| [Collections storage](../../../tldw_Server_API/app/core/DB_Management/Collections_DB.py) and [unified items](../../../tldw_Server_API/app/api/v1/endpoints/items.py) | Persist verified links and the account preference. Apply explicit read intent without overwriting unrelated workflow state. |

Use the same transition logic for UI, API, run-detail and bulk actions. Resolve members server-side from a versioned selection. Unlike the current Watchlist batch route, a folder action may span several collecting monitors or none. Check ownership, current scope and versions for every member at execution. Reject stale group expansion and report partial bulk outcomes. Refresh all affected badges. Keep counts, explanations, jobs and links private to the owner.

### Keeping results current

1. Capture new arrivals durably with the item write or a recoverable cursor. Evaluate relevant folders incrementally. Save each match once, with its rule revision and reason. Folder processing failures must not interrupt ingestion.
2. For edits, calculate differences against the prior revision. Reevaluate only affected sources or entries where possible. A broad rule change can require the full scoped history. Regrouping alone never reruns source actions.
3. Use user-visible Jobs for full previews, history scans, rebuilds and semantic processing. Bound sample size, candidate comparisons, batch size, concurrent work and provider requests per user. Provide progress, cancellation and retries. Avoid all-pairs clustering. Keep existing Watchlists collection schedules.
4. Keep the last completed results available during replacement, labeled as updating. Process a stable snapshot, catch up intervening arrivals and publish the current revision atomically. Respect scope removals immediately. Discard work for deleted folders and superseded revisions. Resume failed jobs without copying or resetting review decisions.
5. Track each uninterrupted period of eligibility. When a source leaves the effective scope, invalidate its pending work even if it rejoins with the same folder rules. Rejoining starts a new period and existing entries count as history. If a second selector still includes the source, eligibility continues. Key work by owner, folder, revision, eligibility period and entry version. Check these values, pause state, read versions and original authorization again before applying effects. Keep filing records separate from recomputed membership.

### Which rules may mark articles read during an edit

Saving an edit immediately revokes the previous revision's permission to file articles. An older pending semantic match can no longer clear the source. Recheck that entry for membership under the new rules as history, subject to the usual safeguard. Changing a folder's name alone leaves its rules intact.

Use the saved revision to evaluate arrivals after the edit boundary. While the replacement builds, defer automatic filing until the new membership is visible and the entry still qualifies. Check for intervening manual decisions before writing. If processing fails or is canceled, keep the last available results, label them as stale and pause automatic actions. Retry can resume that revision. Discarding an edit requires an explicit restore and cannot replay filing for the intervening period.

## Suggested delivery order

| Stage | Outcome and release check |
| --- | --- |
| 1. Reliable reading | Stable identities, push and poll registration, copy links, retention, migration and the account preference. Verify report warnings and existing review decisions survive. |
| 2. Topic folders | Rule-based matching, scope, history, preview, reader navigation and counts. Verify source and folder actions work across Watchlists. |
| 3. Filing and duplicates | Automatic filing, independent queues, conservative exact groups and undo. Ship filing only with its pause control, affected-entry history and undo. |
| 4. Semantic processing | Hybrid matching, local embeddings, explicit remote consent and similarity groups. Verify cancellation and provider isolation before enabling remote execution. |
| 5. Reader controls and scale | Manual exceptions, complete health and recovery controls, performance checks and migration rehearsal. Verify rebuilds reproduce membership and never replay side effects. |

## Acceptance and verification

- Exercise the [read-state examples](../../Design/Watchlists_Smart_Folder_Read_State.md#consistency-checks) through ordinary, grouped and bulk actions. Check both source and folder counts after refresh.
- Create from both contexts, combine overlapping scopes, add and remove sources, change rules and delete a folder. Verify Saved Views, original content and unrelated counts are preserved.
- Compare preview, incremental results and a clean rebuild for the same inputs. Generate rule trees, missing fields, repeated deliveries and reordered worker completions to check agreement and idempotence.
- Test all history modes, a date boundary, partial semantic results, explicitly approved historical filing and a manual unread action during a retry. No unapproved source writes may occur.
- During a rule edit, deliver one old-only and one new-only match, then retry, cancel or fail the replacement. Verify only the new match can clear the feed, and only after successful publication.
- Test API authorization and persistence on SQLite and PostgreSQL, including another owner's identifiers and stale group selections. Mock embedding providers. Check navigation, keyboard interaction, progress, errors and accessibility in the reader.
- Verify zero remote folder calls with a remote system default, when a preview-only grant expires, after provider changes and after revocation while a job is queued. Force provider failure and verify there is no fallback. With explicit permission, verify requests go only to the named provider within the approved scope.
- Delete the highest-numbered SQLite feed, group and monitor and create unrelated replacements. Verify no old entries, grants or queued actions follow them. Test restore, endpoint replacement and removal followed by re-entry during a delayed match.
- Deliver the same GUID by push then poll and in reverse order. Confirm one article and one unread count. Repeat in another feed, share that feed between Watchlists and expire one copy. Check source, folder and Collections counts after each step.
- Repeat with conflicting monitor filters, all rejecting, only paused monitors and a standalone subscription. Confirm a rejected push never blocks a later qualifying poll and a second acceptance never repeats filing.
- Compare `?ref=paper-A` with `?ref=paper-B` and `#/story/1` with `#/story/2`. Both pairs must stay distinct. Tracking-only variations should group. Verify a similarity chain cannot clear unrelated reads.
- Test both pause controls, resume, manual overrides, overlapping filing actions, undo after a newer manual decision and rebuild after retention. Check partial results, warnings and recovery messages.
- With a large seeded history, cancel a preview mid-batch, verify bounded work and compare incremental grouping with a fresh rebuild under reordered input. Opening a folder, paging and refreshing badges must require no text matching or embedding calls.

Physical table names, pagination tokens, batch sizes, similarity calibration and UI component boundaries remain implementation choices. The agreed behaviors and verification cases above are the contract for a subsequent plan.
