# Research Radar operator runbook

[Setup example](../Architecture/research.md#research-radar-monitoring-phase-2-private-deployment) · [API](../API-related/Watchlists_API.md#research-radar) · [Release criteria](../Product/Research_Radar_PRD.md#release-acceptance) · [Handoff decision](../ADR/354-research-radar-workspace-handoff.md)

## Turn Radar off or tune it

Radar is on by default since the owner's decision of 2026-12-22. Nothing is searched until a user confirms a paper monitor. Set `RESEARCH_RADAR_ENABLED=0` on every process and restart to hide it and stop its workers. Existing data is kept. Model cards, citation watches, ranking, trends and Firecrawl each stay off until configured below.

Without `RESEARCH_RADAR_CONTINUATION_KEY`, Radar derives its sealing key from the server's auth secret: the API key in single-user mode, otherwise `API_KEY_PEPPER` or the JWT secret. Changing that secret restarts unfinished searches and open previews. No papers are lost. Set a dedicated Fernet key to rotate the two separately. An invalid dedicated key turns Radar off.

## Prepare a private pilot

1. Record the exact candidate revision, content backend and worker versions. Back up the Watchlists, Media and Workspace catalogs and protect the continuation key separately. Set `RESEARCH_RADAR_ENABLED=0` while upgrading a fleet.
2. Run normal Watchlists schema initialization on SQLite and PostgreSQL. Check existing RSS jobs, outputs and views. In addition to the earlier Radar tables, initialization adds `radar_imports` and `radar_attachments`. No content backfill or manual row edits are needed.
3. Upgrade API readers, Workflows recurring scheduler, Scheduler workers, maintenance, Jobs and briefing delivery processes together. Check support for `academic_monitor_id`, `radar_daily_v1`, the isolated `watchlists_radar_v1` queue and `research_radar` Jobs. Keep old producers and workers away from the pilot. Check that Media quotas and outbound policy apply.
4. Provision one dedicated random Fernet key via the secret store as `RESEARCH_RADAR_CONTINUATION_KEY` on every process. An invalid key disables Radar. Changing the key invalidates in-flight proofs and can restart a frozen window. Configure only the providers permitted on this installation.
5. The switch is process-wide. Use an isolated pilot deployment with one opt-in account. Remove `RESEARCH_RADAR_ENABLED=0` and restart the compatible processes there. Confirm unrelated feeds still run. The local rehearsal results alone do not cover a shared production fleet. Set `RESEARCH_RADAR_ENABLED=0` there until you have checked it.

## Daily operation

- In Watchlists setup, preview the search and confirm provider, destination Watchlist, local time and IANA time zone. OpenAlex uses publication dates and supports ORCID and ISSN. Confirm exact identities before scheduling. arXiv uses submission dates and category. Both receive the search terms and look for all of them in any order. For arXiv, common words such as "of" are left out. Unsupported filter combinations are rejected.
- Expect an initial history window of seven days (1–31). It suppresses new-work alerts. A run defaults to 200 new records (1–500) shared across providers, with at most 12 pages per provider. Records already stored do not count against this limit. Each check rereads the last seven days for arXiv and 14 for OpenAlex, but never dates before the initial window. Papers indexed later than that can be missed. One check can read up to 600 records per provider, or six times that provider's share of the limit if lower. If the overlap holds more, reading it takes several checks and new papers arrive days late. Raise the limit or narrow the search. Records without a readable title or date are skipped and shown in the coverage line.
- The first matching monitor in a Watchlist reserves each new work once. Check Updates for omitted entries. A manual check adds to the next scheduled pool, as does recovery of an earlier day. Recovery on the same local day still publishes that day's briefing. With analysis enabled, a briefing waits up to 30 minutes for its cards. A partial run can still publish. Distinguish an empty success from an all-provider failure. The latter creates no selection, and health checks retry it up to three times the same day. The first valid minute after a clock gap and the first occurrence in a repeated hour determine the slot.
- Model use is opt-in. Set both `RESEARCH_RADAR_CARD_PROVIDER` and `RESEARCH_RADAR_CARD_MODEL` to approved public gateway labels. Confirm any changed target. Only the permitted abstract and evidence version go to extraction. `RESEARCH_RADAR_CARDS_PER_DAY` defaults to 20 attempts per owner per UTC day, capped at 100. Zero disables new spending. The monitor ceiling applies as well. Retries consume budget. After a model error the queue pauses for 15, 30, then 60 minutes and the fourth error fails that card. Leave models unconfigured to collect metadata alone.
- From Briefing or Updates, inspect the highlighted passage, select up to 20 papers and explicitly choose an active, private Research Workspace. Reuse existing personal Media first. Only confirm downloads if the provider may receive identifiers and eligible PDF hosts may receive requests. No automatic synthesis runs. The chooser requires an explicit destination on each handoff. A monitor has no saved default Workspace.

## Optional paper exploration

Leave `RESEARCH_RADAR_FIRECRAWL_ENABLED` off until external queries and provider costs are approved. To pilot, supply `FIRECRAWL_API_KEY` through server secrets, enable `RESEARCH_RADAR_FIRECRAWL_ENABLED=1` on Radar API instances and restart them. If the environment key is absent, the default Firecrawl search configuration can supply `search_engines.firecrawl_api_key`. A custom search host prevents that fallback. Allow checked HTTPS requests to `api.firecrawl.dev` and keep proxy logs free of query strings and credentials.

Verify `GET /api/v1/watchlists/academic/monitors` reports `settings.exploration_enabled`. From Updates and a frozen Briefing, select **Explore papers**, enter a non-sensitive question, choose the direction and submit. Only the publication ID, intent, direction and count accompany provider authentication. Closing before submitting sends nothing. Closing after submitting cannot undo a provider charge. Check the paper itself before relying on a suggestion.

Use A8 for acceptance. Compare useful leads and provider cost per direction with aggregate counts. Keep the Phase 4 gates in place. To roll back only exploration, disable its flag on all API instances, restart and refresh clients. Confirm that the action disappears and direct exploration returns 404 while the original evidence still opens. No worker or database change is needed.

## Passage inspection

Local inspection is available with Radar. From a live or frozen card, choose **Inspect a passage**, enter a question and choose **Search my Media**. The server requires Media read permission and a single readable personal copy of the paper. For a pinned arXiv paper, the revision must match. A recheck uses the original Media version and offsets. After a replacement, search again to inspect the new version. No search or recheck initiates a download, creates claims or updates a Workspace.

### Optional Firecrawl passages

Leave `RESEARCH_RADAR_FIRECRAWL_PASSAGES_ENABLED` off unless the operator has reviewed the provider's data retention, costs, source permissions and the applicable terms for this deployment. In particular, confirm that questions and public paper identifiers may be sent to Firecrawl, and that the returned snippets may be displayed to the reader. Check proxy and observability redaction, including outbound query strings. Neither an available identifier nor a provider hit establishes reuse rights.

With approval, configure the server credential and checked HTTPS egress described under [paper exploration](#optional-paper-exploration). Set `RESEARCH_RADAR_FIRECRAWL_PASSAGES_ENABLED=1` and restart the API instances. This setting is independent of `RESEARCH_RADAR_FIRECRAWL_ENABLED`. Check `settings.external_passages_enabled` in the monitor list. The UI offers **Search Firecrawl** after the local search. It sends the ID, question and limit only on a separate click. The external API can incur charges and retain that request. Radar stores neither the question nor the returned passages. A lead has no independently verifiable source offset or document version. Confirm the quote against an authorized copy before relying on it.

For A9, test a known passage and a missing term, change the document and recheck the first locator, then revoke access and try again. A changed version must never replace an old quote. Record verified passage counts per test question, incomplete searches, denied requests and costs without storing private questions or excerpts. Stop the pilot on a stale disclosure or unexpected provider request. To disable the external reader, turn off its flag and restart the API instances. Confirm the provider action disappears and a direct external request returns 404 while local inspection and the original card remain usable.

## Citation watches

Keep `RESEARCH_RADAR_CITATIONS_ENABLED` unset by default. Upgrade every producer, scheduler and worker together. Confirm OpenAlex access, terms, quota and egress approval before enabling this switch alongside Radar on a pilot. The dedicated continuation key must be identical across processes. Verify `settings.citations_enabled` on the monitor list. The Firecrawl switches have no effect on these watches.

From Updates or a frozen Briefing, [preview and confirm](../API-related/Watchlists_API.md#watch-incoming-citations) a paper with a registered OpenAlex ID. Only the public work ID, publication dates and paging parameters are needed for this search. Preview costs one request. Each occurrence, including a manual check, allows one page of 1–50 works (default 20). The first 1–31 publication days (default seven) form a silent baseline even if it takes several runs. Later windows overlap the last completed date by two days. A citation indexed late outside this range can be missed. Watches never follow results recursively or run model analysis.

Check provider status and run dates. A capped page (`more`), changed count, missing page, unverified edge, rate limit or overflow leaves coverage unfinished. Do not treat an incomplete zero as evidence that no papers cited the seed. A crash after request reservation consumes that attempt. Allow the next occurrence to resume. Compare the rate of new matches with the budget before adding watches. A busy paper may fall behind indefinitely. `seed_unavailable` means the selected observation or identity is no longer authorized. Archive the watch or make a new selection after resolving the source. Other retained observations and memberships still follow normal purge rules.

For rollback pause citation watches, drain in-flight work, unset the citation switch and restart the fleet. Existing entries remain manageable. Each Radar purge rotates a per-owner value in `radar_citation_epochs`. Ask that owner to repeat any pending citation previews. An active watch left behind reports `disabled` without calling OpenAlex. Confirm topic monitors, exploration and inspection still follow their own settings. Rehearse A10 with duplicate works, baseline restart, provider errors and purge during collection before production use.

Use the [offline coverage comparison](research_radar_coverage.md) on matched captures for any proposed recurring provider. The included simulation tests the report. Real incremental coverage and acceptable cost remain unproven.

## Ranking in Updates

Leave `RESEARCH_RADAR_RANKING_ENABLED` unset outside an approved pilot. Apply the additive Radar schema on every content backend first. It adds `radar_feedback` for explicit judgments. No backfill or embedding job is required.

1. Prepare the embedding service with an approved local Hugging Face sentence embedding model. Set `RESEARCH_RADAR_RANKING_MODEL` to its model name, for example `sentence-transformers/all-MiniLM-L6-v2`. Preload the weights and configure offline operation for an isolated deployment. Model downloads may otherwise require network access. Confirm the provider and model are allowed by the server policy.
2. Set `RESEARCH_RADAR_RANKING_ENABLED=1` alongside the existing Radar settings on all pilot API instances. Restart and check `settings.ranking_enabled` on the monitor list. A configured model name permits the experiment. The first explicit ranking request tests runtime availability.
3. In Updates, rate papers as relevant or irrelevant. Revise or clear a rating to correct it. The newest 20 rated papers by discovery date are held out. The next 5–30 rated papers supply examples. Each group must contain both labels. Unresolved identity conflicts are excluded. A reader needs Watchlists read and write access to rate, and read access plus `media.read` to rank.
4. Optionally choose a private Research Workspace. Only up to ten selected source titles are used. Titles matching sampled papers are excluded. A count of zero means no Workspace contribution. Choose relevance order explicitly. The server embeds at most 110 titles of up to 256 characters each, with shared caching disabled and a 30-second embedding timeout. It returns up to ten suggestions from the newest 50 unrated works. It never sends titles to a remote inference API.
5. Review [both precision measurements and the component scores](../Architecture/research.md#relevance-in-updates-phase-5d). Check that date paging, frozen briefings and alerts remain unchanged. On sparse feedback, a drop in precision or an embedding failure, keep date order. On sharing or permission changes, discard the result and check access before retrying. A grant failure is never grounds to search a different Workspace.

**Rollout gate.** Run the [30-day pilot](../Design/Research_Radar_Ranking_Pilot.md) across at least two disciplines. Record owner-controlled paired precision at ten, sample counts, missing judgments, latency and local compute cost. Held-out results only describe judged work. Review the proposed 70% target and regression against date order separately. Exercise revocation, reset and cold start. Stop expansion on a regression, insufficient samples or access failures. No provider popularity signal is enabled.

**Rollback.** Return to date order. Clear judgments on a per-Watchlist basis if desired. Unset the ranking switch and restart the APIs. Confirm ranking and new votes are unavailable. The [reset endpoint](../API-related/Watchlists_API.md#rate-and-rank-papers-in-updates) still permits erasure while Radar is running. Keep the additive table. No scheduler, monitoring checkpoint or briefing rollback is necessary.

## Publication trends

Keep `RESEARCH_RADAR_TRENDS_ENABLED` unset by default. For an isolated pilot, enable Radar as above and set `RESEARCH_RADAR_TRENDS_ENABLED=1` on the API readers. Restart them and verify `settings.trends_enabled` on the monitor list. This feature adds no schedules, database migration, provider requests or model calls.

1. Select a Watchlist with an active topic monitor and open **Reports → Publication trends**. Select a topic and 7 or 30 days per period. Read the UTC dates above the supporting papers. Compare counts and the topic's share of all distinct papers across active topics. Overlap between topics means shares need not sum to 100%. An arXiv date can describe a preprint submission.
2. Open a contributing title to inspect the saved evidence. Use **Open original paper** when that version includes an HTTPS address without embedded credentials. Pages show 20 papers at a time. This is a live view. Changing criteria, adding topics or purging evidence can change counts. Frozen briefings stay unchanged.
3. If change is withheld, inspect **Setup & Health** for every active topic in the Watchlist. Check missing providers, overdue work, initial history, query changes, interruptions and incomplete pages. The latest 128 retained runs must prove complete non-baseline coverage across both periods for each current revision. Wait for completed windows and at least five topic papers in each period. Resolve ambiguous identifiers or missing dates before treating the comparison as reliable. A zero baseline has no relative change.
4. For a 409, check [the report bounds](../API-related/Watchlists_API.md#publication-trends). A report over those limits does not silently sample the corpus. Keep citation activity separate. Follow the one-hop [citation watch procedure](#citation-watches) for confirmed seed edges and per-run limits.

**Pilot gate.** Recheck against independently counted papers and completed provider windows in at least two disciplines over 30 days. Test a large historical import and changed ingestion timestamps. Record latency, missing publication dates, indexing lag, provider outages and suppressed comparisons. Treat a percentage as a descriptive count change within the selected corpus. It cannot establish statistical significance or field-wide growth.

**Rollback.** Unset the trends flag on every API instance and restart. Refresh the monitor list, verify that the panel is hidden and the endpoint returns 404, then confirm that saved reports, daily briefings, chronological Updates and existing watches still work.

## Diagnose and recover

For a delayed run, check its persisted trigger. On restart the recurring scheduler can replay a due time inside its misfire grace period (normally five minutes). This is a scheduled run and can deliver. The independent Radar health check uses a separate grace period. Its recovery of the current local day can deliver. Recovery of an earlier day collects for the next scheduled pool without sending. A slot has only one selection. If the two overlap, reconcile the stored occurrence and channel receipt before requesting any retry.

Collection uses `watchlists_radar_v1`. Briefing delivery uses `watchlists`. Selected audio uses `workflows`, and its delivery waits for it. Allow capacity for each alongside the default pool and any other active queues. Check the consumer count and backlog on each queue. The enabled Radar health worker checks for queued tasks without a consumer on its minute sweep when the local Scheduler is already running with a worker pool. It neither starts a stopped Scheduler nor resends an uncertain delivery. Delivery refused before any channel ran, or audio refused for lack of workers, stays pending. A health sweep retries it about every ten minutes until there is capacity. Any other audio failure needs an explicit stage retry, because the request may already have been submitted. Investigate worker limits and the delivery ledger if a queue stays blocked.

| Symptom | Check and action |
| --- | --- |
| No due run | Inspect monitor status, revision, scheduler generation and maintenance health. A stopped host reports missed slots after restart. The default grace is 30 minutes via `RESEARCH_RADAR_GRACE_MINUTES` (0–1440). Recovery reserves up to ten submissions per owner per pass, three attempts per slot, and waits 15 minutes before reclaiming stale runs. After several missed days, only the latest slot is collected. The earlier ones are recorded as missed. The one check starts from the last complete day, so it covers the gap. A busy topic can reach its record limit and need further daily checks, or **Check now**, to finish. A complete check clears the missed notice. A terminal missed slot leaves provider progress intact. An archived Watchlist's monitors wait, without warnings, until it is restored. |
| Coverage incomplete | Inspect `health.last_check.providers`, continuation and retry time. A changing provider result restarts a smaller date slice on the next check. A high `skipped` count points to a provider format change. Respect rate limits. Avoid resetting the baseline. Compare each provider's totals against the fixed corpus, including shared DOIs. |
| Analysis pending | Inspect `GET /academic/cards?watchlist_id=...` under the Watchlists prefix, oldest pending age, gateway target, budget and Jobs worker. Retry a failed card once the cause is fixed. The saved briefing stays frozen. |
| Delivery uncertain | Inspect the occurrence and channel receipt and confirm delivery at the destination before authorizing a resend. Retry delivery or audio separately. Never start another collection to repair a send. |
| Handoff interrupted | Check Workspace membership first. The dialog names a changed, deleted, trashed or duplicated Media copy and an expired import. Restore a trashed copy before retrying. Retry an unresolved selection with downloads off. Media and attachment receipts commit separately. An outstanding import lease expires after 30 minutes. If a source already exists and its processing failed, recover it in Workspace. |
| Access denied | Check account, Media permissions, workspace profile, archive state, active sharing grants and share links. Reopen the dialog after changing accounts. A previously granted import confers no continuing access. The stores have separate transactions, so concurrent permission changes can race the final write. |
| Evidence unavailable | Open the authenticated exact observation link. Check membership and retention. Do not substitute another version. Archiving stops future checks and can be reversed. Confirmed purge removes unshared history and orphaned receipts. Independent Media, Workspace sources and delivered copies survive. |

## Rehearsal and promotion

Use temporary databases and synthetic upstreams. Activate the repository virtual environment, set `PYTHONPATH` to the checkout and run these from its root. Start the usual Next.js test server separately if the Playwright configuration requires it.

```sh
python -m pytest -q tldw_Server_API/tests/Watchlists/test_radar_*.py \
  tldw_Server_API/tests/Research/test_radar_*.py \
  tldw_Server_API/tests/MediaIngestion_NEW/unit/test_radar_handoff.py \
  tldw_Server_API/tests/MediaIngestion_NEW/unit/test_research_discovery_handoff.py
python -m tldw_Server_API.tests.Watchlists.radar_rehearsal
```

In a second shell run the browser checks. On a cold checkout, compilation can exceed Playwright’s server startup timeout. If this happens, start Next separately from `apps/tldw-frontend` and let the Watchlists route finish compiling before the browser run.

```sh
NEXT_PUBLIC_TLDW_DEPLOYMENT_MODE=advanced NEXT_PUBLIC_API_URL=http://127.0.0.1:18085 \
  bun run dev:webpack -- -p 18208 -H 127.0.0.1
```

For that separate server, run `curl -fsS -o /dev/null http://127.0.0.1:18208/watchlists` in the browser test shell, then export `TLDW_WEB_AUTOSTART=false` and `TLDW_WEB_URL=http://127.0.0.1:18208`. Keep the fixture port consistent with `NEXT_PUBLIC_API_URL`.

```sh
cd apps/tldw-frontend
export RADAR_E2E_URL=http://127.0.0.1:18085
export TLDW_E2E_SERVER_URL="$RADAR_E2E_URL"
bunx playwright test e2e/workflows/research-radar.spec.ts --project=chromium --workers=1
```

Repeat with `RADAR_E2E_SINGLE=1` in both shells, stopping the first fixture before restarting. Use `RADAR_E2E_PORT` to change its loopback port and adjust both URLs. For an existing frontend set `TLDW_WEB_AUTOSTART=false` and `TLDW_WEB_URL` to its local address. The fixture uses the actual academic router, catalogs, validated evidence and source registration. It substitutes temporary principals, share and quota checks, upstream results and a minimal workspace listing. It reopens the catalog between simulated dates. Browser results do not certify production authentication, live scheduling or assistive technology.

Before expanding, run A1–A7 on the candidate in both authentication modes, including two real users, grant revocation, legacy upgrade and crash recovery. Exercise a screen reader with keyboard alone through preview, highlighted evidence, offline retry, destination selection and a ready source. Verify status announcements and focus recovery. Observe two daily slots and one real restart. Record duplicate alerts, missed slots, provider counts, queue age, denied imports, attempt counts and cost. Use aggregate counts only. Stop for any failed fixture, owner disclosure, missing evidence locator, unexplained omission, duplicate alert or unapproved spend. Record the candidate revision and outcomes in TASK-17019.

## First release decision record

Use the [integrated deployment and accessibility checklist](research_radar_candidate_checks.md) for a private copy per build. It includes the offline scheduler-to-briefing check, deployment inventory and A7 walkthrough for both authentication modes.

The [21 December local deployment rehearsal](research_radar_rehearsal_2026-12-21.md) records the authenticated API results, crash recovery, rollback and remaining limits for the tested revision.

**Hold shared rollout.** The daily Watchlists, cards and Workspace handoff release depends on A1–A7. Later experiments have independent switches and decisions. Keep them off during the first rehearsal. Leave extraction disabled until its model, recipient, budget and permitted input are confirmed. Exercise A4 with deterministic fixtures.

Use one local record per immutable candidate. Copy the table into the deployment notes. For each row record the date, operator, result, evidence location and unresolved exceptions. Use aggregate counts and opaque labels. Exclude credentials, account identifiers, queries, quotes and paper titles. An unobserved check stays open.

| Check | Required evidence before expansion |
| --- | --- |
| Candidate and recovery | Commit, API and worker versions, database backend, tested backups, compatible readers before writes, key availability on every worker, old feeds readable and scheduled with Radar off. Repeat on each supported backend. |
| A1–A3 · Collection | Run the [exact fixtures](../Product/Research_Radar_PRD.md#release-acceptance) on the candidate, first with two authenticated users, then in single-user mode. Record preview side effects, active schedules, per-provider observations, unique works, missed slots, warnings and catch-up counts. Inject a pagination crash and a rate limit. Reconcile the three distinct works against four observations after replay. |
| A4–A6 · Evidence and delivery | Check every displayed evidence locator. Record oldest queued age, model attempts and costs. After 48 hours, retry the import, revoke access, switch accounts and test a restricted paper. Confirm exactly one Media item and authorized attachment, no disclosure, one confirmed send per slot and channel, and correct retention after shared purge. |
| A7 · Accessibility | Record browser, OS, screen reader and versions. Use only the keyboard. Navigate preview, the highlighted passage, selection, an interrupted handoff, retry and readiness. Confirm focus recovery, spoken status and retained selection. Record any step needing a pointer or visual cue. |
| Isolated pilot and rollback | Observe at least two actual scheduled slots and one process restart with a consenting owner. Compare provider totals to the frozen corpus, reconcile external receipts, then rehearse rollback below. Record incidents, remediation and reruns. |

Any failed release fixture, cross-owner disclosure, lost work, missing evidence link, unexplained omission, repeated confirmed send or unapproved spend stops promotion. Pause affected work and reconcile the incident before re-running the failed checks. A high average cannot override an incident.

## Measure pilot usefulness

Run the [PRD pilot](../Product/Research_Radar_PRD.md#how-we-will-assess-usefulness) separately from deployment acceptance. With the project environment active, prepare an empty local worksheet once from the worktree root.

```sh
python -m Helper_Scripts.prepare_research_radar_pilot
```

The default directory `.research-radar-pilot/` is excluded from Git. An optional directory argument selects another new, private location. The command refuses an existing path. It creates a paused enrollment record, 30 undated rows in `daily.csv`, a blank `counts.json` and local instructions. It cannot create a Watchlist, enroll a reader or start a schedule. Keep the folder private and preserve it before retiring a worktree.

**Before the first search**, complete the candidate decision record. Obtain informed consent, agree on a withdrawal procedure, choose at least two disciplines, define dated reference searches and the indexing window, and approve the recipients, budget and local schedule. Keep real identifiers, queries and source content outside the worksheet. Obtain explicit launch approval, then preview and confirm each monitor in the isolated pilot. Keep provider add-ons and model calls disabled unless separately approved. On withdrawal, pause collection and outstanding delivery and follow the agreed retention procedure.

Count 30 consecutive local dates after the silent baseline. Use one row per day across the enrolled lists. Preserve the independent audit and per-discipline counts locally. Complete `counts.json` after reconciliation, using the [synthetic example](../../tldw_Server_API/tests/Research/fixtures/radar_pilot_simulated.json.example) only as a format reference. Use `kind: measured` only for a real capture. Zero means checked and none observed. Leave incomplete evidence pending instead of filling in zeros.

| Counts | Collection rules |
| --- | --- |
| `observed_days`, `disciplines` | Count distinct pilot dates and fields of study. Aim for 30 days across at least two disciplines. |
| `eligible`, `provider_misses`, `pipeline_misses` | Deduplicate the independent reference set. Count absent from every provider separately from returned but missing from Radar within the window. Never count a loss twice. |
| `judged_lists`, `relevant` | For each Watchlist and day, use the first ten entries in date order. Count fully judged lists of ten and relevant entries in those lists only. |
| `smaller_lists`, `incomplete_lists`, `missing_judgments` | Count lists shorter than ten, including empty days, separately. For full lists with any missing judgments count both the affected lists and the total missing labels in their first ten. A missing run is an operational gap, never an empty success. |
| `delivered`, `repeated` | Exclude initial history. Count delivered work alerts, then repeats of unchanged works in the same Watchlist. Track duplicated confirmed sends separately. |
| `audited`, `unsupported` | Double-review at least 100 sampled factual claims against their citations. Count claims once after adjudication. Suppress and investigate every unsupported claim. |
| Incident counts | Enter all seven stop conditions from the decision record. Keep costs, latency, queue age, missed slots, denied handoffs and per-discipline breakdowns alongside the report. |

### Reconcile a completed worksheet

Keep the three files together. Only after the last observed day, set `status` in `enrollment.json` to `completed` if the pilot went ahead with recorded consent and launch approval. A paused or withdrawn pilot stays out of this report. Preserve any incident evidence separately and act on stop conditions immediately.

- Use `YYYY-MM-DD` for local dates, `HH:MM` for local time, an IANA time zone, distinct discipline names and opaque references to at least two searches. Record a numeric budget and daily decimal costs in the same three-letter currency. A checked free day costs zero.
- Keep the original header and day numbers. Use nonnegative integer counts and whole minutes. Only the opaque incident reference may be empty. Each observed day must have at least one due slot. A day with no lists requires a recorded missed slot. A successful empty list counts as smaller. Reconcile judged, smaller and incomplete lists, missing judgments, relevant entries, deliveries and repeats to the daily sums. Deduplicate the reference set separately.
- Run the following on the private worksheet with the project environment active.

```sh
python -m Helper_Scripts.research_radar_pilot /path/to/worksheet/counts.json
```

For measured input the command checks the default worksheet directory or a folder containing either companion file. It requires both files, the approval record, 30 consecutive elapsed local dates, consistent daily counts and accounting for any budget overrun. `worksheet: reconciled` indicates internal consistency. A standalone aggregate elsewhere reports `worksheet: unchecked` and cannot serve as pilot evidence. The command only reads files. It cannot authenticate consent, verify observations, schedule collection or authorize release.

The report includes numerators, denominators and exact target comparisons. A zero denominator produces `met: null`. Review `limitations` and `incidents` even if every numeric target is met. Exit status zero means the input was valid. Use the [provider comparisons](research_radar_coverage.md) and [ranking protocol](../Design/Research_Radar_Ranking_Pilot.md) for the separate optional decisions.

## Rollback

Pause monitors first. Stop new dispatch and drain Radar collection, card and delivery work. Disable the switch on all processes and restart them together. Retain additive tables and keys. Verify legacy feeds and isolate managed academic schedules from older producers. Reconcile uncertain deliveries and completed imports before resuming.
