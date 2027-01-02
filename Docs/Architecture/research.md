# Research jobs engine

This document describes the phased deep-research engine: sessions and runs, phase jobs executed on the Jobs substrate with fencing-token leases (the semantics the chatbook's engine mirrors), checkpoints and human review, the broker's lanes, the academic discovery catalog, and the artifact store.

## Authoritative files

All paths under `tldw_Server_API/` unless noted.

| Concern | File | Key symbols |
| --- | --- | --- |
| Phase jobs | `app/core/Research/jobs.py` | `enqueue_research_phase_job`, `handle_research_phase_job`, per-phase handlers, halt/cancel helpers |
| Service | `app/core/Research/service.py` | `ResearchService` — session CRUD, `approve_checkpoint`, pause/resume/cancel, bundling; executable/checkpoint phase sets; terminal statuses `completed|failed|cancelled` |
| Worker | `app/core/Research/jobs_worker.py` | `run_research_jobs_worker` — WorkerSDK loop with env-driven lease config |
| Artifacts | `app/core/Research/artifact_store.py` | `ResearchArtifactStore` — versioned, checksummed, atomic writes (json/jsonl/text) |
| Broker | `app/core/Research/broker.py` | `ResearchBroker` — local/academic/web lane selection, dedupe, evidence normalization |
| Discovery | `app/core/Research/discovery/{catalog,service}.py` | `ResearchSourceCatalog` (`research-discovery-v1`, max 8 selected sources), provider router, OA resolver candidates |
| Support | `Research/{planner,synthesizer,exporter,streaming,checkpoint_service,chat_handoff,limits,models}.py` | plan drafting, synthesis, packaging, reconnect-safe SSE snapshots, checkpoint patching, limits |
| Jobs substrate | `app/core/Jobs/manager.py`, `worker_sdk.py` | acquisition with fencing tokens, lease renewal, expiry recovery (see [jobs-background.md](./jobs-background.md)) |
| Routes | `app/api/v1/endpoints/research_runs.py`, `research_discovery.py`, `research.py` | `/research/runs*` (+ events SSE), `/research/sources` + discovery search, deprecated academic routes and the live `POST /research/websearch` |
| Websearch | `app/core/Web_Scraping/WebSearch_APIs.py` | production `generate_and_search` / `analyze_and_aggregate` (the legacy twin under `core/WebSearch/` is non-production) |

## Job lifecycle with lease (dataflow)

1. `POST /research/runs` creates a per-user session (ResearchSessionsDB) and enqueues the first phase: a job with domain `research`, queue `default`, type `research_phase`, priority 5, and idempotency key `research:{session}:{phase}:{checkpoint}:{policy_version}`.
2. The worker acquires through the Jobs manager: expired processing jobs are first atomically requeued or failed per the retry budget, then the claim sets the holder, lease expiry, and increments a **fencing token** — the claim/expiry/requeue-with-attempt-budget semantics the chatbook's ADR-070 mirrors.
3. The phase handler dispatches: `drafting_plan` → plan artifact (+ optional `awaiting_plan_review` pause); `collecting` → broker lanes → source registry/evidence artifacts (+ `awaiting_source_review`); `synthesizing` → claims/summaries (+ `awaiting_outline_review`); `packaging` → final bundle. Halt-for-control checks run before and inside each phase.
4. Phase transitions record progress and persist run events for reconnect-safe SSE streaming.
5. Checkpoint approval validates the expected phase, applies typed patches (plan/sources/outline), and enqueues the next phase job; blocked control states refuse approval.
6. Completion acks with worker+lease identity; leases renew through the renewal APIs; adaptive leases exist but only activate under their own enable flag.

## Research Workspace launches

The authenticated Workspace route verifies selected source association
versions and the initiating artifact or message when one is supplied. It
commits the native run, its first phase intent, and the workspace launch
receipt in the same ResearchSessionsDB transaction. The Jobs dispatch key
survives a lost launch response. The native detail and bundle routes project
the authenticated launch origin for the owner. Selecting the Report in
Chatbook is a later action. See
[ADR-102](../ADR/102-research-workspace-run-origin.md).

## Run storage and event replay

Each research SQLite operation closes its connection after committing or rolling back. A version row in the open owner database records schema initialization. The first access to a fresh or legacy file upgrades it under a SQLite writer lock. Replacing the file at the same path uses the replacement's version. Research routes, discovery snapshot persistence and character settings attachment lookups perform synchronous storage work on worker threads.

The run event stream opens with an authorized snapshot and resumes strictly after the client's `after_id`. It reads at most 64 persisted events per page and waits for space in the transport queue before advancing. Events through the opening snapshot's last event ID carry `replayed: true`. A storage or Jobs failure after the stream opens sends one `research_stream_error` followed by `[DONE]`. Disconnecting stops new polls. A synchronous read already in progress can finish and release its connection.

## Discovery catalog

`default_source_catalog()`: openalex (priority 10), semantic_scholar, crossref, arxiv (ingestable), pubmed, zenodo, figshare, osf — each with adapter, site hosts, full-text resolvability, ingestability, and trust notes. Selection enforces the max-sources cap; the discovery service fans out via the provider router, merges OpenAccess resolver candidates, sanitizes warnings, and persists request/response snapshots.

### Research Radar pages (internal)

[Phase 1](../superpowers/plans/2026-12-20-research-radar.md) adds a read-only operation on the active Discovery router. It uses the existing Third_Party clients and leaves interactive result caps, snapshot persistence and the separate V2 gateway policy unchanged. There is no public Radar endpoint or daily task in this phase.

```python
from datetime import date

from tldw_Server_API.app.core.Research.discovery.monitoring import MonitoringQuery
from tldw_Server_API.app.core.Research.discovery.service import ResearchDiscoveryService

# Inside the trusted async caller. Supply the authenticated owner and a dedicated
# Fernet key shared by authorized workers. Keep this key out of request payloads.
reader = ResearchDiscoveryService().monitoring(continuation_key)
criteria = MonitoringQuery(
    provider="openalex",
    text="deficit irrigation",
    start=date(2026, 10, 1),
    end=date(2026, 10, 7),
    page_size=50,
)
page = await reader.page(str(owner_user_id), criteria, continuation=None)
```

Start with `continuation=None`. One call attempts at most one provider page (1–100 items, up to 31 inclusive UTC days). OpenAlex uses publication date, with optional checksum-validated ORCID and ISSN filters. arXiv uses submission date with an optional category. Use `criteria.capabilities` before dispatch and `page.identities` for confirmation. The OpenAlex client takes an optional `OPENALEX_API_KEY` from the server environment. Provider authentication and quotas still apply.

- On `more`, save results and the new continuation together. A dense window may split into smaller date slices with zero results on the splitting call. Treat results as provisional until the window completes. Bound the number of pages in any single run.
- Only `complete` can close that provider window. Use overlapping windows for late indexing. Ordered provider pages can change between calls. Duplicate provider IDs within the page or shared with its immediate predecessor return `stalled`. Stage 2 must check for duplicates across all pages and persist identities before advancing progress.
- Retry transient failures with the original token and respect `retry_after`. On changed counts or stalled paging, continue from `page.restart`, which covers a smaller part of the same slice. On expired tokens, replay the fixed window from its beginning. Bound both. `page.skipped` counts records without a usable title or date. Tokens expire after 24 hours and bind owner, query, filters, size and window. Invalid or mismatched tokens raise `ValueError` before dispatch.
- The reader uses whole pages within a 10,000-result budget per slice. A single day above that limit returns `overflow`. Narrow the query. An exact author or venue filter requires matching provider IDs for preview confirmation, so a zero-hit preview returns `unresolved_identity`. Resolve ambiguous or missing target identities before enabling monitoring. Never turn an incomplete check into a zero-result notification.

OpenAlex reconstruction accepts primary-location license values `cc0`, `cc-by`, `cc-by-sa` and `public-domain`. Missing, restricted or invalid indexes keep the work visible with a metadata-only reason. Use the contributing record's `merged_provenance` to associate the version, locator and abstract with the correct provider. A license hint alone does not authorize downstream distribution.

### Research Radar monitoring (Phase 2, private deployment)

[ADR-352](../ADR/352-research-radar-monitoring-and-identity.md) proposes the persistence contract. The feature is on by default. Tables are additive on the existing Watchlists SQLite or PostgreSQL content backend. Setup requires a maintenance worker, the Workflows recurring scheduler and the core Scheduler. There is no separate cron per provider.

**Rollout.** A single-process install needs no setup. On a fleet, set `RESEARCH_RADAR_ENABLED=0`, upgrade all API processes, schedule producers and workers, then remove the setting and restart. Radar derives its sealing key from the server's auth secret, which every process already shares. To rotate it separately, set the same dedicated, randomly generated Fernet key in `RESEARCH_RADAR_CONTINUATION_KEY` on every process using the deployment secret store. Use `RESEARCH_RADAR_GRACE_MINUTES` to change the 30-minute overdue grace (0–1440). Configure OpenAlex access as above. Searches send terms and provider filters to the selected upstreams. An invalid dedicated key, or a server without any auth secret, disables the routes and dispatch.

**Example.** With an existing owner-visible, active Watchlist, post the `query` and optional `limits` from this example to `/api/v1/watchlists/academic/preview`. Examine each provider's status and sample. Then submit the full object to `/api/v1/watchlists/academic/monitors` using a fresh confirmation key.

```json
{
  "watchlist_id": 12,
  "query": {"text": "deficit irrigation maize yield", "providers": ["openalex", "arxiv"]},
  "schedule": {"local_time": "07:30", "timezone": "America/Denver"},
  "limits": {"initial_days": 7, "works_per_run": 200, "cards_per_day": 20},
  "analysis_enabled": false,
  "confirmation_key": "example-unique-operation-01"
}
```

For an OpenAlex-only query with `orcid` or `issn`, preview without confirmed IDs. Check the returned names in `providers.openalex.identities`. Send its selected keys in top-level `confirmed_ids` and the returned `identity_token` at creation or when switching to a different exact query. The proof expires in one hour and binds the owner, normalized query and provider IDs. A quiet day after confirmation is valid. An ID mismatch stops progress.

| Task | Operation relative to `/api/v1/watchlists` |
| --- | --- |
| Inspect coverage | `GET /academic/monitors` or `GET /academic/monitors/{id}` returns state, revision, next expected time, last check and overdue or missed slot when present. The list also returns `watchlist_name`. |
| Check now | `POST /jobs/{job_id}/run` with an optional unique `Idempotency-Key`. Reuse the same key for the same manual attempt. A manual check cannot acknowledge a daily slot. |
| Change criteria or controls | `PATCH /academic/monitors/{id}` with `revision` and replacement query, schedule, limits or `paused`. A criteria change starts a new baseline. Stale edits and conflicting confirmation replays return 409. |
| Read evidence | `GET /academic/matches` with either `watchlist_id` or `run_id`. Follow the returned cursor within the same scope. `GET /academic/matches/{id}` returns up to 100 recent observations linked to that membership. |
| Stop or restore | `DELETE /academic/monitors/{id}?revision=N` archives the monitor. `PATCH` with the current revision and `"restore": true` reattaches it. |
| Purge history | After deletion, `POST /academic/monitors/{id}/purge` with the archived revision and `"confirm": true`. Other memberships and explicit imports survive. |

**Recovery.** A pending attachment is retried by the independent health worker. Daily runs use the first valid minute after a clock gap and the earlier instant of a repeated wall time. The job generation, trigger, local time and zone, resolved UTC instant and stable occurrence ID travel through the isolated `watchlists_radar_v1` queue. The first collection per provider is history. A bounded run divides the 1–500 record budget among providers, reads up to 12 pages per provider, and resumes the same window on a later check. Only newly stored records consume budget. Successful windows replay the last seven days for arXiv and 14 for OpenAlex, but never dates before the first silent window. Indexing later than this overlap can be missed. Recovery on the same local day publishes that day's briefing.

Worker continuations use a separate authenticated purpose and remain resumable beyond the preview TTL. Key rotation causes an unresumable page to restart from its frozen window. Page commits include evidence, pending analysis intents, run membership and progress. A stale lease can be reclaimed after 15 minutes. Health reserves at most three catch-up submissions per overdue slot and at most ten per owner per pass. After a downtime of several days, health records every slot but the latest as missed and submits one check, which reads from the watermark and covers the gap. Cancellation or exhausted recovery also records a missed slot without moving the provider watermark. Inspect `health.last_check.providers` on partial or failed runs. Operator debug logs contain lag, queue and intent counts and oldest pending time. A stopped host can only detect missed slots after restart.

### Daily reading and delivery (Phase 3, private deployment)

The [daily selection decision](../ADR/353-research-radar-daily-selection.md) uses the same capability and continuation key as monitoring. Upgrade API, maintenance, Jobs and Scheduler processes together. Set `RESEARCH_RADAR_ENABLED=0` until all processes understand the new scope. See the [runbook](../Runbooks/research_radar.md).

1. Preview a search from Watchlists setup or Discovery. An optional `schedule` on preview returns `next_run_at`. Check the sample and confirm the Watchlist, schedule and provider limits. Preview does not save a search.
2. Leave analysis off to collect metadata without model calls. To offer abstract analysis, set `RESEARCH_RADAR_CARD_PROVIDER` and `RESEARCH_RADAR_CARD_MODEL` to a configured gateway destination and restart the maintenance worker. Choose identifiers suitable for display. The monitor list exposes these names in `settings`. Users must opt in with `analysis_enabled: true` and a matching `analysis_target` containing `provider` and `model`. A changed target needs fresh confirmation. An external provider receives the permitted abstract and its opaque version. Radar never downloads a PDF for this step.
3. Set `RESEARCH_RADAR_CARDS_PER_DAY` for the UTC daily attempt ceiling per owner (default 20, maximum 100, zero disables spending). Each monitor also has `limits.cards_per_day`. Attempts including retries consume budget. Check the `research_radar` Jobs domain and `GET /academic/cards?watchlist_id=12` for pending, deferred and failed analysis. `POST /academic/matches/{id}/retry` queues failed analysis without another search. Only verified source sentences are claims. Suggested questions are separate.
4. Configure `delivery` with `max_items` (1–20, default 10) and optional `email`, `chatbook` and `audio` booleans. Each defaults to off. Email uses the owner's account address. Use the existing Watchlists delivery and audio configuration. Review uncertain outcomes at the destination before explicitly authorizing another send. Retry the failed stage through the existing run briefing controls.
5. Open Briefing or `GET /academic/monitors/{id}/briefing` for the last saved selection. The initial baseline and all-failed checks do not publish. Manual checks and recovery of an earlier day add to the next scheduled selection. A successful day can have zero papers. Additional papers remain in Updates. With analysis on, a briefing waits up to 30 minutes for its cards before it is sealed. Saved reports retain the evidence at cutoff and the sealed analysis status, even when the corresponding live card later gains verified passages. Removing a monitor cancels outstanding delivery. Purging removes its snapshots and unshared evidence. Separately delivered copies may still exist.

**Rollback.** Pause monitors, drain the Radar queue and turn off the capability before rolling back workers. Keep additive tables and keys for recovery. Keep legacy producers away from managed academic schedules.

### Confirmed paper handoff

An observation retains trusted identifiers independently of the short-lived Discovery preview. The [handoff endpoint](../API-related/Watchlists_API.md#research-radar) checks for an unambiguous current personal Media version first. A confirmed download refreshes the exact OpenAlex work or versioned arXiv record under catalog policy. A current OA candidate must pass Discovery selection and Media download checks. Eligible results use fresh owner-scoped snapshots of at most five papers. The snapshot request omits the Watchlist search and Workspace contents. Radar disables analysis, claims, embeddings and visual model requests during import.

A Workspace source can become queryable independently of the Radar card. The source keeps its bibliography URL. Workspace activity links to retained version evidence. A card continues to describe the original abstract after PDF retrieval. Studio and Deep Research require a separate user action. [ADR-354](../ADR/354-research-radar-workspace-handoff.md) covers the receipts and their recovery boundary.

## Config keys (exact)

`RESEARCH_JOBS_WORKER_ID`, `RESEARCH_JOBS_LEASE_SECONDS` (fallback `JOBS_LEASE_SECONDS`, default 60), `RESEARCH_JOBS_RENEW_JITTER_SECONDS` (5), `RESEARCH_JOBS_RENEW_THRESHOLD_SECONDS` (10), `RESEARCH_SESSIONS_DB_PATH` / `RESEARCH_OUTPUTS_DIR` (single-user overrides); Jobs keys in [jobs-background.md](./jobs-background.md).

## Boundaries

- Research phases never bypass Jobs; the legacy academic routes use Third_Party helpers outside the phase pipeline.
- Artifacts are written only through the artifact store into per-user outputs dirs with DB manifest rows; the read allowlist is enforced by the service.
- Research shares the `default` queue — queue-level pause/drain affects it.

## Failure behaviors (verified)

| Case | Behavior |
| --- | --- |
| Unsupported phase/job_type | Job failure |
| Session deleted mid-flight | Typed key error ends the job |
| Cancel before/during a phase | Session halted; active job cancelled best-effort |
| Expired lease | Atomic requeue if retry budget remains, else terminal fail (double-attempt guarded) |
| Checkpoint approval in the wrong phase | Rejected by state validation |

## Verified gotchas

1. `app/core/WebSearch/README.md` line anchors for `generate_and_search`/`analyze_and_aggregate` are stale (actual: :533/:695 in `Web_Scraping/WebSearch_APIs.py`).
2. `core/WebSearch/Web_Search.py` is a legacy twin of the production module — production delegates to `Web_Scraping` only.
3. The research worker always passes lease 60, so adaptive leases never engage for research.
4. The module README under `core/Research/` is fresh and accurate — prefer it over older docs.

## Governing decisions

ADR-003 (Jobs vs Scheduler), ADR-007 (research workspace canonical first slice), ADR-051 (retry backoff), ADR-058 (jobs completion row identity). The chatbook counterpart is `research-workspace.md` in the tldw_chatbook repo's architecture reference.

## Related docs

- [jobs-background.md](./jobs-background.md) — the substrate
- [rag.md](./rag.md) — the deep-search pipeline phases call

### Paper exploration (Phase 5A)

A separate [Discovery operation](../../tldw_Server_API/app/core/Research/discovery/exploration.py) resolves the selected observation's arXiv ID, DOI, PMID or PMCID, in that order. It calls the [Firecrawl related-papers endpoint](https://docs.firecrawl.dev/api-reference/endpoint/research-related-papers) through the checked HTTP client once, with redirects disabled, a ten-second deadline and a 1 MiB response cap. It never participates in provider fan-out or scheduled collection.

The Watchlists route checks the account assertion and resolves the owner, Watchlist membership, registered work and retained observation before egress. It rechecks availability and the same evidence after the call. The response preserves provider rank across merged identifier groups and excludes the seed. There is no graph persistence, import, model call or automatic expansion. See [operator controls](../Runbooks/research_radar.md#optional-paper-exploration) and [request fields](../API-related/Watchlists_API.md#explore-a-paper).

### Passage inspection (Phase 5B)

[Inspection](../API-related/Watchlists_API.md#inspect-a-paper) uses the displayed match and observation. Both operations require read access to Watchlists and Media. The local path reuses the identifier and personal ownership checks from handoff without claiming an import lease. It reads a bounded prefix of the current document, scores windows by distinct matching terms and returns exact slices. Offsets refer to the original text, before case folding or trimming. The locator digest covers the selection, document UUID, Media ID, version, offsets and quote. It detects drift. Authorization comes from checking the owner, current role grants, live membership and current document again.

The [Firecrawl read operation](https://docs.firecrawl.dev/api-reference/endpoint/research-paper) is independently gated. Its documented passage fields provide text and a score. Radar checks the echoed question and both canonical and source identifiers, and omits arbitrary provider metadata. Since the API provides no stable source offsets, these results remain temporary leads. Neither search produces a claim verdict. See [rollout and rollback](../Runbooks/research_radar.md#passage-inspection).

### Citation watches (Phase 5C)

[ADR-355](../ADR/355-research-radar-citation-watches.md) describes how a separately approved incoming watch uses an existing daily monitor. The server derives the Watchlist and exact OpenAlex ID from the selected observation. It seals that selection, owner, limits and schedule for confirmation. The job stores the seed in the monitor revision. Discovery queries the OpenAlex reference filter and checks the returned edge on every raw work before normalization. The provider checkpoint includes the target in its authenticated scope.

Each accepted page rechecks the seed under the owner write lock. Self-links consume page capacity but create no membership. Eligible matches share the same Watchlist reservation and daily briefing path as topic results. Purging the original observation stops subsequent collection. See the [operator guide](../Runbooks/research_radar.md#citation-watches) for limits and rollback.

### Relevance in Updates (Phase 5D)

[ADR-356](../ADR/356-research-radar-ranking.md) scopes one explicit judgment to a Watchlist membership. The rating follows that membership across new observations and survives a monitor archive. Reset affects the selected Watchlist. Purging the last link removes its vote. Ratings never change temporal pagination, triage, provider windows, reservations, card text or frozen selections.

The [ranking store](../../tldw_Server_API/app/core/DB_Management/research_radar_ranking.py) reads up to 50 judged and 50 unjudged registered members in descending discovery order, breaking ties by membership ID. The [ranking service](../../tldw_Server_API/app/core/Watchlists/academic_ranking.py) withholds the newest 20 judged papers. It compares those papers and the unjudged candidates with 5–30 earlier examples. Each set of judgments must contain both labels. Before returning scores it rechecks access and compares the current titles, votes, membership and Workspace context with the original snapshot.

Scores use cosine similarity between unit title embeddings. Feedback fit is 0.5 plus one quarter of the difference between mean similarity to relevant and irrelevant training papers. Novelty is one minus the largest nonnegative similarity to any training paper. Workspace fit is the largest nonnegative similarity to a selected private source title. With Workspace context, the weights are 70% feedback, 10% novelty and 20% Workspace fit. Without it they are 90% feedback and 10% novelty. Ties retain discovery order.

Precision at ten is the number of relevant papers in the first ten divided by ten. The same 20 held-out works are evaluated in both orders. Lower precision suppresses the suggestions. An equal result permits the reader's explicit choice and does not establish an improvement. The score components explain ordering within the sample. They cannot estimate recall or the relevance of unjudged work.
