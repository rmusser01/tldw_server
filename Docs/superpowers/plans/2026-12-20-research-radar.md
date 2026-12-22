# Research Radar Implementation Plan

> **For agentic workers:** Use superpowers:executing-plans or superpowers:subagent-driven-development task by task. Checkboxes track future work. Phase 1 tracking is under TASK-16929.

**Goal:** Deliver the daily search → evidence-linked card → authorized Workspace import journey in [Research Radar PRD](../../Product/Research_Radar_PRD.md), then evaluate personalization and trends.

**Architecture:** Extend Watchlists monitoring, Research Discovery and Media ingestion. Keep durable observation state in the owner's content database. Reuse the recurring Watchlists task and briefing delivery. Use Jobs for separately managed, user-visible paper analysis.

**Tech stack:** FastAPI, Pydantic, DB Management (SQLite and PostgreSQL), APScheduler, Scheduler, Jobs, React/TypeScript, pytest, Hypothesis, Vitest and Playwright.

Draft · 20 December 2026 · TASK-16928 covers these documents only · [Reviewed dev revision](https://github.com/rmusser01/tldw_server/tree/83b1c595280)

---

## Scope, order and ownership

| Stage | Depends on | PRD | Deliverable | Release gate |
|---|---|---|---|---|
| 1 · Search | Existing Discovery | RR-01, RR-02, RR-07 | Validated queries and incremental provider pages | Internal fixtures and preview |
| 2 · Continuity | Stage 1 | RR-01, RR-02, RR-03, RR-07 | Durable monitors, history, catch-up and health | Private test deployment |
| 3 · Daily reading | Stage 2 | RR-01, RR-02, RR-03, RR-04, RR-05, RR-07 | Setup, Updates, verified cards and briefing | Internal end-to-end run |
| 4 · Workspace and release | Stages 2–3 | RR-06, RR-07 and A1–A7 | Import and recovery, release testing | **First production release** |
| 5A · Explore | Stage 4 retained evidence | RR-11 | Similar papers, citers and references | A8 |
| 5B · Inspect | 5A identity checks | RR-12 | Question-specific passage inspection | A9 |
| 5C · Watch | Stage 4 recovery and 5A | RR-13 | Citation watches and incremental coverage | A10 |
| 5D–G · Follow-ons | Pilot measurements | RR-08, RR-09, RR-10 | Ranking, additional providers, trends and review suggestions | Separate opt-ins and decisions |

Each numbered task is a candidate reviewable commit or PR. Before editing, search and create or reuse an implementation task with backlog-py, link the PRD and record its ADR check. Follow the repository test-first workflow per checkbox group. Keep implementation status in those tasks. Recheck integrated dev before execution. The planning checkout predates some UI client fixes. Reuse [the dev client](https://github.com/rmusser01/tldw_server/blob/83b1c595280/apps/packages/ui/src/services/research-discovery.ts) and its query parameter handling for DOI and arXiv. Never reintroduce the older JSON-body requests.

### Decision before persistence

**ADR check.** ADR required: no for the plan itself. Follow [003](../../ADR/003-jobs-vs-scheduler-default.md), [018](../../ADR/018-resource-governance-endpoint-policy-and-route-map.md), [025](../../ADR/025-llm-provider-adapter-routing-and-overrides.md), [026](../../ADR/026-security-outbound-egress-and-ssrf-policy.md), [094](../../ADR/094-jobs-resource-admission-and-domain-publication.md), [141 on dev](https://github.com/rmusser01/tldw_server/blob/83b1c595280/Docs/ADR/141-watchlists-cadence-ia-and-ecosystem-boundaries.md) and [145](../../ADR/145-research-workspace-calm-ia-evidence-integrity-and-server-first-persistence.md). ADR required: yes for the new durable contract. See [proposed ADR-343](../../ADR/343-research-radar-monitoring-and-identity.md) for the Phase 2 implementation. This plan proposes the following choices for owner review before introducing public types or persistence.

- Attach one typed academic monitor to one Watchlists job and one Watchlist. Keep URL-based feed schemas unchanged. A monitor owns its query revision, provider set and budgets. Give it a separate typed API and storage. The job's scope references the monitor. Dispatch this scope before enumerating feeds. An invalid or disabled scope must fail closed, never default to all feeds.
- Existing source rows require a URL and scraped items require a source ID. Expose academic matches as a separate typed collection alongside feed Updates. Use an academic selection reader keyed by match ID and evidence version for briefing creation and retries. Do not pass academic IDs to scraped-item or Collections lookups. Keep a single occurrence and delivery implementation. Mixed feeds and monitors share navigation and history, with separate job occurrences in v1.
- Reconcile actual code with proposed [partial runs](../../ADR/109-watchlists-partial-runs.md), [feed health](../../ADR/116-watchlists-feed-auto-pause.md), [schedule ownership](https://github.com/rmusser01/tldw_server/blob/83b1c595280/Docs/ADR/322-watchlist-schedule-generation-ownership.md) and [output recovery](https://github.com/rmusser01/tldw_server/blob/83b1c595280/Docs/ADR/292-watchlists-output-enrichment-recovery.md). Keep legacy output enrichment on its existing Scheduler path. A paper card has its own retry, cost and status controls in Jobs. Check the current ADR index for renumbering.
- Verify the schedule generation check, record retention and purge semantics, late-arrival horizon, provider access policies, commercial model permissions and disclosure text with owners. Ship additive schema first. Keep academic writes and dispatch behind the same server capability until every worker understands the new scope.

### Proposed interfaces

Paths below are relative to `/api/v1/watchlists`. Responses are owner-scoped. Use the existing error envelope and pagination conventions. The [private deployment guide](../../Architecture/research.md#research-radar-monitoring-phase-2-private-deployment) covers monitoring, analysis and delivery. [Workspace handoff](../../API-related/Watchlists_API.md#research-radar) uses an explicit private destination for each confirmation.

| Operation | Inputs and response | Failure to test |
|---|---|---|
| `POST /academic/preview` | Typed query and window → normalized criteria, provider support, sample, truncation, estimated work and warnings | Unsupported filters reported by provider without broadening |
| `POST /academic/monitors`, `GET/PATCH/DELETE /academic/monitors/{id}` | Watchlist ID, criteria, timezone, limits, optional workspace, confirmation key → monitor, revision, job, next run and health. List via GET on collection. | Repeated key with conflicting payload, stale edit, inaccessible destination |
| Existing job run and run detail | Check now and existing scheduled execution → run plus provider coverage and continuation state | Stale generation, paused monitor, partial and no usable providers |
| `GET /academic/matches`, `GET /academic/matches/{id}` | Watchlist or run filter, cursor → work version, triage, provenance, coverage and card. Detail resolves authorized passages. | Evidence removed, cross-owner cursor, stale version |
| `GET /academic/cards?watchlist_id={id}`, `GET /academic/monitors/{id}/briefing` | Live analysis counts and oldest pending time, or a frozen daily selection with coverage and receipt status | Updated card after publication, monitor archived, evidence purged |
| `POST /academic/matches/{id}/retry`, `POST /academic/monitors/{id}/purge` | Idempotent analysis retry or separate confirmed history purge → receipt and status | Budget exhausted, stale request or retained shared membership |
| `GET /academic/matches/{id}/observations/{observation_id}` | Exact retained evidence and work ID | Stale link, cross-owner read, more than 100 later observations |
| `POST /academic/handoff` | Selected match versions and target workspace with retrieval confirmation → ordered outcomes and retry references | Restricted, stale, revoked, duplicate and partial-import cases |

Illustrative creation request for a deployment advertising this provider and model in `GET /academic/monitors` settings

```json
{
  "watchlist_id": 12,
  "query": {"text": "deficit irrigation maize yield", "providers": ["openalex", "arxiv"]},
  "schedule": {"local_time": "07:30", "timezone": "America/Denver"},
  "limits": {"initial_days": 7, "works_per_run": 200, "cards_per_day": 20},
  "analysis_enabled": true,
  "analysis_target": {"provider": "ollama", "model": "example-model"},
  "delivery": {"max_items": 10, "email": false, "chatbook": false, "audio": false},
  "confirmation_key": "demo-confirmation-01"
}
```

## Implementation tasks

Paths use **API** = `tldw_Server_API/app`, **T** = `tldw_Server_API/tests`, **UI** = `apps/packages/ui/src`, **WL** = `UI/components/Option/Watchlists`, **RW** = `UI/components/Option/ResearchWorkspace`. New files below are proposed. Check existing package conventions before adding them.

### Stage 1 · Discovery foundations

**Status:** Complete · TASK-16929 · [implementation base](https://github.com/rmusser01/tldw_server/tree/2d889eb3534)

**Goal:** Prove that the supported providers can return traceable, bounded, resumable results before enabling a schedule.

#### Phase 1 design review · TASK-16929

On dev `2d889eb3534`, the interactive router uses Third_Party clients. The separate V2 gateway explicitly skips OpenAlex and pins its import boundary. Keep the new internal page operation on the active router, enforce preflight, rate limits and timeouts there, and leave V2 and the interactive request contract intact. ADR required: no for this internal extension under [ADR-026](../../ADR/026-security-outbound-egress-and-ssrf-policy.md). Stage 2 still needs its persistence decision.

- An [OpenAlex index](https://help.openalex.org/data/works/attributes/) supplies positions, not permission. Use a conservative primary-license allowlist, a bounded reconstruction and a visible metadata-only reason. Keep the provider version and locator with the observation.
- Use [exact ORCID and ISSN filters](https://help.openalex.org/api/filtering/) and show matching provider identities for confirmation. Never accept an author name as an identifier. The later editor must surface zero or ambiguous matches. Category constraints apply only to arXiv.
- Freeze inclusive UTC calendar days. [OpenAlex publication dates](https://help.openalex.org/api/paging/) and [arXiv submission dates](https://info.arxiv.org/help/api/user-manual.html) are different clocks. Use date order and signed, expiring local progress. Never accept a continuation URL. Neither provider guarantees an immutable snapshot. Use bounded slices and replay overlapping windows in Stage 2. Treat stalled, truncated or inconsistent pages as incomplete.
- Preview must not persist a snapshot, enqueue analysis, resolve PDFs or send notifications. This stage implements the internal contract. Public monitor endpoints, durable keys, schedules, triage and UI remain later work.

**1.1 · Recover OpenAlex evidence**

- [x] Create `T/Research/test_radar_openalex.py`. Start with a failing fixture for `{"water":[0,2],"saves":[1]}` → “water saves water”. Add out-of-order, repeated, conflicting, negative, sparse, excessive and missing positions. Property-test round trips for bounded valid inputs.
- [x] Modify `API/core/Third_Party/OpenAlex.py` and test through `API/core/Research/discovery/adapters.py`. Validate counts and positions before allocation. Return no abstract for malformed or over-budget input and record a safe reason. Preserve the provider, source revision and evidence location. Verify the interactive response and merged provenance remain compatible.
- [x] Run the Stage 1 command below, confirm the original failure turns green and commit this fix independently.

**1.2 · Introduce a paged academic query**

- [x] Create `T/Research/test_radar_pages.py` for a two-page search, capped response, repeated cursor, expiry, upstream timeout, rate limit, unsupported filter, ambiguous author and late-indexed paper. Assert a preview cannot schedule or ingest.
- [x] Add `API/core/Research/discovery/monitoring.py` with typed criteria, provider capabilities and page results. Use the existing catalog and extend `adapters.py`, `router.py` and `service.py` in the same package through approved provider routes. Preserve existing interactive limits. Bind continuation tokens to the query, owner and window. Reject raw continuation URLs. Normalize record DOIs and validate ORCID, ISSN and category inputs and surface provider-specific capability differences.
- [x] Support OpenAlex topic and resolved ID filters plus arXiv topic/category searches. For each provider document the actual date field and stable sort available. Where stable pagination is unavailable, bound time slices, overlap and deduplicate. Report unresolved overflow as incomplete. Never claim exhaustive coverage from a provider returning only top results.
- [x] Replay the fixtures with reversed arrival order. Commit only when pages converge to the same work set and unchanged interactive discovery tests pass.

**Implementation notes.** [Internal page contract](../../Architecture/research.md#research-radar-pages-internal). The existing catalog controls source availability. Keep the filter matrix with the monitoring criteria and load the new module on demand so interactive and Deep Research entrypoints retain their import contracts. Each call reads at most 100 items over at most 31 UTC days. The token carries an authenticated offset, observed total, previous page IDs as bounded fingerprints and confirmed provider IDs. It expires after 24 hours. Repeated provider IDs within or across adjacent pages require replay. Separate records with a shared DOI can still contribute distinct evidence.

**Stage 2 dependencies.** Provision a shared continuation key outside user input. Replay the same frozen window after key rotation or expiry. Persist cross-page and cross-run deduplication and compare distinct observation counts with reported totals before closing a window. A preview with zero matches cannot confirm an author or venue. Store the confirmed provider IDs with the approved revision so subsequent empty days can be distinguished from unresolved previews. Fixture coverage is offline. Verify live provider limits and filters before enabling schedules.

**Success criteria and tests:** The preview and page portions of A1 and A2 pass in isolation. The two-provider replay yields four observations and three distinct DOI fingerprints. Schedule confirmation, crash recovery, durable identity and notification counts remain Stage 2 and later gates. For a provider that cannot honor the requested constraints, require an explicit edit before confirmation.

### Stage 2 · Durable monitoring and recovery

**Status:** Complete · TASK-16930 · capability disabled by default

**ADR check.** ADR required: yes. [ADR-343](../../ADR/343-research-radar-monitoring-and-identity.md) proposes the durable monitoring, alias ownership and schedule recovery contract. Phase 1 review found that confirmed filters need an explicit empty-day path, a merged result can hide distinct provider records and non-adjacent duplicates can escape the previous-page guard. Test these before persisting a watermark.

**Goal:** Capture each work once per Watchlist, survive interruptions and surface missed coverage without needing an LLM.

**Implementation decisions.** The [private deployment guide](../../Architecture/research.md#research-radar-monitoring-phase-2-private-deployment) documents activation, requests and recovery. Confirm exact IDs with an owner-bound proof. Preserve unmerged records to count provider observations. Use a durable worker continuation with separate authentication scope from the expiring interactive cursor. A position from a rotated key forces bounded replay. Serialize database mutations per owner and keep provider reads outside transactions. A replacement run carries forward committed page counts and match links.

The managed schedule ID pins the daily time and zone. Both producers freeze the owner, generation, local date and time, time zone, nominal UTC instant, trigger and logical occurrence ID before admission. The worker verifies the frozen values against the current generation and persists them with the receipt's run. A separate handler and queue prevent legacy consumers from claiming academic tasks. Catch up in order, one due date at a time. Cancelled or exhausted attempts leave a missed-slot record and preserve provider progress.

**Boundary with Stage 3.** When enabled, analysis creates durable intents. Stage 3 owns submitting and reconciling card Jobs, enforcing daily model spend, and publishing eligible work to briefings. This stage sends no notifications or model requests.

**2.1 · Store identity and progress**

- [x] Record the ADR decision above. Write `T/Watchlists/test_radar_store.py` against both supported content backends. Cover migration reruns, races, conflicting aliases, owner separation, revisions, archived jobs, restore and purge.
- [x] Add `API/core/DB_Management/research_radar.py` and integrate schema initialization with `API/core/DB_Management/Watchlists_DB.py`. Implement indexed owner-scoped lookups and uniqueness for monitor revision, provider checkpoint, work aliases, observation version, Watchlist membership, per-run match and pending analysis intent. Retain original attribution separately from the canonical work. Use the existing DB abstractions for every write.
- [x] Extend `API/core/Research/discovery/identity.py` or add a companion resolver. Match exact compatible aliases before weaker hints. Preserve the relationship between explicitly linked preprint and published versions. Queue uncertain matches for review. Concurrency tests must produce one active alias binding and stable triage.
- [x] Commit additive migrations and tests after a seeded old catalog upgrades twice without losing feeds, outputs or owner boundaries.

**2.2 · Execute one monitor**

- [x] Write `T/Watchlists/test_radar_runs.py`. Crash before and after page commit, retry the same occurrence, change the schedule mid-page, exhaust the budget, lose one source, lose both and recover. Simulate two local clock transitions and concurrent check-now requests.
- [x] Add `API/core/Watchlists/academic_monitor.py`. Integrate `pipeline.py`, `API/core/Scheduler/handlers/watchlists.py` and `API/services/workflows_scheduler.py`. Reuse the owner-bound job, existing recurrence and cancellation semantics. No additional recurring schedule per provider.
- [x] Before queue admission freeze the intended local date and time, zone, resolved UTC instant and stable occurrence ID. Propagate these with the trigger kind (scheduled, manual or catch-up), owner and schedule generation through the handler, run record and retries. Test a worker that starts after midnight and a retry that receives a different run ID. Neither may change the delivery slot or convert a manual check into a scheduled send.
- [x] Apply the following transaction sequence per provider page. Do network I/O outside the transaction. Recheck the revision before delivery as well as before persistence.

```text
freeze window end and load provider continuation
fetch one bounded page using approved discovery adapter
begin owner transaction
    verify monitor revision, active schedule generation and checkpoint revision
    merge aliases and record unique version observations
    retain provenance and insert newly eligible Watchlist memberships
    record run matches and any pending analysis intent
    save next cursor or completed window boundary
commit
dispatch pending work from durable intents and reconcile unacknowledged work
```

- [x] A first run records baseline membership without notification. A resumed page keeps its original window and baseline flag. Leave the watermark unchanged on failed fetch or rollback. Store a within-page offset or replay the same page when a cap splits it. Verify A2 and the collection portion of A3 before committing.

**2.3 · Expose lifecycle and health**

- [x] Test `T/Watchlists/test_radar_api.py` and `T/Watchlists/test_radar_health.py` for preview-only calls, replay, revision conflicts, missed schedules, no-op checks, quota limits and cross-tenant denial. Add tests for every route's policy mapping.
- [x] Add `API/api/v1/schemas/research_radar_schemas.py` and `API/api/v1/endpoints/research_radar.py`. Register in `API/api/v1/router_groups/content.py` under Watchlists. Validate the authenticated owner, resource policies, request bounds, permissions and rate limits. Bind schedule creation to a recoverable pending state until attachment succeeds. Include pause/resume via PATCH and history purge via a separate confirmed command.
- [x] Add `API/services/research_radar_health.py` using the existing lifecycle service registration pattern. Compare expected occurrence plus grace with durable run receipts independently of schedule dispatch. Distinguish overdue, paused, partial, complete-empty and failed. Alert once, expose recovery and bound catch-up. Report collection lag, oldest pending intent and safe counts without query text.
- [x] Commit behind the disabled capability after the API, storage and health portions of A1–A3 and A6 pass. Exercise UI and delivery in Stage 3. Confirm ordinary Watchlist schedules still operate with Radar off.

**Success criteria and tests:** Restart mid-page with overlapping windows, verify no skipped matches and distinguish incomplete coverage from success on both databases. Verify an old worker cannot claim an academic job before enabling dispatch.

**Verification.** The Stage 2 test list plus both Radar Discovery modules passed 185 tests. A broader scheduling, API and storage suite passed 221 tests. These suites overlap. Six focused checks passed for the seeded catalog upgrade and PostgreSQL controls and storage. Replay tests include rollback before the checkpoint and recovery after commit, a non-adjacent duplicate, two missed days, stale registration, exhausted recovery and repeated check-now keys. Provider responses were mocked. Real provider quotas and the private rollout remain deployment checks.

### Stage 3 · Daily reading

**Status:** Complete · TASK-16933 · private capability remains off by default

An ADR is required for daily publication identity and frozen evidence. See [proposed ADR-344](../../ADR/344-research-radar-daily-selection.md) and TASK-16933. The Phase 2 review found that the first match marker already identifies the responsible monitor, while collection receipts vary by schedule generation. Keep the first assignment and enforce a separate daily publication key across generations. Require a pinned model before processing existing analysis intents.

**Goal:** Let a researcher save a search and inspect an evidence-linked briefing while analysis continues in the background.

**Implementation notes.** The two setup surfaces share a monitor editor and a capability-gated client in `services/research-radar.ts`. Reading operations use `services/research-radar-reading.ts`. Monitor lifecycle and catch-up scheduling live under `app/services`. Both routers use a shared error translator. The initial release uses verified quotations from permitted abstracts. The Workspace entry point saves a Watchlist search only. Phase 3 tests access loss against the Watchlist itself. Grant expiry on attachment remains part of Stage 4.

**3.1 · Set up and manage a monitor**

- [x] Create `WL/__tests__/ResearchRadarSetup.test.tsx` using responses validated against the real Pydantic models. Cover a duplicate click, unsupported provider, partial preview, offline edit, stale revision, cancelled save and an expired workspace grant. Confirm keyboard focus returns to the initiating control.
- [x] Extend `UI/services/research-discovery.ts`, `UI/services/watchlists.ts` and `UI/types/watchlists.ts`. Add `WL/SetupWizard/AcademicMonitorEditor.tsx` for both `RW/SourcesPane/DiscoverPapersTab.tsx` and `WL/SetupWizard/WatchlistSetupWizard.tsx`. Submit only confirmed criteria. Show provider limits, rights restrictions, projected model use and next execution. Never reuse preview IDs as monitor IDs.
- [x] Expose coverage, controls and overdue alerts in `WL/SourcesTab/SourceHealthSummary.tsx` and the existing monitor and activity views. Localize labels, preserve the original feed editor and commit after UI tests and A1 pass.

**3.2 · Generate evidence-linked cards**

- [x] Write `T/Watchlists/test_radar_cards.py` for exact evidence spans, unsupported numbers, conflicting versions, inaccessible full text, model refusal, retry after crash, budget exhaustion, stale completion and two workers claiming one result.
- [x] Add `API/core/Watchlists/academic_cards.py` and `API/core/Watchlists/academic_card_jobs.py`. Register the worker through existing Jobs admission and lifecycle paths. Consume recoverable analysis intents using owner, work version, evidence version and extraction configuration as the logical key. Charge attempts against a server-enforced daily allowance and operator ceiling. Persist a fair retry order and defer excess work with an explicit reason and next eligible time.
- [x] Use the existing LLM gateway and Claims verification boundary. Validate typed fields, source version and span bounds, verify textual and numerical support, and suppress rejected fields. Align extraction fields with `RW/StudioPane/literature-workproducts.ts`. Store excerpt, location, source version, prompt version and model identity with successful claims. Treat questions as suggestions. No model call for metadata alone.
- [x] Keep the card readable during retries. Reject completion against a deleted or superseded input. Reconcile intent-to-Job failures without rerunning collection. Test repeated dispatch and verify only one result becomes authoritative. Commit after the card processing portion of A4 passes.

**3.3 · Freeze and deliver the daily selection**

- [x] Create `T/Watchlists/test_radar_briefing.py` and `WL/__tests__/ResearchRadarBriefing.test.tsx`. Cover two monitors matching one DOI, retry with a new run ID, ambiguous email acknowledgement, an empty day, delayed analysis, and recovery after selection. Include mixed feed and academic navigation.
- [x] Extend `API/core/Watchlists/briefing_fulfillment.py`, `briefing_contract.py`, `briefing_delivery.py` and `report_evidence.py` in that package. Keep existing run-based keys for feeds. For Radar derive one stable occurrence from owner, monitor and intended local slot with its resolved UTC instant. Persist schedule generation for validation, independent of the retry run ID. Apply the PRD's daylight-saving rules.
- [x] Atomically reserve the first Watchlist match for one monitor. Freeze its outstanding entries through the cutoff with selected and omitted IDs, card versions and coverage. Count omitted items once and link to the full Updates view. Manual checks and catch-up only populate pending entries. On a partial day preserve a late provider's entries for the next slot. Do not lose the pool when all providers fail. Suppress automatic resends of uncertain external deliveries.
- [x] Render the same selected versions in `WL/OverviewTab/LatestBriefing.tsx`, `WL/ItemsTab/ItemsTab.tsx` and `WL/OutputsTab/ReportEvidencePanel.tsx` using a new `WL/ItemsTab/AcademicPaperCard.tsx`. Label subsequently enriched live cards separately from frozen report evidence. Reuse notification, Chatbook and audio adapters, including per-stage retries. Run A3, A4 and A6 in full, including delivery retries, before committing.

**Success criteria and tests:** Run the synthetic morning twice with the clock fixed. The same three work entries remain, one briefing is delivered per scheduled slot and a deferred card can finish without changing the frozen report.

**Verification.** All 109 Radar backend cases passed with the repository's SQLite and PostgreSQL fixtures. The 14 setup and reading tests and the Chromium keyboard flow passed against controlled provider and delivery fixtures. Adjacent Watchlists and Workspace checks included targeted reruns for slow cases. Inspect TASK-16933 for the test groups and commands. The repository layering test still flags two unrelated imports in Persona storage and Visual Novel audio. Neither the baseline nor those modules changed here.

**Phase 2 review follow-up.** Moving the scheduling operations to `services/research_radar_monitors.py` and `services/research_radar_health.py` removed the core dependency on services. Both endpoints import `api/v1/utils/research_radar_errors.py`. Monitors created before Phase 3 can keep collecting. They require a new explicit target for analysis. A daily publication uses the first match marker and the original observation's query revision. A schedule edit cannot publish a second briefing for that local date.

### Stage 4 · Workspace handoff and first release

**Status:** Local implementation complete · Release gates pending · TASK-16935

**ADR check.** A new ADR is required for the durable cross-database recovery contract. [Proposed ADR-345](../../ADR/345-research-radar-workspace-handoff.md) follows ADR-145, ADR-026, ADR-343 and ADR-344. Phase 3 review found a 100-observation live detail window, separate frozen and current versions and no retained PDF candidates. Resolve the exact pair directly from durable evidence, recheck permission and refresh candidate policy on explicit download only.

**Goal:** Confirm selected work reaches a private Workspace, including when the original preview has expired.

**4.1 · Recover and import selections**

- [x] Create `T/MediaIngestion_NEW/unit/test_radar_handoff.py` and `T/Watchlists/test_radar_handoff_api.py`. Expire the snapshot, revoke a grant after confirmation, reuse an existing Media item, reject a restricted PDF, lose the response after ingestion and retry only unresolved items. Include six eligible PDFs alongside a restricted paper, a metadata-only record and an existing authorized item that no longer has a PDF candidate.
- [x] Add `API/core/Watchlists/academic_handoff.py`. Resolve authorized work versions from durable observations. Look up existing, readable Media by trusted identifiers before requiring any current PDF candidate. Recheck owner and access. For remaining items resolve current permitted candidates. Return restricted and metadata-only outcomes separately.
- [x] Persist a fresh owner-scoped discovery snapshot of eligible records using the Discovery snapshot writer. Resolve result and candidate pairs in batches of at most five through `API/core/Research/discovery/selection.py` and reuse `API/core/Ingestion_Media_Processing/research_discovery_handoff.py`. Keep input order across batches, isolate individual failures and recheck policy if access changes. Preserve policy checks, trusted identifiers and duplicate handling. Never manufacture a candidate from an arbitrary client URL.
- [x] Persist per-selection receipts for Media creation and workspace attachment separately. Recheck destination rights immediately before attach. Recover a missing attachment without creating another Media record. Use existing source readiness checks and keep denied or failed items selectable in Updates.
- [x] Add `WL/ItemsTab/AcademicHandoffDialog.tsx`, connect to `RW/SourcesPane/AddSourceModal.tsx` source registration behavior and use existing Workspace persistence. Show explicit destination, full-text confirmation and individual outcomes. Verify A5 and commit with `WL/__tests__/ResearchRadarHandoff.test.tsx`.

**Implementation notes.** Use the [operator runbook](../../Runbooks/research_radar.md). One server operation performs the source registration used by the Workspace picker. The browser never coordinates two writes. Each confirmation chooses a destination explicitly. A default Workspace preference remains outside this handoff. Authorization and document version checks run again before publication. If membership already exists and processing failed, continue recovery in Workspace. Reuse-only recovery does not require space for a second copy.

**4.2 · Release rehearsal**

- [x] Add `apps/tldw-frontend/e2e/workflows/research-radar.spec.ts` using the mounted academic backend and deterministic upstream fixtures. Exercise keyboard interaction, accessible status text, lost-response recovery, disabled capability and isolation with temporary principals.
- [ ] Run the complete deployed A1–A7 rehearsal with two users, then single-user mode. Include a role change, disabled capability, upgrade with old feeds, crash recovery, screen reader and keyboard checks. Keep live providers out of CI.
- [x] Update `Docs/API-related/Watchlists_API.md`, `Docs/Architecture/watchlists.md`, `Docs/Architecture/research.md` and add `Docs/Runbooks/research_radar.md`. Explain setup, current provider limits, missed windows, alert suppression, daily budgets, recovery, deletion, evidence access and known gaps. Record the release revision and attach test outcomes to the implementation task.
- [ ] Deploy additive migrations and compatible readers before enabling any writes. Verify all schedulers and workers recognize the scope. Enable for an opt-in test owner, compare provider totals against the frozen corpus and observe at least two daily slots plus one restart. Expand only after the release gates below pass.

**Success criteria and tests:** All A1–A7 pass, a card opens its supporting text and a permitted paper reaches a ready workspace exactly once after 48 simulated hours. No automatic downloads or unapproved model use. Existing Watchlists and interactive Research continue functioning. Record unavailable environments explicitly.

#### Local rehearsal at `bc12b547bbe`

| Gate | Evidence from the local run |
| --- | --- |
| A1 | Browser setup covered preview, cancel and confirmation. Lifecycle and Scheduler tests covered revisions, pause, resume, missed dispatch and daylight saving transitions. |
| A2 | Run replay and page recovery tests covered shared works, provider overlap and abandoned runs. The browser fixture replayed a single paper across two simulated slots, with one new membership followed by zero. |
| A3 | Health, briefing and delivery tests covered partial and failed days, manual and catch-up pooling, omitted entries and retries. |
| A4 | Card tests rejected unsupported claims and verified extraction budgets. The browser opened a highlighted, version-bound passage. |
| A5 | Expired preview, mixed eligibility, current Media version, permission changes, quota recovery and concurrent attachment tests used isolated catalogs. A dropped response and keyboard retry yielded the same source ID in both fixture modes. The second account could neither read nor import the first account's paper. |
| A6 | Legacy migration, shared retention, frozen delivery and retry tests exercised the individual lifecycle boundaries. |
| A7 | Chromium checked named controls, keyboard actions, focus restoration, offline retry and access to the original evidence. Manual screen-reader acceptance remains open. |

These checks used deterministic providers and temporary accounts. The local fixture reopens the catalog. It does not exercise an actual fleet restart. Keep the production switch off pending the [operator rehearsal](../../Runbooks/research_radar.md#rehearsal-and-promotion).

### Stage 5 · Explore, verify and watch

**Status:** 5A–5D and 5F implemented locally. 5E supplies the offline journal comparison. 5G remains an offline prototype. See the [release review](#release-review--task-16943) for the decision on each scope.

**ADR check.** No new ADR for 5A. [ADR-026](../../ADR/026-security-outbound-egress-and-ssrf-policy.md) covers outbound requests and [ADR-018](../../ADR/018-resource-governance-endpoint-policy-and-route-map.md) covers admission. Proposed ADRs [343](../../ADR/343-research-radar-monitoring-and-identity.md), [344](../../ADR/344-research-radar-daily-selection.md) and [345](../../ADR/345-research-radar-workspace-handoff.md) define retained identity and publication boundaries. Exploration adds a read-only operation with no new storage or job type. Reassess before retaining external text or scheduling citation follows.

**5A · RR-11 · Paper exploration**

**Goal.** Explore one displayed paper through the [Firecrawl Research Index](https://docs.firecrawl.dev/features/research). Keep the Stage 4 rollout gates intact. Operator opt-in and manual submission are independent of daily collection.

1. [x] Revise the PRD and plan. Keep the 30-day pilot and independently reversible follow-ons.
2. [x] Review Phase 4 ownership, historical evidence, recovery and quota handling. Reproduce actionable issues with fixtures before fixing them.
3. [x] Add an isolated operation in `API/core/Research/discovery` and a checked Third_Party adapter. Use a fixed provider endpoint, server-only credentials, one call, bounded payload and timeout. Accept DOI, arXiv, PMID or PMCID from retained aliases only. Test the three directions, duplicate aliases, self-links, malformed or partial results, limits and provider errors without live requests.
4. [x] Add `POST /academic/matches/{match_id}/observations/{observation_id}/explore` under Watchlists. Accept only mode, intent and limit. Check current owner, expected account, read scope, provider enablement and rate limits. Recheck the exact evidence before returning. Test disabled, denied, stale, purged and historical cases plus no daily side effects.
5. [x] Offer an accessible action on live and frozen cards. Disclose the provider and outgoing fields. Require a new submit for each direction. Test cancel, retry, stale responses, keyboard focus, safe links, empty and truncated states. Document configuration, rollback and local test results.

**Acceptance.** A8 must pass with deterministic responses. Compare useful results and request cost by direction before enabling more broadly. Disable the exploration switch to return to the existing Radar experience.

**Local verification · TASK-16936.** 113 backend tests passed across the changed areas, including the isolated PostgreSQL handoff case. 452 UI tests and three Chromium flows in each fixture account mode passed. The browser rehearsal covers cancellation, keyboard focus, three manual lookups, a fresh evidence check and unchanged selection. Historical and daily-selection fixtures cover later aliases, truncated results and timeout. Fast local CI, Bandit, scoped TypeScript, ESLint and OpenAPI generation passed. The [runbook](../../Runbooks/research_radar.md#optional-paper-exploration) describes opt-in and rollback. These checks used simulated provider responses and disposable accounts. Verify production access, actual coverage and cost before widening the pilot.

**5B · RR-12 · Passage inspection**

**ADR check.** ADR required: no. [ADR-145](../../ADR/145-research-workspace-calm-ia-evidence-integrity-and-server-first-persistence.md) governs evidence integrity. ADR-018, ADR-026 and proposed ADRs 343–345 above govern authorization, egress and publication identity. The reader has no persistence, new worker or verdict contract.

1. [x] Review 5A. Keep self-link and duplicate suppression intact even if an alias bridge has no displayable title. Check sensitive response caching.
2. [x] Support one explicitly requested [Firecrawl reader](https://docs.firecrawl.dev/api-reference/endpoint/research-paper) lookup under an independent opt-in. Send only the retained seed, question and count. Test status, timeout, response limits, mismatched papers and partial results. The provider supplies text and score without stable document offsets. Display short, ephemeral leads only, with the provider paper ID and retrieval time. Require deployment review of source permissions and provider retention before enablement.
3. [x] Search current, authorized personal Media first. Resolve by identifier and current version, never by title. Rank bounded exact slices locally. Recheck the owner, grants, paper, version, locator and quote before display or reuse. Reject unavailable versions. Test Unicode offsets, tampering, replacement, revoked access and no imports.
4. [x] Add scoped inspection and recheck routes and live and frozen card controls. Local search must send no text outside the server. Require a separate disclosed action for each provider call. Show source, version, location, retrieval time and verified count per question. A missing passage cannot refute a finding. Keep the original card and saved artifacts unchanged.
5. [x] Verify A9 using offline provider fixtures, real local Media, browser and authorization tests. Document controls, rollback and results. Keep query and excerpt data out of persistence and diagnostics.

**A9 local verification · TASK-16937.** The fixture question “plots” found one verified local excerpt and its locator reopened the same text. A separate Firecrawl fixture supplied one lead and zero verified excerpts. Tests rejected altered offsets, unavailable revisions, purged records and revoked grants. 162 backend and 470 UI tests passed, along with scoped TypeScript, ESLint, fast CI, OpenAPI drift and Bandit checks. Chromium covered inspection in both fixture account modes, plus the previous handoff and exploration workflows in multi-user mode. The disabled-feed test passed after warming the Next.js server following a first-load chunk error. Live provider yield, production permissions, retention and cost remain deployment checks. See the [operator runbook](../../Runbooks/research_radar.md#passage-inspection).

**5C · RR-13 · Expanded monitoring**

**ADR check.** ADR required: yes. Proposed [ADR-346](../../ADR/346-research-radar-citation-watches.md) adds durable seed authorization and independent activation to ADRs 343 and 344. OpenAlex is the counted citation source. Firecrawl remains an offline coverage candidate.

1. [x] Review 5B and reproduce contradictory provider identifiers against local and external passage verification.
2. [x] Implement the [offline comparison](../../Runbooks/research_radar_coverage.md) for matched provider captures on a frozen known-work corpus, including biomedical preprints. Report missing pages, rank limits, dates, unique contributions and unresolved coverage. Keep new recurring providers off.
3. [x] Bind preview and confirmation to the original owner, monitor settings and retained OpenAlex seed. Test read/write separation, stale accounts, invalid parameters and confirmation replay.
4. [x] Reuse the daily job and checkpoint path. Validate edges and the seed, bound per-run work and test A10 including restart, overlap, purge and cancellation.
5. [x] Add live and frozen controls, scoped confirmation, monitor management and coverage warnings. Verify the rollout and rollback instructions.

**Provider evaluation gate.** The simulated four-work fixture exercises missing pages, a rank limit and an update date without a publication date. The OpenAlex and arXiv union covers two, adding the simulated Firecrawl rows covers three. The apparent increment is one biomedical preprint. Missing baseline data and synthetic rows preclude a real recall estimate. Representative captures and a cost review remain required before adding any recurring source.

- [x] Preview and confirm a one-hop citation watch with a per-run cap, direction, provenance and budget. Suppress cycles and replays at Watchlist scope. Test the comparison against a frozen simulated corpus. Test ranked caps, updated dates, pagination, overlap, cancellation and quota exhaustion. Leave existing OpenAlex and arXiv schedules alone.
- [x] Keep passage inspection and monitoring independently switchable.
- [ ] At rollout, reassess provider terms, applicable plan limits and egress policy. Require A10 and demonstrable incremental coverage on representative captures before enabling any new recurring provider. A specialized protein lookup remains a separate low-priority proposal requiring a validated use case.

**A10 local verification · TASK-16938.** The citation tests cover confirmed creation, a multi-page silent baseline after reopening the database, overlap, alias cycles, changing evidence, partial responses, rate limits and replay. A request reservation survives an interrupted worker and a purge invalidates old confirmations. The [runbook](../../Runbooks/research_radar.md#citation-watches) covers operator checks. All 93 Radar UI tests passed. All five Chromium scenarios passed in each account mode with the rehearsal principals, a simulated OpenAlex response and an inert schedule attachment. Real provider traffic, production authentication and timed dispatch remain pilot checks.

**5D · RR-08 · Relevance in Updates** · TASK-16939 · Implemented locally, pilot pending

**ADR check.** ADR required: yes. Proposed [ADR-347](../../ADR/347-research-radar-ranking.md) defines durable feedback scope, erasure, local computation and the precision gate. Reuse ADRs 343–345 for membership, frozen results and private Workspace access.

1. [x] Review Phase 5C. Reproduce the duplicate alert on contradictory citation identifiers and keep the candidate visible only for review.
2. [x] Save explicit relevant or irrelevant judgments by owner and Watchlist member. Verify revision, clear, reset, cross-owner denial, shared works and purge.
3. [x] Compare precision at ten on the newest 20 judged papers using 5–30 older training judgments of both classes. Score up to 50 recent unjudged titles and optionally 10 private Workspace source titles. Test novelty, ties, cold start, regression, outages and revocation.
4. [x] Offer a separate opt-in relevance view in Updates, show the reasons and evaluation, and preserve date pagination and frozen selections. Test UI, API and rollback. Keep the pilot gate closed until real measurements are available.

**A11 local verification · TASK-16939.** The controlled fixture moves precision at ten from 0 to 1. Reversing only held-out labels moves it from 1 to 0 and suppresses ranking. These synthetic cases test the decision rule. They provide no estimate of live relevance. The 114 backend and 114 UI cases include SQLite and PostgreSQL membership isolation, rechecks after revocation, cold start, stable ordering and reset. Six Chromium scenarios passed in each account mode with rehearsal principals and mocked upstreams. The browser ranking case covered the insufficient-data path. The successful ordering was verified separately in mounted API and component tests.

**Rollout pending.** Complete the [ranking pilot](../../Design/Research_Radar_Ranking_Pilot.md) before expanding beyond opt-in evaluation. Keep the server switch off by default. Review model policy, costs, sampling bias and both date and relevance precision.

**5E · RR-08 · Journal coverage** · TASK-16940 · Offline measurement complete, DOAJ gated

**ADR check.** ADR required: no. Reuse [ADR-343](../../ADR/343-research-radar-monitoring-and-identity.md) for identities and [ADR-347](../../ADR/347-research-radar-ranking.md) for access checks. [Local measurement](../../Design/Research_Radar_Journal_Coverage.md) adds no runtime provider, persistence or outbound policy.

1. [x] Review 5D. Reproduce revocation during an embedding outage and require the same final checks on success and failure.
2. [x] Compare known journal works against matching OpenAlex and arXiv searches. Separate collection losses and provider misses. Measure DOAJ overlap and gain where captures exist.
3. [x] Verify identifiers, page completeness, rate limits, budget and pilot requirements in `T/Research/test_radar_doaj.py`. Record the evidence and release decision.
4. [ ] Conditional on representative incremental coverage within budget, review provider terms and egress, implement the Discovery catalog entry, registry and adapters behind a disabled switch, then test rollback before enabling.

**Local verification · TASK-16940.** The [journal comparison](../../Runbooks/research_radar_coverage.md#journal-coverage-and-doaj) separates upstream misses from failed collection. The simulated November example has one captured day per source, two baseline hits, one collection loss, one overlapping and one additional DOAJ work among four references. It correctly blocks review. The 246 focused tests include complete synthetic daily captures, omitted days, failed pages, 429s, conflicting identifiers, cost boundaries and access revocation during ranking failure. No live provider request was made by the evaluator.

**Decision.** The repository contains no matched journal pilot with an agreed budget. Leave DOAJ unregistered. Collect representative evidence under the PRD measurement protocol before revisiting step 4. The [design](../../Design/Research_Radar_Journal_Coverage.md) records the decision and rollback.

**5F · RR-09 · Publication trends** · TASK-16941 · Implemented locally, pilot pending

**ADR check.** ADR required: yes. Proposed [ADR-348](../../ADR/348-research-radar-publication-trends.md) defines the comparison population, publication clock and evidence required to show changes. Keep [ADR-346](../../ADR/346-research-radar-citation-watches.md) for recurring citation watches.

1. [x] Review 5E. Reproduce and block an unverified alias bridging a baseline and candidate hit.
2. [x] Test equal UTC windows, deduplication, sample size, incomplete providers, historical backfill and ingestion-time invariance. Implement bounded reads, the comparison and the disabled-by-default API.
3. [x] Add Reports controls, coverage warnings and contributing papers. Test opt-in, switching accounts and incomplete data.
4. [x] Verify backend, UI, citation safety, generated contracts, release gate and rollback.

**Implementation · TASK-16941.** Reports compares a selected active topic with distinct current-revision topic works in its Watchlist. The [API contract](../../API-related/Watchlists_API.md#publication-trends) documents the 7- and 30-day UTC periods, membership deduplication, contributor pages and coverage checks. Five works in each period is a provisional minimum. Every provider must have complete non-baseline windows. Historical issues entirely outside both periods cannot suppress a comparison. Unknown dates and conflicts affecting either period withhold change.

**Local verification · TASK-16941.** All 115 focused backend cases passed, including both Watchlists storage backends, the journal review regression, a 10,000-paper historical import, date-order invariance and the existing one-hop citation safeguards. All 236 UI cases passed. The new Chromium Reports scenario passed with both single-user and multi-user rehearsal accounts. Keyboard interaction opened the saved observation for an incomplete comparison and triggered no write. The fixture uses temporary principals and simulated provider data. No live pilot or production authentication was tested.

**Release pending.** Keep `RESEARCH_RADAR_TRENDS_ENABLED` off by default. Validate costs, date semantics, confirmed coverage and the sample threshold under the [pilot protocol](../../Runbooks/research_radar.md#publication-trends). Retain the existing RR-13 cap of one incoming OpenAlex hop with confirmed seed evidence, per-run work and request limits, and cycle suppression. Citation monitors are outside the trend population.

**5G · RR-10 · Cited review changes** · TASK-16942 · Prototype verified locally, release gated

**ADR check.** ADR required: no. [ADR-145](../../ADR/145-research-workspace-calm-ia-evidence-integrity-and-server-first-persistence.md), [ADR-165](../../ADR/165-studio-artifact-history.md) and [ADR-166](../../ADR/166-studio-text-history.md) retain the existing Studio authority and saved version rules. [This prototype](../../Design/Research_Radar_Review_Changes.md) creates no new storage, route, provider or publication decision.

1. [x] Check the evidence roadmap and review Phase 5F. Test that each trend contributor title matches its retained observation when another Watchlist saw an earlier title.
2. [x] Prototype a comparison for a selected, saved report with a pinned passage and two reviewed sources. Test exact spans, citations and private workspace boundaries.
3. [x] Recheck the review, source versions and approvals on explicit acceptance. Test invalidation, cancellation, late responses and no saved edits.
4. [x] Exercise the synthetic prototype and document verification, removal and production dependencies. Keep production Studio disconnected.

**Verification.** The [offline example](../../Design/Research_Radar_Review_Changes.md#try-the-offline-example) showed the full revised draft in memory at 390 and 1080 pixels in Chromium. A changed source withdrew the draft and both passages. Reload cleared the draft. No network requests occurred. The 38 prototype cases passed alongside the Studio regression suites. Release still requires server authorization of both reviewed sources and the selected report version.

**Subsequent work · RR-08 through RR-10**

Use the PRD's 30-day measurement protocol before prioritizing these independent tasks. Evaluate provider ranking signals only on held-out judgments. Keep chronological Watchlists available.

- [x] **5D · RR-08.** Add opt-in ranking in `API/core/Watchlists/academic_ranking.py` with explicit feedback in Updates. Reuse the existing embedding service within permission scope. Start with chronological baseline and transparent reasons. Test held-out relevance, cold start, feedback reset and owner isolation in `T/Watchlists/test_radar_ranking.py`. Retain date sorting and disable ranking if precision regresses or judged samples are insufficient.
- [x] **5E · RR-08 · Offline evaluation implemented.** Measure known journal misses using matched captures. Real pilot and provider decision remain gated as described above. If justified, add DOAJ via the approved Discovery catalog, route registry and adapters. Test identifiers, rate limits, pagination and overlap in `T/Research/test_radar_doaj.py`. Enable only after demonstrating incremental coverage under budget.
- [x] **5F · RR-09.** Add `API/core/Watchlists/academic_trends.py` and a Reports view. Test equal publication periods, zero baselines, small samples, missing providers and a large historical backfill in `T/Watchlists/test_radar_trends.py`. Require a stable trend under ingestion-time changes. For citation follows, cap depth and work count, record the edge source and test cycles before enabling.
- [x] **5G · RR-10.** Recheck the evidence and briefs roadmap (TASK-16534, separate planning branch) before work. Prototype cited change suggestions in `RW/StudioPane/ReviewChanges.tsx`. In `RW/__tests__/ReviewChanges.test.tsx` prove that stale evidence invalidates a suggestion and accepting creates only an in-memory draft. Defer release until reviewed evidence is available.

**Success criteria and tests:** Each follow-on has a comparison against the Stage 4 baseline, a named rollback switch and its own approved release decision. No follow-on blocks Stage 4.

### Release review · TASK-16943

**ADR check.** ADR required: no. The private Studio prototype continues to follow [ADR-145](../../ADR/145-research-workspace-calm-ia-evidence-integrity-and-server-first-persistence.md) and ADRs 165–166. Offline counts implement the PRD measurement protocol without adding telemetry, a service, persistence or a new promotion rule. ADRs 343–348 remain proposed.

1. [x] Verify that a proposal belongs to the same runtime account as the selected report, even with matching identifiers. Test withdrawal during recheck and keyboard focus after acceptance.
2. [x] Calculate the four PRD pilot targets locally from anonymous counts. Distinguish missing evidence, failed thresholds and release incidents. Test exact boundaries, small days, malformed input and zero denominators.
3. [x] Rehearse local API, storage and browser paths. Record missing deployment, accessibility and pilot evidence by release scope.

**Backend rehearsal.** 481 distinct tests passed across runs. The initial 460-test command reported one failure in the exploration file and timed out during temporary PostgreSQL database teardown in the Workspace file, before the failure summary. Count 340 passes from the other completed files. The entire exploration file passed separately with the original seed. A 124-test batch then passed including exploration, remaining provider and Watchlist files and the 21 new pilot tests. A fresh 17-test Workspace and trends API batch passed on SQLite and PostgreSQL. The original exploration failure remains unexplained. Repeat the full command on the integrated candidate.

**Local evidence.** The revised prototype at `a0b4b346e7c` rejects account collisions and ambiguous identifiers. A local Chromium check exercised focus, full-draft display, invalidation and reload at 390 and 1080 pixels with no network requests. The two-account and single-user fixtures each passed seven workflows after precompiling Watchlists. The final UI run passed 160 tests across nine suites after stabilizing the capability and archive waits. These fixtures substitute upstreams and principals. They cannot certify a real deployment, screen reader or restart.

**Decision order.** First complete the daily reading release. Keep its optional features independently disabled. Then use the [aggregate pilot procedure](../../Runbooks/research_radar.md#measure-pilot-usefulness) and the specialized evaluations below to decide each expansion. A passing local fixture cannot grant provider rights, establish operational reliability or replace manual review.

| Scope | Remaining work and evidence | Decision |
| --- | --- | --- |
| 1–4 · A1–A7 | Release operator and accessibility reviewer complete the [candidate record](../../Runbooks/research_radar.md#first-release-decision-record) in both real auth modes. Include staged upgrades, role revocation, crash recovery, keyboard and screen reader, then two scheduled slots and a real restart with a consenting pilot owner. Reconcile counts and receipts. | Hold shared rollout. |
| 5A and 5B · A8–A9 | Check live and frozen authorization and local passage revocation on the candidate. Review terms, rights to display excerpts, retention, egress, redaction and costs separately for each external action. Measure yield by direction and verified passage yield. | Preserve local inspection with Radar. Keep both Firecrawl switches off. |
| 5C · A10 | Confirm OpenAlex terms and budget across all producers and workers. Rehearse one-hop replay, incomplete pages, restart and rollback. Evaluate any new recurring provider on matched [representative captures](../../Runbooks/research_radar_coverage.md), including biomedical preprints. | Keep citation watches opt-in and off by default. No recurring Firecrawl search. |
| 5D · A11 | Run the [paired ranking pilot](../../Design/Research_Radar_Ranking_Pilot.md) with a fixed local model, cost limit and independent held-out labels. Compare with date order and record regressions and missing labels by discipline. | Date order remains the default. |
| 5E | Obtain real dated journal misses, complete baseline captures, incremental DOAJ coverage and an agreed budget. Review terms and implement the conditional adapter only on sufficient evidence. | No DOAJ adapter. The replay reported simulated and incomplete captures for all three providers. |
| 5F | Check independent counts and provider coverage in two disciplines over 30 days, including backfill, suppression, latency and indexing lag. [Trend protocol](../../Runbooks/research_radar.md#publication-trends). | Keep trends off pending review. |
| 5G | Integrate reviewed, owner-authorized comparisons for native reports. Revalidate the report and both sources together and test access loss, deletion, restore, concurrent edits and replay. [Release boundary](../../Design/Research_Radar_Review_Changes.md#release-gate). | Keep the example offline. Acceptance only creates an in-memory draft. No production writer. |

**Integration check.** Before landing, rerun the ID check against current dev and open PRs. At review, other open branches also used TASK-16928–16930, 16933 and 16935–16937 and proposed ADR numbers 345–348. Resolve actual collisions in merge order using backlog-py for task edits. Reconcile proposed ADR filenames, index and links with their owners. Review proposed ADRs 343–348 before adoption. The branch was tested independently of newer dev changes.

### Local deployment and paused pilot · TASK-16944

**ADR check.** ADR required: no. Apply proposed ADRs [343](../../ADR/343-research-radar-monitoring-and-identity.md), [344](../../ADR/344-research-radar-daily-selection.md) and [345](../../ADR/345-research-radar-workspace-handoff.md) and the existing AuthNZ, Watchlists and pilot measurement contracts. No new production route, permission, persistence or scheduler.

1. [x] Launch an isolated local candidate with temporary catalogs and credentials. Test denial without authentication, owner isolation, evidence and retry through HTTP. Exclude live providers and model calls.
2. [x] Exercise process restart, access changes and disabled behavior. Record actual results, simulated inputs and remaining release gates.
3. [x] Prepare a private, paused 30-day pilot with no start date or schedules. Test missing inputs, measurement continuity and safe reruns. Record the handoff for consent and scope approval.

**Local result.** The [deployment record](../../Runbooks/research_radar_rehearsal_2026-12-21.md) covers real JWT and API key login paths, a committed handoff followed by a process crash and restart, role removal, source readiness and rollback. SQLite and synthetic evidence were used. Full indexing, real scheduled slots, accessibility acceptance and operational rollout remain open. The [pilot worksheet](../../Runbooks/research_radar.md#measure-pilot-usefulness) is paused pending consent, scope and launch approval.

### Release gate verification · TASK-16945

ADR assessment — no new decision. ADRs 021, 343, 344 and 345 govern the existing storage, worker and monitoring boundaries.

- [x] Upgrade a catalog produced by the pre-Radar revision and interrupt a provider page in a temporary worker. Check replay and receipts against known records.
- [x] Verify Workspace retrieval independently of status flags and distinguish local evidence from deployment and accessibility sign-off.
- [x] Test the managed pilot report against unapproved or incomplete evidence, verify the private worksheet remains unchanged and record remaining gates.

The [follow-up record](../../Runbooks/research_radar_rehearsal_2026-12-21.md#follow-up-verification--task-16945) covers cold restore, schedule edits, mid-page termination, rate limits, persisted retrieval, an interrupted handoff and loopback SMTP reconciliation. Shared rollout and the 30-day pilot remain on hold. The [worksheet procedure](../../Runbooks/research_radar.md#reconcile-a-completed-worksheet) distinguishes measured totals checked against enrollment and daily records from standalone analysis.

### Integrated candidate checks · TASK-16946

ADR required — no. [ADR-095](../../ADR/095-coordinated-chroma-sdk-storage-lifetimes.md) governs Chroma lifetimes. The existing Radar ADRs 343–345 govern monitoring, delivery and handoff. These checks preserve storage and worker ownership.

- [x] Reproduce late finalization with cleared globals, preserve ordinary close and test persistent reopen and clean process exit.
- [x] Review worksheet validation against the pilot protocol. Test inconsistent days in temporary folders and verify the paused worksheet remains untouched.
- [x] Exercise the scheduler-to-collection path and browser keyboard flow with isolated fixtures. Prepare integrated deployment and manual assistive technology checks with explicit evidence and stop conditions.

Use the [candidate record](../../Runbooks/research_radar_candidate_checks.md) for the target rehearsal. The [local findings](../../Runbooks/research_radar_rehearsal_2026-12-21.md#shutdown-and-integrated-preflight-review--task-16946) cover finalization, duplicate dispatch, keyboard retry and worksheet gaps. Target sign-off, manual screen-reader review and pilot approval remain separate.

### TASK-16952 — Integrated worker and accessibility rehearsal

ADR required — no. ADRs 343–345 and 095 govern the deployment and existing storage boundaries. No new architectural rule.

- [x] Review ccce154610a and exercise real timer dispatch, worker consumption and persisted results in isolated local stores with synthetic transports.
- [x] Run the browser checks and inspect keyboard and VoiceOver behavior on temporary data. Record any gaps separately from automated results.
- [x] Verify cleanup, pilot integrity and the promotion decision in the [rehearsal log](../../Runbooks/research_radar_rehearsal_2026-12-21.md).

**Result — hold.** One real scheduled slot per authentication mode succeeded. Both keyboard fixtures passed. VoiceOver speech and the native focus sequence after evidence expansion still require independent review. The four pilot checksums were unchanged.

### TASK-16953 — Recovery, delivery and access checks

ADR required — no. The work tests existing worker ownership, delivery and private observation access under proposed [ADR-343](../../ADR/343-research-radar-monitoring-and-identity.md), [ADR-344](../../ADR/344-research-radar-daily-selection.md) and [ADR-345](../../ADR/345-research-radar-workspace-handoff.md).

- [x] Check worker capacity when only Radar is scheduled. Test a missed occurrence across restart, independent local delivery and rollback to RSS.
- [x] Reproduce stale evidence after access changes and verify feedback names, reopening and keyboard focus in the handoff dialog.
- [x] Reconcile [candidate evidence](../../Runbooks/research_radar_rehearsal_2026-12-21.md), clean up local resources and verify the paused pilot.

**Local checks complete. Release held.** Independent screen-reader review, elapsed-time evidence, target deployment checks and explicit authorization remain open. The pilot is paused.

### TASK-17012 — Delivery retry, audio recovery and dev integration

ADR required — no. The work corrects recovery inside the worker ownership and delivery boundaries of proposed ADRs 343 and 344.

- [x] Review 90d8faa7667. Keep a refused delivery pending for a later health sweep and restore a consumer for queued briefing audio.
- [x] Merge dev at the revision named in the [rehearsal log](../../Runbooks/research_radar_rehearsal_2026-12-21.md#review-and-dev-integration--task-17012), regenerate the API contract and repeat the release suites.
- [x] Recheck task and ADR numbers against dev and open PRs. Renumber at landing, once the merge order is known.

**Release held.** The gates listed under TASK-16953 remain open.

### TASK-17013 — Retry refused briefing audio

ADR required — no. This extends the TASK-17012 handoff retry to audio within the same boundaries.

- [x] Keep the handoff pending when audio is refused before submission, then queue the audio and its dependent delivery once from a later health sweep.
- [x] Leave uncertain submissions, missing configuration and provider errors to an explicit retry.

## Verification and rollback

Commands are for the implementation branch after each named test exists. Run from repository root with the project environment. Run each new test red before its implementation and green afterward. Use existing PostgreSQL fixtures, report unavailable backends and repeat on a provisioned runner before claiming parity.

```bash
source .venv/bin/activate

# Stage 1
python -m pytest -q tldw_Server_API/tests/Research/test_radar_*.py \
  tldw_Server_API/tests/Research/test_research_discovery_*.py \
  tldw_Server_API/tests/Research/test_arxiv*.py

# Stages 2–3
python -m pytest -q tldw_Server_API/tests/Watchlists/test_radar_*.py \
  tldw_Server_API/tests/Watchlists/test_watchlist_feed_auto_pause.py \
  tldw_Server_API/tests/Watchlists/test_watchlists_scheduler_handler.py \
  tldw_Server_API/tests/Watchlists/test_briefing_fulfillment.py \
  tldw_Server_API/tests/Watchlists/test_watchlist_reports_evidence.py

# Stage 4
python -m pytest -q tldw_Server_API/tests/MediaIngestion_NEW/unit/test_radar_handoff.py \
  tldw_Server_API/tests/MediaIngestion_NEW/unit/test_research_discovery_handoff.py \
  tldw_Server_API/tests/Watchlists/test_radar_handoff_api.py
(cd apps/packages/ui && bunx vitest run src/components/Option/Watchlists/__tests__/ResearchRadar \
  src/components/Option/ResearchWorkspace/__tests__/ResearchWorkspace.adr145.test.tsx)
(cd apps/tldw-frontend && bunx playwright test e2e/workflows/research-radar.spec.ts \
  e2e/workflows/watchlists-demo-readiness.spec.ts)

# Stage 5A
python -m pytest -q tldw_Server_API/tests/Research/test_radar_{exploration,firecrawl}.py \
  tldw_Server_API/tests/Watchlists/test_radar_{exploration_api,api}.py
(cd apps/packages/ui && bunx vitest run src/components/Option/Watchlists/__tests__/ResearchRadarExploration.test.tsx)
# Stage 5B
python -m pytest -q tldw_Server_API/tests/Research/test_radar_{passages,firecrawl}.py \
  tldw_Server_API/tests/Watchlists/test_radar_{passages_api,api,handoff_api}.py \
  tldw_Server_API/tests/MediaIngestion_NEW/unit/test_radar_handoff.py
(cd apps/packages/ui && bunx vitest run src/components/Option/Watchlists/__tests__/ResearchRadar)
# Stage 5C
python -m pytest -q tldw_Server_API/tests/Research/test_radar_{pages,coverage}.py \
  tldw_Server_API/tests/Watchlists/test_radar_{citations,api,store,runs,scheduler,health,briefing,delivery}.py
python -m Helper_Scripts.research_radar_coverage tldw_Server_API/tests/Research/fixtures/radar_coverage_simulated.json.example
(cd apps/packages/ui && bunx vitest run src/components/Option/Watchlists/__tests__/ResearchRadarCitations.test.tsx)
# Stage 5D
python -m pytest -q tldw_Server_API/tests/Watchlists/test_radar_{ranking,ranking_api,api,citations,store,runs,briefing}.py
(cd apps/packages/ui && bunx vitest run src/components/Option/Watchlists/__tests__/ResearchRadar)
# Stage 5E
python -m pytest -q tldw_Server_API/tests/Research/test_radar_*.py tldw_Server_API/tests/Watchlists/test_radar_{ranking,ranking_api,api}.py
python -m Helper_Scripts.research_radar_journal_coverage tldw_Server_API/tests/Research/fixtures/radar_journals_simulated.json.example
# Stage 5F
python -m pytest -q tldw_Server_API/tests/Research/test_radar_{coverage,doaj}.py \
  tldw_Server_API/tests/Watchlists/test_radar_{trends,trends_api,api,citations}.py
(cd apps/packages/ui && bunx vitest run src/components/Option/Watchlists/__tests__/ResearchRadar src/components/Option/Watchlists/OutputsTab/__tests__)
# Stage 5G
(cd apps/packages/ui && bunx vitest run src/components/Option/ResearchWorkspace/__tests__/ReviewChanges.test.tsx)
bun apps/tldw-frontend/scripts/preview-radar-review.mjs > /tmp/radar-review.html
python -m pytest -q tldw_Server_API/tests/Research/test_radar_pilot.py
python -m Helper_Scripts.research_radar_pilot tldw_Server_API/tests/Research/fixtures/radar_pilot_simulated.json.example
# Rehearse both account modes using Docs/Runbooks/research_radar.md.
git diff --check
```

Run repository lint, formatting, type checks, OpenAPI generation and route-policy tests on the changed scope. Run `python -m bandit -r` on touched Python paths in the activated environment and resolve new findings. Require zero failing release fixtures, no cross-owner leaks and no missing evidence locators on displayed extractions. Record counts for duplicate alerts, missed slots, queued age, denied handoffs and cost. Keep sensitive content out of diagnostics.

**Trends rollback.** Unset `RESEARCH_RADAR_TRENDS_ENABLED` and restart API readers. Verify the report disappears, its route returns 404, and existing Watchlists and saved reports still work. See [the runbook](../../Runbooks/research_radar.md#publication-trends).

**Ranking rollback.** Keep Updates in date order. Unset `RESEARCH_RADAR_RANKING_ENABLED` and restart the API fleet. Verify new votes and ranking are disabled while feedback erasure still works. Keep saved briefings and date cursors intact.

**Citation rollback.** Pause the citation monitors, drain checks, unset `RESEARCH_RADAR_CITATIONS_ENABLED` and restart the fleet. Preserve checkpoints and the purge fence. Verify ordinary topic schedules and inspection separately.

**Passage rollback.** Disable `RESEARCH_RADAR_FIRECRAWL_PASSAGES_ENABLED` on all API instances and restart. Local quote rechecks remain available. Never substitute an external passage for an unavailable local locator.

**Exploration rollback.** Disable `RESEARCH_RADAR_FIRECRAWL_ENABLED` across API instances, restart and verify the action is gone. The evidence link and daily schedule remain available.

**Full rollback.** Stop new monitor admissions and academic dispatch, fence in-flight jobs and preserve progress and delivery receipts. Leave feed scheduling and already authorized Media usable. Disable model extraction alone if evidence validation fails. For uncertain sends, reconcile external receipts before any explicit resend. Retain additive tables and compatible readers. Detach academic schedules before deploying an older binary that cannot recognize the scope. Restore a known-good build, replay from durable checkpoints with notifications suppressed and reconcile before resuming.
