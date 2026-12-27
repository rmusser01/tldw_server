# Research Radar product requirements

Draft for review · 20 December 2026 · TASK-17015 · [Phased implementation plan](../superpowers/plans/2026-12-20-research-radar.md)

## Release decision

**First release — daily academic Watchlists with evidence-linked paper cards and Research Workspace handoff.** A researcher can leave the application closed, come back after several days, see what appeared and what was missed, inspect the evidence, and bring selected papers into a private workspace. The first release requires all three parts. Ranking and trends can ship independently later.

The primary user is a researcher tracking a question over weeks. A librarian also needs to audit provider coverage and distinguish a quiet day from a failed search. Today either can follow arXiv feeds or run an interactive academic search. They must reconcile results, decide which findings are traceable and carry selections between tools. The [research radar case study](https://wshuyi.medium.com/how-to-build-a-research-radar-that-watches-the-literature-for-you-every-day-without-writing-a-line-5228192e9bd5) illustrates two risks the product must expose early — missed runs and an invisible analysis backlog.

## A morning with Radar

1. In **Research Workspace → Add Source → Discover Papers**, search for “deficit irrigation maize yield”. Choose **Watch this search**. The same editor opens from **Watchlists → Setup & Health → Monitors**.
2. Preview the search, check a known paper, review provider limitations and choose a daily local time. The preview explains which query leaves the server, whether model processing is enabled, and how many historical results will be saved. Save only after confirmation.
3. Tomorrow's **Briefing** says “6 new papers · 2 cards pending · 1 provider delayed”. **Updates** lists all six, including items omitted from the short briefing. The run links to its coverage details.
4. Open a card, check a finding against the highlighted abstract passage, then choose **Add to Research Workspace**. Confirm the destination and eligible full-text retrieval. A failure leaves the paper in Updates with a reason and a retry action.

Example for a synthetic paper, with the numbers chosen for testing only

> **Irrigation timing in maize** · Abstract only · Matched “deficit irrigation”
> **Finding** — The study reports lower water use in the treatment group.
> **Evidence** — “The treatment group used 12% less water than the control group.” [View abstract, sentence 3]
> **Yield effect** — Unknown. The abstract gives no yield comparison.
> **Suggested question** — Does this result hold in drought years? (AI suggestion)

## Existing boundaries and alternatives

Baseline [dev at 83b1c595280](https://github.com/rmusser01/tldw_server/tree/83b1c595280), reviewed alongside the local checkout. The following are current capabilities and limits. All requirements below are proposed.

| Existing component | Reuse | Gap to close |
|---|---|---|
| [Watchlists](../Architecture/watchlists.md) | Schedules, run history, feed health, item triage, alerts, evidence snapshots, written and audio briefings | Source types are RSS, site and feature-gated forum. Feed keys are source-specific. |
| [Research Discovery](../../tldw_Server_API/app/core/Research/discovery/service.py) | Catalog, bounded fan-out, status, merged provenance, open-access candidates | Interactive results are capped. Snapshots expire after 24 hours by default. Repeating page one misses papers. |
| [Identity](../../tldw_Server_API/app/core/Research/discovery/identity.py) and [Media handoff](../../tldw_Server_API/app/core/Ingestion_Media_Processing/research_discovery_handoff.py) | Identifier normalization, access checks and existing-media lookup | Result IDs include provider identity. A later selection must survive snapshot expiry. |
| [Studio literature products](https://github.com/rmusser01/tldw_server/blob/83b1c595280/apps/packages/ui/src/components/Option/ResearchWorkspace/StudioPane/literature-workproducts.ts) and [Deep Research](../../tldw_Server_API/app/core/Research/README.md) | Shared field meanings, grounded analysis and evidence review | Selected-source analysis is on demand. Daily collection needs bounded per-paper work. |

**Recommended approach.** Watchlists owns recurring monitoring and delivery. Research Discovery owns scholarly queries. Workspace owns downstream analysis. A feed-only implementation would ship sooner but lose identifier filters and coverage reporting. Scheduling a full Deep Research run per day would repeat synthesis and make cost and deduplication harder to control. Both remain useful for their original workflows.

## First-release requirements

### RR-01 · Save and control a search

- Support a free-text topic with optional exact author or journal filters where the provider supports stable IDs. Start with OpenAlex and arXiv topic monitoring. For OpenAlex resolve ORCID and ISSN to validated provider IDs with name and venue confirmation. Show unresolved and ambiguous matches. Offer arXiv category selection. Show incompatible providers before save and require explicit removal or filter changes. Never silently broaden a query.
- Preserve selected sources, filters, target Watchlist, local time, IANA time zone, budgets and optional default workspace. Show the next run, active revision and last successful check. Expose edit, pause, resume, check now and delete with owner authorization.
- Preview is bounded and may use the existing temporary discovery snapshot. It creates no subscription, permanent paper, model job, download or delivery. Confirmation is idempotent. A changed query starts a new collection window and preserves historical review decisions. Stale jobs cannot publish against the new revision.
- Proposed defaults are a seven-day initial window, daily at 07:30 local time, 200 distinct papers per run, 20 model cards per day and in-app delivery. Show effective operator limits before confirmation. The initial window populates Updates as history and sends no historical alert. Users can opt into existing email, Chatbook or audio settings.

### RR-02 · Collect incrementally and explain coverage

- Store progress separately by owner, monitor revision and provider. Fetch through bounded pages to a fixed end time. Resume unfinished pages, overlap completed windows to capture late indexing and explain the maximum lookback. Store publication, provider update, discovery, ingestion and analysis times separately where available.
- Commit paper observations and pending work before advancing progress. An interrupted page is safe to replay. A capped page leaves a visible continuation. A timed-out provider keeps its outstanding window even when another succeeds. Honor rate limits and retry instructions.
- Show per-provider window, last success, failure or delay reason, newly matched count, duplicates, remaining work and next retry. A complete empty search says “No new papers”. Partial coverage carries a warning on the run and briefing. No usable source is a failed check. Never infer a quiet day from missing data.
- Detect a missed expected occurrence from a check independent of the dispatch loop. Warn once per overdue occurrence after a configurable grace period (proposed 30 minutes), clear on recovery and offer bounded catch-up. A stopped host requires an external health check or detection on restart. Intentional pauses suppress overdue alerts.

### RR-03 · Retain one work and its history

- Maintain private, durable work identities per owner with normalized DOI, PMID, PMCID, arXiv and provider aliases. Keep every contributing provider, source URL where safe, identifiers, revision, match reason and timestamps. A provider priority change cannot create a second paper.
- Strong compatible identifiers can join records. Keep conflicting identifiers or title-only similarities separate for review. A verified preprint-to-publication link connects versions and preserves the original evidence. Updated metadata alone never resets read state. A substantive revision appears as an update with the previous version accessible.
- One new-work alert per owner, Watchlist and work, even across queries, retries or overlapping runs. Keep independent membership and triage in other Watchlists. Deleting a monitor stops scheduling and future sends, explains retained history and offers a separate history purge. Purge removes this monitor's associations and unreferenced Radar data after the existing recovery window. Explicit Media imports and independent workspace artifacts retain their own lifecycle.

### RR-04 · Produce inspectable cards

- Reconstruct valid, rights-permitted OpenAlex abstracts from the provider's indexed token positions. Disclose metadata-only coverage at preview and on affected records when evidence cannot be recovered. Never store an abstract when use is disallowed.
- Immediately show title, authors, venue, date, identifiers, provider attribution, reason matched and available evidence. Support **metadata only**, **abstract only** and **full text** labels based on the actual input. A missing abstract is a valid result. Never infer findings from a title.
- When model processing is enabled, extract research question, method, principal finding and limitations using existing Studio field meanings. Mark absent values unknown. Separate suggested follow-up questions from author claims. Save evidence version, excerpt and locator for each presented factual extraction, along with model and prompt revision. Verify each locator resolves against the exact source version and reject unsupported claims. A citation by itself cannot establish support.
- Preserve the metadata card on unavailable models, exhausted budgets, unsupported input, invalid output or verification failure. Distinguish pending, deferred, failed and ready, with counts, oldest pending age and retry. Daily limits apply across catch-up and manual retries. Backlog processing cannot block collection or trigger a second daily briefing.
- Never fetch full text automatically in the first release. Only explicitly acquired, accessible text may support a full-text card. Respect source rights and limit retained excerpts. Recheck access when opening evidence. A revoked or missing passage shows as unavailable and cannot silently bind to a new version.

### RR-05 · Deliver one useful briefing

- Produce one scheduled briefing per owner, monitor and intended daily occurrence. Freeze the slot before dispatch, reuse it across retries and make schedule changes effective at the next unsent slot. Use one occurrence on a repeated local hour and the first valid instant after a skipped hour. Manual checks and catch-up add to Updates without sending extra briefings.
- Reserve each new-work entry once at Watchlist scope. The first monitor to match owns that entry. Pool its unbriefed entries through the daily selection cutoff, including those recovered after an earlier partial check. A late entry goes into the next scheduled pool. Count omitted entries as covered by the frozen briefing and keep them accessible in Updates. On monitor removal retain outstanding entries in Updates and disclose cancellation of their delivery.
- Use existing **Briefing**, **Updates**, **Alerts**, **Reports** and **Setup & Health** surfaces. Group by work, show coverage and pending counts, and link each selected card to its source and matching monitor. Use publication time and a stable tie-breaker for the first release. Keep a dated “discovered today” label for late arrivals.
- Select from eligible new work, show omitted count and link to all results. Preserve the occurrence selection on retry. Reports keep the original evidence version. Delivery retries reuse the same occurrence and channel receipt. For ambiguous external sends show “delivery uncertain” and require an explicit resend decision.
- Alert on delayed or failed coverage even with zero matches. Keep delivery failure distinct from search failure. Retries of audio or delivery must not refetch papers.

### RR-06 · Bring selected work into Research Workspace

- Let the user confirm selected papers, authorized destination and download intent. Reuse existing Media where possible. Otherwise re-resolve access from durable identifiers and current policies, including after discovery snapshot expiry. Never reuse expired URLs or rely on a client-provided owner.
- Return per-paper outcomes for existing, added, processing, metadata only, restricted and failed. Leave unavailable papers in Updates. Do not represent metadata as an ingested PDF. Retry only failed selections. Repeating a successful selection creates no duplicate Media or workspace membership.
- Carry provenance and a link to the originating observation. Ready sources can use existing Studio and Deep Research actions. Never launch paid synthesis or change a saved review without confirmation.

### RR-07 · Privacy, accessibility and compatibility

Apply authenticated owner scoping to previews, jobs, progress, evidence, exports, handoff and notifications on both SQLite and PostgreSQL. Show external recipients of query terms and model inputs before enabling them. Keep credentials and private workspace contents out of query strings sent to providers, logs and metrics. Preserve approved provider, egress, quota and ingestion policies. Require keyboard access, accessible status text, localized strings and explicit loading, empty, partial, offline and retry states. Existing feeds, templates, saved views, clients and schedules must continue to work when Radar is disabled.

## Release acceptance

Use deterministic provider and model fixtures with a controllable clock. These cases block first release. They measure product behavior independently of live search quality.

| Case | Exercise | Pass condition |
|---|---|---|
| A1 · RR-01, 07 | Preview, reject an unsupported filter, confirm twice, change time zone, pause and resume | No pre-confirmation effects beyond preview. One active schedule, correct next local occurrence, no stale publication. |
| A2 · RR-02, 03 | Two providers return one shared DOI and one unique work each. Crash during pagination and replay in reverse order. | Three works, four provider observations for the fixture, three new-work entries after baseline, zero repeated entries. |
| A3 · RR-02, 05 | Stop dispatch for two days, restore it with one provider rate-limited, freeze the partial briefing, check manually and recover | One overdue or missed record per missed occurrence, one catch-up check for the whole gap, late matches in the next scheduled pool exactly once, no manual sends. Empty and all-failed checks remain distinct. |
| A4 · RR-04, 05 | Mix a valid abstract, title only, unsupported numeric claim, model outage and exhausted quota | Every match stays readable. Every displayed extraction resolves to supporting evidence. No invented values. Retry drains pending work without a duplicate briefing. |
| A5 · RR-03, 06, 07 | After 48 hours import a permitted paper twice plus a restricted paper. Switch accounts and repeat using the first owner's identifiers. | One Media item and one authorized attachment, explicit restriction, no cross-owner access or disclosure. |
| A6 · RR-03, 05, 07 | Deliver, retry, revise, delete and purge a monitor sharing a paper with another Watchlist | One confirmed send per occurrence and channel. Prior evidence stays versioned while retained. Other memberships, existing feeds and explicit imports survive. |
| A7 · RR-01–07 | Complete the morning workflow with keyboard only and a screen reader, including offline recovery | Named controls, announced statuses, preserved selection, an inspectable passage and a ready workspace source. |

## How we will assess usefulness

On 2026-12-22 the owner decided to ship Radar on by default. Nothing is searched until a user confirms a monitor, and paid or external extras stay off. The pilot below still measures usefulness and is paused. The independent accessibility review, two real daily slots, a 48-hour return and target-deployment checks have not been done.

Run a proposed 30-day opt-in pilot across at least two disciplines. Compare the same dated searches with manually curated in-scope papers, recording provider omissions separately from pipeline losses. Count distinct works, exclude initial history from alert metrics and report denominators, missing judgments, cost and processing age. Keep evaluation records local and owner-controlled.

| Proposed target | Measurement |
|---|---|
| At least 85% known-paper recall | In-scope reference works discovered within the agreed indexing window divided by all eligible reference works |
| At least 70% precision at ten | Mean researcher-marked relevance fraction in the first ten entries on days with ten judged entries. Report smaller days separately. |
| Under 1% repeated alerts | Unchanged work alerts after the first in the same Watchlist divided by delivered work alerts |
| Under 5% unsupported claims in manual audit | Double-review at least 100 sampled factual claims against their cited text, adjudicate disagreements and report sample size. Suppress confirmed unsupported claims and investigate each failure. |

These are pilot targets, not performance claims. Missing evidence links, cross-owner disclosure, lost committed work or repeated confirmed sends in the release fixtures block rollout regardless of pilot averages.

Use the [candidate decision record](../Runbooks/research_radar.md#first-release-decision-record) for deployment evidence and the [offline measurement procedure](../Runbooks/research_radar.md#measure-pilot-usefulness) for aggregate pilot counts. Neither simulated results nor a successful calculation authorize release.

## Phase 5 · Explore, verify, then watch

A reader checking the maize paper asks which studies measured yield under drought. From a card in Briefing or Updates, they choose **Explore papers**, enter “yield under drought”, and compare **Similar papers**, **Citing papers** and **References**. A separate action can later check a passage or start a watch. Opening a card never contacts an external provider.

### RR-11 · Explore from a paper (5A)

- Use the displayed match and observation, including frozen versions outside the live detail window. Resolve the identifier from retained evidence on the server. Show which seed and direction produced the results. “Citing papers” points to work citing the seed. “References” points to work the seed cites. Similarity carries no citation claim.
- Make [Firecrawl Research Index](https://docs.firecrawl.dev/features/research) an optional Discovery integration. Its [related-paper operation](https://docs.firecrawl.dev/api-reference/endpoint/research-related-papers) takes a seed and reader-entered intent. The existing Firecrawl web search integration remains independent. Explain the recipient and inputs before sending. Never send the saved query, abstract, private notes, account identifiers or Workspace text automatically.
- Limit each explicit request to one hop and at most 20 suggestions. Keep provider order, remove self-links and duplicates, and build publication links from supported external identifiers. Identify the provider, direction, partial results and missing identifiers. A citation is a navigation aid and by itself establishes no evidence for a finding.
- Show separate states for an unsupported seed, no results, incomplete coverage, rate limiting and temporary failure. Keep the original paper usable. Account changes, permission loss or a purged observation must prevent stale results from being displayed. No implicit import, model request, stored graph, Watchlist membership, alert, card revision or change to a saved review.

### RR-12 · Inspect a passage (5B)

Let the reader ask a question about a specific paper. Prefer authorized local Media. Offer [external passage lookup](https://docs.firecrawl.dev/api-reference/endpoint/research-paper) only with explicit disclosure and authorization. Identify the source, available version, excerpt, location and retrieval time. Mark unverifiable passages as leads. Require rights, a resolvable locator and version checks before using a passage as verified evidence. Distinguish a missing passage from a negative finding. Preserve the original abstract card.

### RR-13 · Watch citations and evaluate coverage (5C)

Offer a separately confirmed watch for new citing papers. Preview provider, seed, direction, depth, cost limits, baseline and expected coverage. Reuse existing scheduling, recovery, alert suppression and purge behavior. Evaluate [Firecrawl paper search](https://docs.firecrawl.dev/api-reference/endpoint/research-search-papers) against OpenAlex and arXiv on the same known works, including biomedical preprints. Its ranked results are bounded and creation or update dates can differ from publication. Keep incomplete windows visible and never advance a complete-coverage checkpoint on a capped response.

The first implementation uses OpenAlex. It checks at most one page of 1–50 works per occurrence, starts with a silent publication window and overlaps the last 14 days, but never dates before that first window. Recovery preserves an uncertain request as incomplete until a new occurrence. The [offline comparison](../Runbooks/research_radar_coverage.md) supports matching captured results. Its simulated fixture cannot establish real incremental coverage. Keep recurring Firecrawl searches disabled until that evidence is available.

### Relevance in Updates (5D)

The default view stays chronological. With the experiment enabled, a reader can ask for up to ten suggestions from the 50 most recently discovered unrated papers with registered identities. Show the contribution of each signal and the precision at ten of both orderings. Use titles from the reader’s selected private Research Workspace only on request. Store judgments at Watchlist scope. Do not infer feedback from opening, saving, dismissing or importing a paper.

### Acceptance and evaluation

| Gate | Observable result |
| --- | --- |
| A8 · Explore | A live and a frozen paper resolve their own seed. Three explicit requests return correctly labeled directions. Repeated IDs and the seed appear zero extra times. Opening or cancelling sends nothing. Foreign or unavailable evidence makes no provider call. A truncated or failed lookup cannot alter the daily selection. |
| A9 · Inspect | A question finds a passage with traceable provenance or reports unavailable evidence. Revoking access prevents reuse. A new version cannot silently replace a cited passage. |
| A10 · Watch | Baseline, overlap, a citation cycle, missing pages, rate limiting, restart and replay produce at most one alert per eligible work. Unresolved coverage stays incomplete. |
| A11 · Rank | Withhold the 20 most recently discovered judged papers from training. Require 5–30 earlier judgments and both labels in each set. Suppress the relevance view if samples are insufficient, precision at ten falls below date order or the model fails. Reject revoked access, stale inputs and unresolved identity conflicts. Reset removes the selected Watchlist’s judgments and preserves all other memberships and frozen briefings. |

Use the 30-day pilot to measure relevant unique discoveries per seed, precision at ten by direction, missing identifiers, verified passage yield, latency, request volume and cost. Track provider omissions separately from pipeline misses. Keep judgments local. Compare with the Phase 4 baseline before broader rollout.

### Later follow-ons

- **RR-08 · Relevance and provider coverage.** In Updates, allow the reader to rate papers as relevant or irrelevant, revise a single judgment or clear the Watchlist's feedback. Offer a separate, explicit relevance view with feedback similarity, novelty and optional private Research Workspace context. Keep date order, daily selection, alerts and exports independent. Evaluate provider scores as optional features only on held-out judgments. Add DOAJ only after demonstrating a journal coverage gap and testing provider limits. Expand other providers one at a time.
- **RR-09 · Trends and citations.** Compare equal publication windows using counts, relative changes, corpus share, minimum sample size and coverage warnings. Link to contributing papers. Suppress unsupported trend claims during backfills or coverage changes. Use RR-13 for recurring citation follows. Consider specialized protein lookup only after validating demand and evidence requirements.
- **RR-10 · Living reviews.** Surface potential changes to a selected review with both passages, cited sources and proposed revisions. Depend on reviewed evidence capabilities from [TASK-17960](Research_Workspace_Evidence_and_Interactive_Briefs_PRD.md). Require human approval. Exclude autonomous rewriting, publication, a separate graph store and claims of systematic-review completeness.

## ADR check

ADR required: no for this planning artifact. It records a proposal and changes no runtime policy. Follow [ADR-003](../ADR/003-jobs-vs-scheduler-default.md), [ADR-018](../ADR/018-resource-governance-endpoint-policy-and-route-map.md), [ADR-025](../ADR/025-llm-provider-adapter-routing-and-overrides.md), [ADR-026](../ADR/026-security-outbound-egress-and-ssrf-policy.md), [ADR-094](../ADR/094-jobs-resource-admission-and-domain-publication.md), [ADR-141 on dev](https://github.com/rmusser01/tldw_server/blob/83b1c595280/Docs/ADR/141-watchlists-cadence-ia-and-ecosystem-boundaries.md) and [ADR-145](../ADR/145-research-workspace-calm-ia-evidence-integrity-and-server-first-persistence.md).

The accepted [monitoring](../ADR/352-research-radar-monitoring-and-identity.md), [daily selection](../ADR/353-research-radar-daily-selection.md) and [handoff](../ADR/354-research-radar-workspace-handoff.md) decisions cover durable state. No new ADR is required for 5A under TASK-17054. It applies existing authorization and egress rules to a transient lookup. 5B follows existing Media authorization and keeps external passages transient. [ADR-355](../ADR/355-research-radar-citation-watches.md) is proposed for the new 5C scheduling, seed retention and replay rules. [ADR-356](../ADR/356-research-radar-ranking.md) defines local feedback and the ranking experiment.
