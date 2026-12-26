# ADR-353: Research Radar daily selection and evidence

**Status:** Accepted
**Date:** 2026-12-20
**Backfilled from:** not backfilled
**Decision owner:** Research Radar maintainers
**Related task:** TASK-17018
**Related spec/plan:** [Daily reading](../superpowers/plans/2026-12-20-research-radar.md#stage-3--daily-reading)

## Decision

Assign each eligible Watchlist membership to its first discovering monitor and freeze one owner-scoped selection per monitor and intended local day in the collection completion transaction.

## Context

[ADR-352](352-research-radar-monitoring-and-identity.md) keeps evidence and collection progress consistent. Two monitors can share a DOI. A manual check can discover a paper before the next scheduled run. Schedule edits change generation and retries can change run ID. Evidence and model availability can change after publication. These cases require a separate durable decision about what the reader saw.

## Alternatives considered

| Option | Why rejected |
| --- | --- |
| Select the last run's new matches | Loses manual and catch-up discoveries. |
| Key publication by run or generation | Can repeat a local day when a schedule is replaced. |
| Resolve the latest card on report open | Changes the evidence underlying a prior report. |
| Send at once, whatever the analysis status | Every scheduled briefing would report its analysis as pending. |

## Consequences

- Use the first-insert marker in the membership transaction to establish ownership. Preserve selected and omitted identities at cutoff. Failed checks leave the pool intact. Archive cancels outstanding delivery and purge removes the monitor's retained selections.
- Freeze the papers at cutoff and wait up to 30 minutes for their analysis, because analysis starts only after collection. Seal the snapshot once every selected card has finished or the wait ends. It never changes afterwards. A card over the daily budget does not delay the briefing.
- Pause analysis for 15, 30 and 60 minutes after consecutive model errors on a paper, and fail that paper on the fourth attempt. The pause holds the queue, so an outage cannot fail every waiting paper. Each attempt counts against the daily budget.
- Prefer an observation with an abstract over a newer one without, so that a second provider cannot hide a finished analysis.
- Preserve the resolved UTC instant, timezone, generation and original run. Recheck generation at dispatch. Recover unfinished publication from the frozen selection and reuse Watchlists channel receipts. An uncertain send requires explicit confirmation.
- Bind opt-in to the configured provider and model. Use Jobs admission under ADR-094, model routing under ADR-025 and egress rules under ADR-026. Keep evidence links version-specific. An updated live card cannot replace a frozen quotation.
- Set `RESEARCH_RADAR_ENABLED=0` during mixed-version deployment. Roll back by stopping Radar dispatch and retaining the additive tables. Existing feed run keys and evidence remain unchanged.

## Follow-up

Verify authorized Workspace handoff in Stage 4 before enabling the first release.
