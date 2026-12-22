# ADR-353: Research Radar daily selection and evidence

**Status:** Proposed
**Date:** 2026-12-20
**Backfilled from:** not backfilled
**Decision owner:** Research Radar maintainers, pending review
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

## Consequences

- Use the first-insert marker in the membership transaction to establish ownership. Preserve selected and omitted identities at cutoff. Failed checks leave the pool intact. Archive cancels outstanding delivery and purge removes the monitor's retained selections.
- Preserve the resolved UTC instant, timezone, generation and original run. Recheck generation at dispatch. Recover unfinished publication from the frozen selection and reuse Watchlists channel receipts. An uncertain send requires explicit confirmation.
- Bind opt-in to the configured provider and model. Use Jobs admission under ADR-094, model routing under ADR-025 and egress rules under ADR-026. Keep evidence links version-specific. An updated live card cannot replace a frozen quotation.
- Keep the capability disabled during mixed-version deployment. Roll back by stopping Radar dispatch and retaining the additive tables. Existing feed run keys and evidence remain unchanged.

## Follow-up

Verify authorized Workspace handoff in Stage 4 before enabling the first release.
