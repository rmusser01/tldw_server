# ADR-355: Research Radar citation watches

**Status:** Accepted
**Date:** 2026-12-20
**Backfilled from:** Not backfilled
**Decision owner:** Watchlists and Research maintainers
**Related task:** TASK-17022
**Related spec/plan:** [RR-13](../Product/Research_Radar_PRD.md#rr-13--watch-citations-and-evaluate-coverage-5c), [Stage 5C](../superpowers/plans/2026-12-20-research-radar.md#stage-5--explore-verify-and-watch)

## Decision

Bind an explicitly confirmed, one-hop incoming citation watch to a retained OpenAlex observation and its original Watchlist, using the existing owner-scoped Radar job, progress and daily selection ledgers.

## Context

[ADR-352](352-research-radar-monitoring-and-identity.md) covers counted provider windows and [ADR-353](353-research-radar-daily-selection.md) reserves new works once per Watchlist. A citation follow additionally needs a specific reference edge, a living seed permission and a clear stop condition. An interactive ranked list can change without a new publication. It cannot prove the end of a publication window.

## Alternatives considered

| Option | Why rejected |
| --- | --- |
| Poll a ranked related-paper list | Missing lower ranks would appear to be complete coverage. |
| Recursively watch each hit | Cycles, request growth and unapproved new schedules. |
| Start a second scheduler | Loses shared occurrence, cancellation and alert fences. |

## Consequences

- Keep citation watches off by default, although Radar itself is on. Apply [ADR-018](018-resource-governance-endpoint-policy-and-route-map.md) at ingress and [ADR-026](026-security-outbound-egress-and-ssrf-policy.md) through Discovery. A server-resolved OpenAlex work ID is the only eligible target for this first implementation. A DOI alone does not authorize a guessed relationship.
- Seal the exact seed, owner, schedule, one-page budget and baseline during preview. Confirmation creates a separate monitor. Editing an ordinary topic cannot create a follow. Keep the seed and budget immutable. Pause, archive and purge remain available.
- Reserve the one request under the run fence before dispatch. An uncertain outcome leaves the window incomplete for the next occurrence. A purge rotates one random value per owner, invalidating outstanding citation proofs without storing a history of purged papers. A reader with another preview open must sample again.
- Check the retained pair before I/O and inside the same owner write fence as page acceptance. Reject removed evidence. A watch never creates a link to its own seed. Removing the last independent source disables future collection. Deleting the follow uses the existing archive and purge path.
- Use the [OpenAlex reference filter](https://help.openalex.org/api/filtering/) and validate the incoming edge. Page by publication date with the existing overlap. The first window is silent. Preserve partial progress and only advance the complete watermark at the verified end. Late edges outside the overlap can be missed.
- No new provider credentials or external text retention. The [Firecrawl ranked search](https://docs.firecrawl.dev/api-reference/endpoint/research-search-papers) comparison runs offline from captured results. It is independent of explorer and passage switches.

## Follow-up

Validate fleet support before enabling, measure incremental known-work recall on representative captures and review provider costs before considering another recurring source.
