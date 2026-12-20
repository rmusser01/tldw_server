# Measuring journal coverage in Research Radar

[RR-08](../Product/Research_Radar_PRD.md) · [Phase 5E](../superpowers/plans/2026-12-20-research-radar.md) · TASK-16940

## Decision and evidence

Keep DOAJ out of the production catalog. We found no matched journal captures or approved incremental budget in this worktree. The existing simulated preprint comparison cannot establish a journal gap. Real journal recall, incremental yield and service cost remain unknown.

ADR required: no. This local analysis reuses the identity rules of [ADR-343](../ADR/343-research-radar-monitoring-and-identity.md) and the frozen comparison approach of [ADR-346](../ADR/346-research-radar-citation-watches.md). It makes no requests and changes no durable state. The 5D fix preserves the access rules of [ADR-347](../ADR/347-research-radar-ranking.md).

The [offline runbook](../Runbooks/research_radar_coverage.md#journal-coverage-and-doaj) includes a reproducible simulated case. Two of four known works were present in the baseline. One of those two failed collection. An additional known DOI appeared twice in the candidate results. Counting it once moves observed recall from 2/4 to 3/4. All three searches cover just one observation day. The comparison flags the simulation and all three incomplete series. These numbers cannot support a deployment decision.

## Measurement design

1. Freeze the pilot dates, search definitions, common cutoff and manually curated in-scope journal works before comparing results. Count a work once even if its journal has two ISSNs or a preprint also appears. Include the full reference set in the denominator.
2. Measure the OpenAlex and arXiv union first. Known works missing from the union are possible provider gaps. Known works returned but absent from committed Radar memberships are pipeline losses. Investigate the latter separately. Allow a baseline-only report before undertaking any DOAJ evaluation.
3. For matching DOAJ captures require a confirmed DOI and journal ISSN. Compare known works against the union. Report overlap and absolute recall gain overall and by journal. Treat provisional differences from incomplete searches as inconclusive. Report observed request volume, processing age and cost.
4. Withhold a recommendation when evidence is simulated, the pilot lacks 30 days or two disciplines, the captures are incomplete, no additional known work is found or the agreed incremental budget is missing or exceeded. Even a suitable report requires human review of the underlying searches, judgments, limits and terms.

## Release and rollback

The analysis runs on a local file. Stop invoking it and remove the local bundle and report to discard it. It cannot change Discovery or a Watchlist. Before any future integration, verify the then-current provider contract, pagination and rate policies, and reassess [ADR-026](../ADR/026-security-outbound-egress-and-ssrf-policy.md). Require a separate approval for an off-by-default catalog, registry and adapter change, with a tested operator switch, counted requests and checkpoint recovery. Preserve the existing arXiv and OpenAlex schedules throughout.
