# ADR-356: Local relevance ranking in Research Radar Updates

**Status:** Accepted
**Date:** 2026-12-20
**Backfilled from:** Not backfilled
**Decision owner:** Watchlists and Research maintainers
**Related task:** TASK-17023
**Related spec/plan:** [RR-08](../Product/Research_Radar_PRD.md), [Stage 5D](../superpowers/plans/2026-12-20-research-radar.md)

## Decision

Keep one explicit relevance judgment per owner and Watchlist member and compute an optional, request-only ranking of unjudged papers using local title embeddings and a held-out precision check.

## Context

[ADR-352](352-research-radar-monitoring-and-identity.md) separates memberships for the same paper. [ADR-353](353-research-radar-daily-selection.md) protects frozen editions. Discovery, opens, triage and handoff do not imply an opinion. Workspace context requires current authorization under [ADR-354](354-research-radar-workspace-handoff.md). There are no representative pilot results to justify changing the default view.

## Alternatives considered

| Option | Why rejected |
| --- | --- |
| Rerank daily deliveries | Changes previously agreed selection semantics and makes comparisons harder. |
| Persist a user embedding profile | Carries judgments across Watchlists and complicates revocation and erasure. |
| Use provider rank or citation popularity | No measured relevance improvement on held-out judgments. |

## Consequences

- Off by default. Date order stays available with its original cursor. A reader can label, revise, clear or reset judgments. Purging the last membership removes its judgment. Store no feature vectors, ranking history or Workspace choices.
- Compare the same recent judged papers in date and relevance order at ten. Withhold their labels from scoring. Require older positive and negative examples. Fall back to date if data is sparse, precision drops, or embeddings fail.
- Use the existing local Hugging Face embedding runtime with shared caching disabled. Limit inputs to bounded titles. A private Research Workspace is optional. Leave out its copies of the papers being scored, because a copy would match its own paper. Recheck the owner, access, visibility and inputs before returning scores. Apply the existing [resource governance](018-resource-governance-endpoint-policy-and-route-map.md) controls.
- Return the top ten unjudged candidates and component scores. The evaluation is conditional on which papers the reader judged. It cannot estimate recall or replace the pilot.

## Follow-up

Run the 30-day, two-discipline pilot and review missing judgments, latency and model cost before wider deployment.
