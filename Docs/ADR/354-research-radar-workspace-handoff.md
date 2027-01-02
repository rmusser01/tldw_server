# ADR-354: Confirmed Research Radar handoff to a private Workspace

**Status:** Accepted
**Date:** 2026-12-20
**Backfilled from:** not backfilled
**Decision owner:** Research Radar maintainers
**Related task:** TASK-17019
**Related spec/plan:** [Stage 4](../superpowers/plans/2026-12-20-research-radar.md#stage-4--workspace-handoff-and-first-release)

## Decision

Accept owner-scoped match and observation identifiers, a private destination and an explicit download choice. Coordinate Media creation and source attachment through independently recoverable receipts in the Watchlists catalog.

## Context

[ADR-352](352-research-radar-monitoring-and-identity.md) persists observations and [ADR-353](353-research-radar-daily-selection.md) pins a daily selection. A user can act on an older version after a Discovery preview expires. Access can change between confirmation and publication. Media, Watchlists and Workspace persistence have independent transactions. [ADR-145](145-research-workspace-calm-ia-evidence-integrity-and-server-first-persistence.md) governs connected source state.

## Alternatives considered

| Option | Why rejected |
| --- | --- |
| Replay a saved preview or accept a URL | Snapshots expire and provider policy can change. |
| Let the browser coordinate two writes | A lost response can repeat ingestion and lose the original evidence reference. |
| Hold one catalog transaction during download | Blocks other writers and cannot roll back a second database. |

## Consequences

- Validate the retained observation, membership, owner and current destination. Prefer readable Media matched by trusted identifiers. Only a confirmed download can refresh candidates through Discovery under ADR-026. Keep private search terms, workspace content and arbitrary URLs out of provider requests.
- Serialize active imports per owner and work under a bounded lease. Check the lease and retained observation before publication. Store the Media ID before attaching. Revalidate access and use authoritative membership on every retry. Recover missing receipts through existing Media identifiers and Workspace deduplication.
- A saved analysis or note does not end a match while the document text stays the same. Ignore the receipt of a deleted copy and ask for download consent again. Never restore a copy from Trash. Name a changed, deleted, trashed or duplicated copy and an expired lease only when the copy is the reader's own. Other refusals stay unexplained.
- Preserve input order and identify unsuccessful selections individually. Disclose readiness independently of import success. Cancel further handoff on purge without deleting independent Media or Workspace sources. No automatic download, model call or synthesis.
- Roll out the additive schema first. Keep Radar disabled until all participating processes support the scope. Use the [operator runbook](../Runbooks/research_radar.md) for rehearsal and rollback.
