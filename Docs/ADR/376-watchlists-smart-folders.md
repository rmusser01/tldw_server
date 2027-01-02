# ADR-376: Watchlists Smart Folders and shared reading

**Status:** Proposed
**Date:** 2026-12-31
**Backfilled from:** [Smart Folders design](../superpowers/specs/2026-12-30-watchlists-smart-folders-design.md)
**Decision owner:** Watchlists maintainers, pending review
**Related task:** TASK-18748
**Related spec/plan:** [Implementation plan](../superpowers/plans/2026-12-30-watchlists-smart-folders.md)

## Decision

Store folder membership against stable owner-scoped article occurrences, share read decisions by default through verified links, and require separate permission for remote inference and automatic filing.

## Context

A feed entry can match multiple topics. Readers expect their action to follow the entry into the source. Review for a report has a different meaning. Separate Watchlists and Collections stores can fail independently. Numeric identifiers can be reused and URLs can point to several unrelated entries.

## Alternatives considered

| Option | Why rejected |
| --- | --- |
| Extend Saved Views with side effects | A saved query should remain safe to inspect. Matching, backfills and explicit filing need a versioned lifecycle. |
| Copy articles into each folder | A copied read flag drifts from its source and makes removal ambiguous. |
| Fan out by normalized URL | Shared URLs cannot prove ownership or which delivery created an article. |
| Allow any configured embedding service | Server configuration alone does not authorize disclosure of topic or historical article text. |

## Consequences

A shared selection freezes the affected copies and versions before confirmation. Where both stores share a transaction, they commit together. Otherwise the origin journals the decision and retries a single hop to still-authorized targets. The preview deadline limits new confirmations. It does not cancel confirmed work. Later read choices take precedence. Review remains independent.

Independent queues and automatic filing are opt-in. Local processing is preferred. A named remote provider requires explicit consent before preview or processing. Matching work uses bounded jobs. Operators must monitor pending handoffs and backfills. Ambiguous historical links require reconciliation and legacy Updates remain available for inspection.

## Follow-up

Follow the [rollout and recovery runbook](../Runbooks/watchlists_smart_folders.md) before enabling the owner allowlist.
