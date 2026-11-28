# ADR-109: Watchlists runs can finish partial

**Status:** Proposed
**Date:** 2026-11-28
**Decision owner:** Repository maintainer
**Related task:** TASK-15695
**Related plan:** IMPLEMENTATION_PLAN_watchlists_ux_remediation.md

## Decision

A Watchlists run ends in one of four terminal states.

| Status | Meaning | Briefing |
| --- | --- | --- |
| `succeeded` | No source had a problem. | Yes |
| `partial` | At least one source had a problem and at least one was usable: it returned an item, or it was reached and had nothing new. | Yes, from what was collected |
| `failed` | Sources had problems and none was usable, or the run itself failed. | No |
| `cancelled` | The user stopped it. | No |

A source waiting to retry after errors is recorded as `error:backoff` and counts as a problem. A source waiting because its feed is unchanged, or because the server asked for a delay, stays `deferred` and does not.

`partial` is never presented as success. Clients show it as a warning, notify it as "Run finished with problems", and list every source's outcome from `stats.source_statuses`.

Status stays a free-form string in the API, so the schema does not change. Clients that only know `failed` and `succeeded` see an unknown terminal status.

## Context

Since 2026-10-19 any source problem made the whole run `failed` and skipped its briefing, so failed extraction could not pass as successful monitoring. With eight feeds and one dead URL, a daily briefing never arrived even though the other seven had new items. A monitor whose only feed was in error backoff reported `succeeded` and published an empty "ready" briefing.

## Alternatives considered

| Option | Reason |
| --- | --- |
| Report `succeeded` and keep `source_errors` in stats | Hides problems again, which the earlier rule was written to prevent. |
| Keep `failed` but still brief | A failed run with a ready briefing contradicts itself in every list and notification. |
| Let each monitor set a failure threshold | More configuration for a decision most users would not want to make. |

## Consequences

Users get a briefing whenever something was collected, and the run names the sources to fix. Alert rules of type `run_failed` match only `failed`. Historical `failed` runs are not rewritten.
