# ADR-335: Bound Watchlists interactive operation receipts and evaluation history

**Status:** Proposed
**Date:** 2026-12-19
**Backfilled from:** not backfilled
**Decision owner:** Watchlists maintainers (proposed in TASK-16896)
**Related task:** TASK-16896.3 and TASK-16896.4
**Related spec/plan:** [Phase two](../Design/2026-12-19-watchlists-phase-2.md)

## Decision

Keep two kinds of records in the owner’s Watchlists database. An interactive request can reserve one operation for 24 hours. An inbox can summarize the five most recent runs that evaluated rules or encountered an evaluation error.

## Context

A client can lose the response after a run starts or a retry sends a message. Disabling a button cannot resolve this after a reload. Scheduler admission (ADR-155 and ADR-322) only covers scheduled work. An empty inbox can mean no eligible checks, zero matches or active filters. The account and evidence boundaries in ADR-307 apply to both records.

## Alternatives considered

| Option | Why rejected |
| --- | --- |
| Deduplicate by monitor and time | Suppresses intentional runs and cannot distinguish different retry inputs. |
| Always repeat a timed-out action | A recipient can get a second message. |
| Infer matching from current inbox rows | Filters, duplicate suppression and snoozes change the numbers. |
| Persist every checked article | Copies sensitive content without answering an additional question for these totals. |

## Consequences

After authorization, four run and retry routes accept an optional `Idempotency-Key`. An atomic reservation scopes its digest to the target owner, tenant and actor. A separate digest binds the action, target ID and normalized inputs. Conflicts or pending work return 409. Completion stores identifiers and coarse states. Replays may show current resource state. Keys expire after 24 hours and the next keyed write by that owner prunes old receipts. An interrupted worker may leave an unresolved receipt until expiry. A new key or an unkeyed request starts a distinct operation. This does not guarantee exactly-once external delivery.

The client retains an unresolved key in this tab under the resolved account. Unavailable storage or identity limits recovery to the current page. Check the run and delivery status before repeating an uncertain operation from another tab.

History counts one check per eligible rule and article. A match can be a duplicate. Only newly created alerts contribute notification outcomes. A queued digest or local log gives no proof of receipt. History stores totals and the last evaluation time, omits article text and recipient details, and excludes cancelled runs. A failed diagnostic write does not fail collection. PostgreSQL forces owner policies and serializes pruning per Watchlist. SQLite uses its existing write transaction.

## Follow-up

Validate interrupted remote delivery and assisted recovery with operators before changing the 24-hour period or allowing manual release of pending receipts.
