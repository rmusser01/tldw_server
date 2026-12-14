# ADR-321 — Retained API-key usage and missing prices

**Status:** Proposed

**Date:** 2026-12-13

**Backfilled from:** not backfilled

**Decision owner:** Repository maintainer, pending review

**Related task:** TASK-15721.1531

**Related spec/plan:** [Admin API-key usage](../API-related/Virtual_Keys.md#admin-api-key-usage)

## Decision

Admin API-key summaries count retained HTTP requests and provider usage independently for the registered key and owner, and return a null price for any aggregate containing an unpriced call.

## Context

A request may involve several provider calls or none. Request logging can also be disabled. [ADR-067](067-llm-calls-accounted-in-provider-base-class.md) describes how provider usage enters the accounting log. The operational JSON store has no equivalent production feed. In the accounting log, a missing price and a known zero have different meanings.

## Alternatives considered

| Option | Why rejected |
| --- | --- |
| Update a parallel JSON counter on each request | Adds a second write and can diverge from retained usage. |
| Sum only known prices | A partial sum looks like the entire cost. |
| Count provider calls as HTTP requests | Omits ordinary API traffic and inflates counts on multi-call requests. |

## Consequences

- Clients must handle null in summary and ranking `estimated_cost_usd` and daily `cost_usd`. Zero remains numeric for unused keys, request-only usage and recorded zero prices.
- Raw log retention and request logging settings affect observed counts. Totals cover retained rows, even when more than 90 dates exist.
- An unavailable accounting table returns HTTP 503. A visible key without retained activity returns an empty history. Inventory page enrichment keeps its separate existing contract.
