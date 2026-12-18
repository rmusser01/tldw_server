# ADR-303: Apply Watchlist job fetch controls within each run

**Status:** Proposed
**Date:** 2026-12-11
**Backfilled from:** not backfilled
**Decision owner:** Repository maintainer
**Related task:** TASK-15721.1513
**Related spec/plan:** [Watchlist PRD](../Product/Watchlists/Watchlist_PRD.md)

## Decision

A run owns a bounded set of source workers and one monotonic clock per target host. Jobs start serially unless configured. The server can lower concurrency and raise the delay between starts. A worker applies this policy to nested feed pages and discovery requests through a run-local context. Source results return in scope order.

Each managed HTTP fetch gets one attempt per iteration. The runner owns the retry budget and checks for cancellation before attempts and during waits. Server deferrals take precedence. For article extraction the engine retains its internal network controls and only transient exceptions reaching the runner qualify for explicit retries. Ingestion and Scheduler retries stay separate.

## Context

Jobs already persisted pacing and retry fields. The serial loop ignored them, leaving operators unable to tune a busy host or limit attempts. Enabling parallel sources also requires separate counts and stable result ordering to preserve [partial-run reporting](109-watchlists-partial-runs.md).

## Alternatives considered

Retrying the entire job can repeat completed work. Sleeping between every pair of sources also delays unrelated hosts and misses requests for additional pages. Changing the shared HTTP defaults would affect other callers and could multiply the number of attempts.

## Consequences

New requests and stored jobs use the same [bounds](../API-related/Watchlists_API.md#job-fetch-controls). Operators must correct unsupported legacy values before running affected jobs. A server limit applies to each run independently. Existing site and resource admission policies still apply across runs. The pool can finish sources out of order, so it collects their counts separately before computing run totals.
