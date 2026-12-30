# ADR-375: Sum Prometheus counters over the API workers on every scrape

**Status:** Proposed
**Date:** 2026-12-30
**Backfilled from:** not backfilled
**Decision owner:** repository owner
**Related task:** TASK-18720
**Related spec/plan:** none

## Decision

The API workers of one server publish their metrics text to a shared private directory, and the worker that answers a scrape returns the sum of all counters and histograms under the unchanged metric names and labels.

## Context

Every Uvicorn worker counts in its own memory, and a scrape reaches any one of them. Prometheus sees one series that jumps between the workers' values and takes each drop for a restart, so `rate()` and `increase()` are wrong and alert rules fire without a cause. The Compose files start two or four workers.

Two registries are exported: the project's own `MetricsRegistry` together with the default registry of `prometheus_client` on `/metrics` and `/api/v1/metrics/text`, and a separate `prometheus_client` registry on `/api/v1/mcp/metrics/prometheus`.

## Alternatives considered

| Option | Why rejected |
| --- | --- |
| A label with the worker on every series | A scrape still shows only the worker that answers. The other workers' series go stale until they happen to be reached, so `sum(rate())` misses part of the load, and queries without `sum` change. |
| Multiprocess mode of `prometheus_client` | It does not cover `MetricsRegistry`, puts the MCP registry and the default registry into one directory, adds a `pid` label to gauges and drops the process and Python collectors. |
| One metrics port per worker | Every Prometheus configuration would have to list the workers. |
| Redis | Optional in single-user installations, and a scrape would depend on it. |

## Consequences

- `run_server_guarded_mcp`, which the Docker image starts, creates the directory when it starts more than one worker and passes it on as `TLDW_METRICS_WORKER_DIR`. Other launchers with several workers must set the variable to a private directory that is empty when the server starts. Without it each worker still answers for itself.
- One worker uses no directory, and its output is unchanged.
- Workers publish every 5 seconds, so a scrape can miss the last seconds of the other workers; the next one has them. A worker that is killed loses at most those seconds.
- A scraped total never falls while the server runs. A scrape therefore adds published text only, and it fails when a worker's text cannot be published for the first time or read: a gap in the data is better than a false restart.
- The published text of a dead worker stays until the server stops. A launcher that replaces workers all the time (Gunicorn `--max-requests`) would collect a file for each, so it must not set the variable.
- Gauges are still those of the answering worker, because no single rule (sum, maximum, latest) is right for all of them.
- `POST /api/v1/metrics/reset` and the JSON metrics routes still act on the answering worker only. A reset is visible in the sum as a drop.
