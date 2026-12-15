# ADR-131 — Publish embedding A/B scores by execution

**Status:** Proposed
**Date:** 2026-12-03
**Backfilled from:** Not backfilled
**Decision owner:** Evaluations maintainers, pending review
**Related tasks:** TASK-15721.2421 and TASK-15721.2422
**Related guide:** [Embedding A/B testing](https://tldwproject.com/server/docs/Evaluations/Embeddings_ABTest/)

## Decision

Give each scoring execution a durable receipt in the Evaluations database. Save the first successful observation for each execution, arm and query. The most recently admitted execution owns the test’s public status and summary.

## Context

A worker can lose its lease after saving most of its results. A second delivery may finish before the first worker reports its failure. Users can also request a fresh run of the same test. Job identity distinguishes redelivery from a new request, but the test has a single public status row and exposes the history of all measurements.

## Alternatives considered

| Approach | Consequence |
| --- | --- |
| Deduplicate on test, arm and query | A deliberate rerun overwrites the previous experiment. |
| Keep only the most recently completed job ID on the test | Redelivering an older job after a newer one finishes can reopen the old execution and replace the current summary. |
| Serialize all work for a test in Jobs | A slow or interrupted run blocks an independently requested comparison. |

## Consequences

Jobs continues to own retries and leases. The Evaluations database serializes admission for one test, assigns each new execution its generation, and commits status publication with the execution receipt. Superseded executions can finish their missing measurements. Their deliveries preserve the newer run’s status and cleanup ownership.

A successful empty retrieval contributes a measured zero. A provider failure carries the arm and query into the job retry path. A replay resumes unmeasured pairs. Current significance and aggregate metrics use the recorded execution, while exports retain earlier observations. Collection retirement keeps these records. Explicit deletion of the test removes them.

This uses the existing storage boundary for Evaluations and applies the domain-publication principle to independently requested scoring runs. [ADR-120](120-backend-aware-evaluations-persistence.md) · [ADR-094](094-jobs-resource-admission-and-domain-publication.md)
