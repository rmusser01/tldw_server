# ADR-157: Admit each recurring UTC occurrence once

**Status:** Proposed
**Date:** 2026-12-10
**Decision owner:** Scheduler and Workflows maintainers
**Related task:** TASK-15721.1089

## Decision

Workflow, Watchlist and ACP cron schedules use the core Scheduler queue to admit each combination of stored tenant, stored owner, schedule ID and nominal UTC instant once. Manual submissions continue to allocate independent task IDs. [ADR-003](003-jobs-vs-scheduler-default.md) governs the queue choice.

## Context

Leader election limits the number of active timers. A process can lose leadership after its last check or lose its connection after a queue commit. A callback's wall clock also differs from its scheduled time when a worker wakes late, coalesces several slots or passes through a daylight-saving transition.

## Implementation

- APScheduler resolves calendar occurrences, applies each schedule's coalescing and misfire settings, and passes the selected instants to the executor. A Watchlist's stable scheduling offset spreads timers within the configured jitter window. The executor removes this offset in UTC when identifying a slot.
- The schedule database checkpoints the first unacknowledged batch. A replacement timer restores this cursor within the schedule's current grace period. The executor records each completed or intentionally skipped interval. The schedule store folds contiguous intervals into the cursor under a row lock. It temporarily retains later intervals while earlier attempts are unfinished, so an offline or max-instance skip remains final across a restart. A live rescan retries an outstanding slot within its grace period.
- The SQLite and PostgreSQL queues commit a compact receipt with the task insert. A concurrent caller or a caller retrying after a lost reply receives the same task ID. Receipts survive task removal, including an operator clearing a queue. The receipt contains a derived task ID only. The cost is one retained indexed ID per admitted occurrence.
- The memory queue retains its ordinary process-local lifetime. Multi-process and restart guarantees require every participating dispatcher to use the same durable schedule and Scheduler queue stores.

## Alternatives considered

A leader heartbeat alone leaves the check-to-insert race open. A receipt committed before queue insertion can lose work. A task-row key alone can disappear when an operator clears a queue.

## Consequences

Back up and restore the Scheduler queue with its receipt table. Drain previous cron dispatchers before enabling updated replicas. Pre-upgrade non-jittered schedules can resume from their stored due time. A legacy random Watchlist delay did not record a reversible nominal time, so that timer begins at its next configured occurrence after upgrade.

The guarantee covers queue admission. Task execution and external-provider retry behavior continue to follow each handler's existing contract.
