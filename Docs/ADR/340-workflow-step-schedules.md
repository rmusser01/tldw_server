# ADR-340 — Persist finite workflow schedules in the existing schedule store

**Status** Proposed

**Date** 2026-12-14

**Decision owner** Workflows maintainers

**Related task** TASK-15721.2898

## Decision

Use the owner’s workflow scheduler for delayed, dated and windowed workflow steps. Store an absolute UTC instant for a one-time request and absolute start and end boundaries for a bounded calendar. The scheduler can then reconstruct the timer without repeating the delay after a restart.

## Context

A workflow step previously acknowledged a generated ID even when the write failed. A five-field cron cannot express a single instant. The schedule store already records the owner, time zone, inputs, due time and dispatch cursor. [ADR-003](003-jobs-vs-scheduler-default.md) covers queue choice and [ADR-305](305-recurring-cron-admission.md) describes occurrence identity.

## Representation

Ordinary schedules keep the five-field text in the existing `cron` column. For a finite schedule this column carries a JSON object with either `once` or `cron` with optional `start_date` and `end_date` boundaries. Times use ISO 8601. The scheduler resolves local calendar times using the stored zone. Inputs remain unchanged. The public cron parser still accepts five-field expressions.

APScheduler selects the scheduled instant. Queue admission keeps the existing occurrence key. A terminal confirmation closes the schedule when all earlier dispatches are resolved. A later confirmation waiting on a gap uses the maximum UTC datetime as its exclusive upper bound in the existing confirmation table. A rescan retires an exhausted schedule outside its grace period only if the definition and dispatch cursor still match.

## Alternatives considered

An in-memory timer loses the request during restart. Replacing the date with an annual expression repeats work. A separate timer table would need another discovery and replay path.

## Consequences

Upgrade scheduler replicas together before creating finite schedules. Old workers cannot interpret a finite timing object. Schedule readers should use `next_run_at` for the due time. A disabled definition stays queryable without an active timer. An interrupted acknowledgement after a committed write requires checking the stored schedules before submitting again.
