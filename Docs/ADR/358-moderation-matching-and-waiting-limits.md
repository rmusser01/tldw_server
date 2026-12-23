# ADR-358: Separate Limits for Moderation Matching and for Waiting on the Machine

**Status:** Accepted
**Date:** 2026-12-23
**Backfilled from:** not backfilled
**Decision owner:** Requester; asked on 2026-12-23 that a busy server stop throwing away finished answers
**Related task:** TASK-15505.61
**Related spec/plan:** Docs/superpowers/specs/2026-11-02-moderation-killable-stdlib-re-design.md

## Decision

Limit matching to two seconds per operation, counted from when the child reports that it is ready, and
give everything else in the operation (waiting for a slot, starting the child) ten seconds of its own.

This changes two defaults of the design approved with ADR-097: when the two-second clock starts, and
immediate refusal when all four slots are taken. The rest of ADR-097 still applies.

## Context

The two seconds started before the child process did. On a busy machine most of that time went on
starting Python and importing the worker's modules, before any text was read. Finished answers were
then refused with 503 `moderation_unavailable`, although nothing was wrong with them. In one PDF
trial this lost 5 of 150 answers, and all five were usable when asked again. With a machine load of
about 125 on 18 cores, starting the worker alone took 0.7 seconds at the median and up to 1.0 second. An operation
that decides and then redacts starts two workers.

The limit exists to stop runaway patterns. How long a process takes to start says nothing about the
pattern.

## Alternatives considered

| Option | Why rejected |
| --- | --- |
| Raise the single limit | A runaway pattern would then hold a slot for as long as the slowest start allows. |
| Retry after `deadline_exceeded` | The caller cannot tell a slow start from a runaway pattern, so it would run the pattern again. |
| Limit the child's CPU time only | Windows has no such limit in the standard library. |
| Keep warm worker processes | Removes the start cost but adds pool recovery and state shared between requests, which ADR-097 rejected. |

## Consequences

- The child writes one ready byte after its imports. The parent starts the matching clock when it reads it.
- The children of one operation run one after another and share the two seconds of matching, so a
  second launch does not reset it. With none left, no further child starts.
- A check waits for a free or quarantined slot for at most ten seconds. The child's start comes out of
  the time that remains, so a check admitted at the very end can have less than two seconds to match.
- Waiting checks go in the order they came, with no cap on how many wait. Asynchronous checks queue
  before they get a thread, and every child queues again in the runner, so the order holds at each of
  these two gates but not across them.
- There are never more than four children, and none starts while another is unaccounted for.
- An operation can now last 12 seconds instead of 2, and a child that never starts can hold its slot
  that long. Without an unusual delay, checks take no longer than before.
- Running out of either limit still blocks the content and records an incident.
- A policy large enough to need two seconds of matching on a busy machine is still refused.
