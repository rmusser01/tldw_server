# ADR-319: Keyword Publication Native Owner Dispatch

**Status:** Accepted
**Date:** 2026-09-29
**Backfilled from:** not backfilled
**Decision owner:** Human requester, written-spec approval on 2026-09-29
**Related task:** TASK-12020.50.2
**Related spec/plan:** [Owner dispatch design](../superpowers/specs/2026-09-28-keyword-publication-owner-dispatch-design.md), [implementation plan](../superpowers/plans/2026-09-27-keyword-publication-sqlite-bindings.md)

## Decision

One transaction admission owns keyword publication: public native dispatch and
checkout lifecycle remain fenced through settlement and cleanup, while only
private manager operations may perform native owner transitions.

## Context

Actual SQLite observer tests exposed callback writes during binding, retained
cursor reset and owner settlement. An ambient cleanup permit can be inherited
by deferred callbacks. A connection-only fence can also be escaped when public
teardown detaches the checkout and the same store allocates a replacement.
Public adapter aliases cannot establish native registry identity. The requester
approved correcting those boundaries using documented driver operations and
the existing admission rather than private runtime hooks.

[ADR-020](020-db-management-per-user-paths-and-content-backend.md) still governs
the database module and storage defaults; it does not define publication owner
privilege. This decision adds that rule without changing storage selection.

## Alternatives considered

| Option | Why rejected |
| --- | --- |
| Post-dispatch transaction checks alone | Detect loss after a callback may already have committed a late write. |
| Public wrappers under an owner cleanup permit | Deferred callbacks can inherit the permit. |
| Native adapter registry anchor or global adapter lock | Adds unsupported identity assumptions or synchronization without fixing owner and checkout lifecycle escapes. |
| New driver or transaction engine | Adds dependencies and compatibility work before exhausting existing documented interfaces. |

## Consequences

Exact finite active inputs remain normalized snapshots; registered native
adapters may run inside covered dispatch. Unsupported callback/configuration
capabilities fail closed before owner work, preserving inactive behavior.
COMMIT authorization, verified native outcome and checkout health are separate.
Confirmed commit with cleanup failure gets a sanitized domain error that
consumers must not classify as rollback or blindly retry.

Accepted design does not certify implementation. Actual Python 3.12/3.13
observer tests, ordinary backend compatibility and independent patch review
must pass before writer activation. Arbitrary private-driver/base-class bypass
and unrelated connections are outside this application-correctness boundary.

## Follow-up

Complete the SQLite, PostgreSQL and writer gates in TASK-12020.50.2. The original
draft used ADR-048 and an earlier Backlog ID for the Python floor. Current dev
assigns those identifiers elsewhere and declares Python 3.12 as its minimum.
