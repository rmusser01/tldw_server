# ADR-155 · Scope Scheduler idempotency keys by task owner

**Status:** Proposed
**Date:** 2026-12-10
**Decision owner:** Scheduler maintainers
**Related task:** TASK-15721.3024

## Context

Independent Scheduler instances can prepare different task IDs for the same
request before either sees a committed row. A receipt containing the losing ID
breaks downstream dependency references. A globally unique client key can also
cause two task owners to receive the same receipt.

## Decision

Identify a keyed submission by its validated task owner and its original key.
SQLite and PostgreSQL enforce uniqueness for this pair and return the stored
task ID after the admission transaction commits. In a batch, each input receives
its receipt in input order, including duplicate inputs. PostgreSQL takes unique
keys in a common order so overlapping batches can complete in either input order.

Derive the owner from persisted task metadata. Preserve existing task IDs, raw keys
and dependency references during the index migration. Previously unowned rows
remain in an unowned namespace. A caller submitting on behalf of an identified
owner uses a matching authenticated user or an administrator. Internal callers
supply their validated owner metadata.

## Consequences

Independent workers can immediately resolve a returned SQL receipt. Two owners
can safely choose the same key, and unkeyed individual submissions retain their
write buffer. Stop older Scheduler writers before starting the upgraded instances
on either backend. Older PostgreSQL writers refer to the global unique constraint,
and older SQLite processes can recreate the global index during startup. The
PostgreSQL connection role must own the tasks table or inherit its owner role,
as the startup migration changes a constraint and builds the new index under
a write lock.

## Alternatives considered

A preflight lookup alone allows competing admissions between the read and
insert. Deriving task IDs from keys would change historical receipts and could
invalidate existing dependencies. A transactionally enforced owner/key pair
keeps each database's existing physical task identities.

The [Jobs and Scheduler policy](003-jobs-vs-scheduler-default.md) governs the
choice of execution system.
