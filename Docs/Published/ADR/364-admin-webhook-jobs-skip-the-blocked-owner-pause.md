# ADR-364: Admin webhook deliveries skip the blocked-owner pause

**Status:** Accepted
**Date:** 2026-12-26
**Backfilled from:** not backfilled
**Decision owner:** repository owner (approved 2026-12-26)
**Related task:** TASK-17861
**Related spec/plan:** none; amends one point of [ADR-104](104-account-security-lock.md)

## Decision

Jobs of the `admin_webhooks` domain join `admin_backups`, `maintenance`, `byok` and `privilege_maps` in `PAUSE_EXEMPT_JOB_DOMAINS`: they are never paused for a blocked owner and never wait for the first read of the blocked accounts. The rest of ADR-104 stands.

## Context

ADR-104 pauses the background work of a security-locked or deactivated account and names four administrator job domains that keep running. It gives as the reason that their recorded owner is the administrator who asked for the work or, for a backup, the user being backed up, and that the work is administration.

Webhook deliveries are administration too, but they have no owner: the only producer, the admin webhook reconciler, admits them with `owner_user_id` NULL, and `JobManager.admit_job` refuses an owner on the `delivery` queue. The pause itself therefore never applied to them. In multi-user mode they did wait for the first read: until a process has read the blocked accounts once, a claim on an event-loop thread takes nothing, so a delivery could wait up to 5 seconds, plus the worker's polling delay, after a start. That wait protects nothing for a job without an owner.

## Alternatives considered

| Option | Why rejected |
| --- | --- |
| Leave the domain out | Deliveries keep waiting after each start for an answer that cannot change what happens to them. |
| Let every ownerless job skip the first read | It changes the claim for every domain, which this case does not need. |

## Consequences

- Webhook deliveries no longer wait for the first read of the blocked accounts after a start.
- No account's work is newly allowed to run: an ownerless job was never paused.
- The exemption covers the whole domain, while `admit_job` refuses an owner only on the `delivery` queue. A job with an owner on another `admin_webhooks` queue would be exempt too. Nothing creates one today.
- Webhooks registered by an administrator who is later locked or deactivated keep delivering. That was already so, and this decision does not change it.

## Follow-up

None.
