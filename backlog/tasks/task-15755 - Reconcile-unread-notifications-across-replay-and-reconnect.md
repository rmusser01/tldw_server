---
id: TASK-15755
title: Reconcile unread notifications across replay and reconnect
status: Done
labels:
- webui
- notifications
- reliability
references:
- TASK-15723.317
- TASK-15754
- https://github.com/rmusser01/tldw_server/pull/3732
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
The WebUI notification provider seeds a count and an SSE cursor separately, then adds every delivery to that count. Reconcile snapshot replays, genuine new IDs, coalesced ranges and authoritative reads without duplicating the notification transport or reviving work after a scope change. Repair TASK-15723.317 in audit PR #3732.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 A snapshot at ID 101 and count two stays at two after duplicates. A fresh notification increases it exactly once across reconnect.
- [x] #2 Coalesced events and current authoritative refreshes reconcile the count after read and snooze changes. A stale read cannot erase subsequent deliveries.
- [x] #3 Keep active transport ownership, quiet-tab behavior, auth retirement and account-specific counting. Cover controls and races with the mounted provider.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Plan: reproduce with mounted controls, use the streaming cursor and authoritative count in the existing owner, then verify the provider, inbox and server contract. ADR required: no. The fix consumes the existing account-scoped stream and unread endpoint in their current WebUI owner without changing a public contract or persistence.
Verified dev 0cb8fe10f705ab2b14e46925783c4fdc49b53a51 and all 115 open PRs, including complete file lists for large PRs. No open PR touched the provider or its tests. The original 161 notification checks passed in six unchanged suites. New mounted probes reproduced count two becoming four after duplicate snapshot events, a five-row overlap showing seven rather than the authoritative four, and an earlier fallback response lowering a new count from three to two.
Collections_DB.list_user_notifications_after_id returns ascending IDs and includes already-read rows. count_unread_user_notifications excludes read, dismissed and archived records. The stream exposes row IDs, a batch end ID and a reset snapshot. NotificationLifecycleProvider now retains the latest accounted ID across reconnects within each scope, drops repeated deliveries before the inbox and toast consumers, and confirms unread totals after fresh deliveries, batch/reset signals and the opening heartbeat. Periodic keepalives continue to cause zero count reads. Concurrent invalidations share one in-flight count request and discard superseded counts. Confirmed inbox actions may apply a one-row decrement before reconciliation.
Verification used Vitest 4.0.18 and synthetic fixture rows. All 228 tests passed in nine frontend suites, including 62 mounted provider tests. All 18 SQLite, endpoint and real SSE tests passed. A disposable combined checkout with TASK-15754 passed all 59 page tests and a real-route control scenario exercising Mark read, duplicate delivery, Snooze, Dismiss and Refresh against the same shell count with one stream. Scoped TypeScript and ESLint passed. Corrected the type of an existing vi.fn mock in the touched suite. Bandit was invoked and cannot parse TSX. No Python files changed. User documentation and a new ADR are unnecessary for this correction to existing UI behavior.
The inbox reads the same provider count as the shell. Successful Mark read, Dismiss and Snooze apply the appropriate optimistic decrement and request the authoritative count. A manual Refresh reads both lists and count. Five route regressions failed before wiring the actions. A stale-action test also verifies a changed account drops a completed acknowledgement. A successful count read can coincide with a failed list refresh, so the page retains its own last successful inbox timestamp and reconnecting status until the list recovers. The combined changes passed all 191 Next notification cases across seven suites, 27 shared notification tests and 25 SQLite/FastAPI notification API and SSE tests; scoped TypeScript and project ESLint passed. Native Chromium independently observed unread 1, then 2 when a new SQLite row arrived over the real local SSE stream. Pressing Enter on View acknowledged it and navigated to the exact local URL with query and fragment. The authenticated server confirmed unread 1. No list refresh was needed to show the new link. Both final browser runs passed without intercepted API responses.
Implementation and unread count reconciliation are in https://github.com/rmusser01/tldw_server/pull/3767.
An identical mounted shell, inbox and toast check confirmed the remaining replay condition in TASK-15723.329. On dev the same notification replayed after the first toast flushed produced two toasts. With this provider it produced exactly one. The checked-in toast test now asserts that result directly. The complete backend Notifications directory passed all 423 tests.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
The notification provider counts each new ID once, reconciles ambiguous and delayed updates with the server unread total, and gives the inbox and shell one account-scoped count. A healthy idle stream stays quiet. Signed-out, hidden or retired owners cannot publish late results.
<!-- SECTION:FINAL_SUMMARY:END -->

## Definition of Done
<!-- DOD:BEGIN -->
- [x] #1 Acceptance criteria completed
- [x] #2 Tests or verification recorded
- [x] #3 Documentation updated when relevant
- [x] #4 Bandit run for touched code when applicable or document non-code/environment skip
- [x] #5 Final summary added
- [x] #6 Known skips or blockers documented
<!-- DOD:END -->
