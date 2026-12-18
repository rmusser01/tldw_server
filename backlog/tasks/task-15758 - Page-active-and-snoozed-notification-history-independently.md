---
id: TASK-15758
title: Page active and snoozed notification history independently
status: Done
labels:
- webui
- notifications
- pagination
references:
- TASK-15723.318
- TASK-15755
- TASK-15770
- https://github.com/rmusser01/tldw_server/pull/3732
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
The WebUI inbox requests only the first 100 active and snoozed notifications. TASK-15723.318 records inaccessible older rows. Provide independently bounded Load more actions with visible progress and keyboard retry; retain loaded notifications and the current account's mutations through stream events and refreshes.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Users can reach and act on the 101st active and snoozed notification using separate bounded offset requests.
- [x] #2 New events, refreshes, read, dismiss, snooze and cancel preserve previously loaded history, stable IDs and contiguous progress.
- [x] #3 A failed next page can be retried from the keyboard without disturbing the other view. Old-scope requests and errors cannot affect the replacement account.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Plan: reproduce both unavailable rows; exercise the endpoint's offset/total contract; implement paging in the existing WebUI owner; verify rendered actions, concurrent mutations and lifecycle controls. ADR required: no. This uses the existing notification list endpoint and lifecycle without changing the transport or persistence.
Base d6c9a9355e90b35d06ef0c72fc66a1a3572ec2c9 integrates the unread provider and live notification destinations. Reviewed all 116 open PRs, including complete large-PR file lists. The original route fetched offset zero for both views, and its live prepend truncated displayed history at 200. Six initial mounted cases failed because neither continuation existed. A separate test demonstrated that a deletion before the cursor skipped row 101 on a naive offset append.
Each list now owns its items, server offset, total, active request, progress and retry. An ordinary Load more reads one page of up to 100 rows. A refresh confirms the range the user already requested and retains older displayed IDs below a new boundary. Confirmed changes adjust offsets. A changed total or page overlap triggers one bounded reread of the selected range, and owner checks and aborts retire stale responses. The route keeps its existing notification provider, count, destination handling and idle transport.
All 269 tests passed across nine scoped frontend suites (70 inbox tests, 11 new). All 24 FastAPI/SQLite contract cases passed, including a fixture serving two distinct pages and 101 unique records for each list. Native Chromium passed the real Next.js inbox against an isolated authenticated FastAPI server: loaded both 101st rows, marked one read, retained keyboard focus after an injected snoozed-page 503, retried with Enter and canceled the last snooze. Server unread and snoozed totals both ended at 100. Separate controls cover coalesced and duplicate events, 250 new items without full-account prefetch, changes on another device, in-flight removal, and stale success or failure after switching accounts. Scoped TypeScript, ESLint and Git whitespace checks passed. Bandit was invoked and cannot parse TypeScript/TSX. No Python code, public contract or user documentation changed.
Implementation and inbox paging verification are in https://github.com/rmusser01/tldw_server/pull/3767.
The combined frozen test graph exposed two 5-second timeouts in the newly added paged-history tests. Each control lookup was calculating the accessible names of hundreds of unrelated row buttons. The regression now locates the target by its visible button text and asserts its accessible name directly. No production code, keyboard interaction, page sizes, assertions or timeout limits changed. All 70 Notifications page cases passed on the standalone PR with the frozen lock.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
People can load and act on older active and snoozed notifications independently. Confirmed actions and live updates preserve the loaded history. A failed page leaves its retry control in place for keyboard users.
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
