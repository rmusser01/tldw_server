---
id: TASK-17056
title: Polish the VN operator panel and pin single-character import receipts
status: To Do
labels:
- vn-assets
- operations
- p3
dependencies:
- TASK-15672.1
- TASK-16050.3
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Minor findings left open by the 2026-12-22 review of https://github.com/rmusser01/tldw_server/pull/5910. None affects access control. The server already refuses non-administrators.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 Show the operator panel button only to administrators, including single-user mode, using isAdmin from apps/tldw-frontend/lib/authz.ts. Test both roles.
- [ ] #2 Send the expected-user header with operations and generation preflight requests, so a session changed in another tab cannot label another account's storage as yours. Test the mismatch response.
- [ ] #3 Show when the latest failure happened beside its hint. Test an old failure.
- [ ] #4 Pin the idempotency hash of a single-character import commit recorded before two-character support. Test that its receipt still replays.
- [ ] #5 Exercise the operations endpoint as an administrator without stubbing its diagnostics functions.
<!-- AC:END -->
