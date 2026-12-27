---
id: TASK-17903
title: Harden Admin UI outcome status, persistent error toasts, and destructive guardrails
  (NN/g Wave 1)
status: Done
labels:
- admin-ui
- ux
- nng
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Wave 1 of Admin UI NN/g usability overhaul: confirmed/uncertain StatusIndicator, persistent accessible error/warning toasts, async-aware ConfirmProvider, form/char-count/typed-slug PrivilegedActionDialog, org delete guardrails + per-row loading, Alert Ack/Dismiss confirmation, separated destructive UserBulkActions, and pending/uncertain Incident delivery outcomes.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Destructive admin actions require explicit confirmation and preserve honest outcome states
- [x] #2 Error/warning toasts stay persistent and AlertsPanel surfaces stale-poll read failures
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. UI-only Admin UI usability hardening within existing architecture. Bandit skipped (frontend-only TypeScript/CSS changes).
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Hardened Admin UI destructive confirmations, outcome honesty (including stale AlertsPanel read-error banner), persistent error/warning toasts, and accessible status indicators.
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
