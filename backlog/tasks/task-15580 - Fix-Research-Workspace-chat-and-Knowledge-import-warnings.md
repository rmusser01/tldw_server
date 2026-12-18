---
id: TASK-15580
title: Fix Research Workspace chat and Knowledge import warnings
status: Done
labels:
- research-workspace
- webui
- chat
references:
- https://github.com/rmusser01/tldw_server/pull/3536
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Chat readiness degrades when optional queued execution is disabled. The Knowledge handoff also treats signed-in cookie sessions as anonymous and reports a save failure before reading a handoff.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Queue-off chat is ready when its required services are healthy. Missing required queues and provider degradation still warn.
- [x] #2 The import resolves a verified cookie-session owner. Empty workspaces show no import error, and owned pending imports and real failures remain recoverable.
- [x] #3 Regression tests cover both warnings with the production-shaped inputs.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. Reuse the existing configuration and verified session boundaries without a new public API or persistence contract.
Observed red failures for the healthy queue-off cases and valid hosted-cookie identity. Focused verification passed 83 backend and 86 WebUI tests. Bandit found no production findings and Ruff matched the touched-file baseline.
Independent review traced both Knowledge handoff senders and Retry. Added verified-cookie opt-in only for those senders and preserved Retry across a transient session lookup failure. Both cases failed before the fix and the full focused WebUI suite now passes 91 tests.
Moved queue resolution into the typed Chat section. Startup, the chat route, and both readiness readers share it. An explicitly blank environment override continues to disable the queue. Verified the original environment-read CI failure and first-lookup import failure before applying the fixes. The backend suites passed 171 tests and both new startup cases passed. All 88 focused UI tests and UI typecheck passed. Bandit reported zero findings and Ruff passed for the changed typed loader and new Python tests. ADR assessment: the existing Research Workspace shell (Docs/ADR/007-research-workspace-canonical-first-slice-shell.md) and owner verification remain authoritative. No new ADR is required.
Follow-up review verified the actual Quickstart runtime supplies a verified single-user cookie configuration. The patch keeps its existing owner key, waits for the shared auth backoff, watches same-tab cookie publication, and preserves the most recent import error while an owned Retry awaits verification. Both new saved-handoff tests failed before the repair. All 88 focused UI tests and UI typecheck passed after the repair.
The final review regressions reproduced a failed final checkpoint losing Retry and a removed cookie marker cancelling backoff. The verified fix retains the last error for the same workspace and accelerates recovery only when a cookie marker is published. The 88 focused UI tests and UI typecheck passed on the repaired patch.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Restored chat readiness when the request queue is optional. Saved Knowledge handoffs retain the verified Quickstart owner key, recover after runtime authentication, and preserve the last actionable error while waiting to retry.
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
