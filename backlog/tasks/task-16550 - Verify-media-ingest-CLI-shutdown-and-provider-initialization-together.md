---
id: TASK-16550
title: Verify media ingest CLI shutdown and provider initialization together
status: In Progress
labels:
- tests
- authnz
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
The worker now enters through _run_cli to handle SIGTERM. Exercise its route into main and retain initialization and cleanup guarantees for standalone jobs.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Require the media wrapper to reach main for both ordinary and heavy ingestion. Preserve the other worker entry point checks.
- [x] #2 Verify provider readiness before jobs and standalone OCR cleanup including cancellation.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Test-only follow-up to TASK-15581 and TASK-15721.2041. ADR assessment — no new decision. ADR-025 still governs provider overrides. Reproduced the single entry point failure on dev 46e5abacc51 and with #5413 and #5250.
On dev 46e5abacc51, all 122 provider override and OCR shutdown checks passed with the original failing seed 2029413025, including both job modes, cancellation and SIGTERM.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Check the media worker signal wrapper and its handoff to provider-aware main in both modes. Keep the other five worker checks exact.
<!-- SECTION:FINAL_SUMMARY:END -->

## Definition of Done
<!-- DOD:BEGIN -->
- [ ] #1 Acceptance criteria completed
- [ ] #2 Tests or verification recorded
- [ ] #3 Documentation updated when relevant
- [ ] #4 Bandit run for touched code when applicable or document non-code/environment skip
- [ ] #5 Final summary added
- [ ] #6 Known skips or blockers documented
<!-- DOD:END -->
