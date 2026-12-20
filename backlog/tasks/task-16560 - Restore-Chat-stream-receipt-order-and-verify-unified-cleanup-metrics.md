---
id: TASK-16560
title: Restore Chat stream receipt order and verify unified cleanup metrics
status: Done
labels:
- chat
- streaming
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Keep the server user receipt authoritative without disrupting Chat metadata order. Verify unified streaming records the final seven chunks after cleanup while preserving the locked executor snapshot.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Streamed IDs retain the documented order and server ownership with metadata enabled and disabled.
- [x] #2 Check the final unified metric exactly once without changing the locked executor fixture or cleanup.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. ADR-049 governs history ownership. This restores the existing Chat output contract and checks deterministic stream settlement. Plan 1. Verify the eight failures and add receipt coverage. 2. Restore the receipt position and check the extra metric explicitly. 3. Verify the locked fixture, settlement, metadata and usage integrations.
Dev and the #5615 trial both had eight stream mismatches. Two added field-order cases also failed on dev. Restored the receipt position and tested provider overrides in both metadata modes. The 48 executor cases passed against the unchanged JSON. The exact comparison rejected missing, extra, miscounted and misattributed cleanup calls. The wider stream suite passed 258 with a pre-marked heartbeat skip whose body passed separately. The 33 CI files passed 1522 tests with no skips and the workflow’s one deselection. 163 passed with #5032, #5310, #5615 and #5882. Static ratchets passed. No new Bandit findings beyond assertions. No changes to history admission, stream closure or API schema.
Renumbered to avoid a collision with release #5884. Tracked by https://github.com/rmusser01/tldw_server/pull/5883.
Integration with dev ee37bbf261f. Commit ddae591a765 added the final seven chunks to the locked fixture. Reproduced S08 failing when the earlier test stripped this call. Require it once in final position and compare the entire record, keeping the dev fixture byte-identical. Retain dev’s metadata-disabled receipt assignment.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Discard a provider-supplied user receipt before writing the server value in metadata order. Keep the receipt when optional metadata is disabled. Verify the unified stream settles seven chunks exactly once and compare the complete record with the unchanged dev snapshot.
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
