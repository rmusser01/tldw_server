---
id: TASK-16830
title: Preserve Chat message deletion outcomes and reuse edit recovery in compact
  rows
status: Done
labels:
- frontend
- accessibility
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
For #3132 Q14, avoid reporting failed refreshes as failed deletions and apply the same safe feedback to compact edits and deletes.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 A confirmed deletion followed by a refresh exception reports that deletion succeeded, including through the message dialog. Scope-change failures preserve account guidance.
- [x] #2 Compact rows keep the edit draft, announce one safe error and use shared deletion feedback without raw exception text.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. Maintains the existing deletion acknowledgment contract and uses shared message recovery copy. bunx vitest run --maxWorkers=2 messageHandlers.delete CompactMessage.copy-feedback message-delete-feedback EditMessageForm.recovery messageHandlers.edit passed 69 tests after four red cases. Shared hooks, strict TS, strict ratchet, scoped tsc, diff, copy lint and five copy tests passed. Bandit found no Python in the touched paths. Playwright mounted CompactMessage with simulated failures in Chrome at 320 and 1024px and verified retained text, one wrapping alert, clearing on typing and account guidance after confirmation.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Keep confirmed deletion feedback distinct from a failed refresh. Use shared recovery for compact edits and deletions.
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
