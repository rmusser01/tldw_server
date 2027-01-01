---
id: TASK-16953
title: Verify Chat retries preserve corrupt message metadata and reuse legacy rows
status: Done
labels:
- tests
- chat
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
The retry fixture expects success even when the stored JSON is corrupt. Keep missing and null metadata recoverable and verify strict read failures prevent dispatch and preserve the original message.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Missing and null metadata retry once using the stored user message ID.
- [x] #2 Corrupt metadata fails before provider dispatch and preserves the original row and metadata.
- [x] #3 Verify Chat retries and the message metadata storage contract on SQLite and PostgreSQL where supported.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR assessment. No new decision. Test the existing strict metadata read contract from 9b64e5361e9. The failure was reproduced on dev during #5756 review. Isolate the fixture from the workspace changes.
The prior test reproduced the corrupt retry failure on dev. All 83 Persona Chat, SQLite and PostgreSQL message metadata and task format cases passed with the correction. The test now checks the stored metadata and message after failure and counts provider dispatches in all three cases. Ruff found no issues. Bandit reported only test assertions. No production or documentation change was needed.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Verify corrupt metadata stops Chat retries before dispatch and leaves the message intact. Allow legacy missing and null metadata to reuse the existing user message once.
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
