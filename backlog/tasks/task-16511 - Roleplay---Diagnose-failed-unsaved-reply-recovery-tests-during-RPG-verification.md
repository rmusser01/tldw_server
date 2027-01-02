---
id: TASK-16511
title: Roleplay - Diagnose failed unsaved-reply recovery tests during RPG verification
status: Done
labels:
- roleplay
- tests
- chat
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
The full RPG and saved-roleplay run while verifying TASK-16509 reported failures around concurrent edits and metadata rollback. Isolate the failure on the same environment, compare unmodified behavior, and preserve the existing unsaved response contract.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Establish which cases fail and whether they reproduce on the unmodified implementation.
- [x] #2 Verify recovery and rerun the affected tests without disabling assertions.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
The six isolated tests all return HTTP 500 because the unsaved reply spreads the request-only rpg_session_id into the strict result model, even when null. Compare against c2531fac95c and cover a linked rollback explicitly. Preserve the strict public result fields as in saved receipts. No new ADR. Existing explicit turn boundary under proposed ADR-346.
Baseline c2531fac95c with both original modules reproduced all seven 500s (six null session IDs and one linked-session ID). Return only the common receipt fields when saving fails. The full suite rerun includes the new linked rollback test.
Both original modules reproduced all seven errors on c2531fac95c. The corrected endpoint returns clean recovery text with the original fence and an unsaved reason. All 351 tests passed, including linked rollback and all concurrent-writer cases. Ruff and changed-line Bandit clean. Evidence and plan results in Docs/superpowers/evidence/TASK-16510/README.md.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Fixed request-only RPG session data leaking into the strict recovery result. Both linked and ordinary chats retain unsaved replies when persistence fails.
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
