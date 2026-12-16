---
id: TASK-16418
title: Keep native linked-document replies saveable with citation provenance
status: Done
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
During #5048 review the existing native document Chat integration failed because the generic citation bundle is not accepted alongside document_chat_sources_v1. Keep the verifiable provenance in the rendered turn and use the dedicated projection at the native save boundary.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Native replies submit and retain the exact document citations without sending unsupported metadata.
- [x] #2 Other native metadata remains subject to the existing guard and local provenance is unchanged.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
PR #5048, Stage 4 answer metadata review. ADR-138 governs citation provenance and schema stability. No new ADR because the existing document projection and server contract stay in force.
The existing linked-document integration case returned unsupported_history_native_result_metadata on both 92fa630001 and the Stage 4 merge. Test the dedicated native save projection while retaining the full in-memory turn.
318 history checks and 83 pipeline, source provenance and document import tests passed. Scoped ESLint clean. No Python changes for Bandit.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Keep citation verification on the rendered reply and project the dedicated document citations into the existing native save contract. Other keys still reach the metadata guard.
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
