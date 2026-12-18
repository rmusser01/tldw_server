---
id: TASK-16156
title: 'MediaWiki import: report a vector-store failure in its own item field'
status: To Do
created_date: 2026-12-10 15:40
labels:
- mediawiki
- embeddings
- api
- follow-up
priority: low
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
TASK-13950.221 PR L2: a MediaWiki import item whose embedding is refused or whose vector store fails has status Warning and the failure only inside data['message'] (e.g. 'Embedding refused: <code>'). Clients must parse text to act on it. Add a structured field (e.g. vector_store_error with code and message) to item_result and the endpoint schema.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 item_result carries the vector-store failure code and message in a documented field
- [ ] #2 The admin-denial and store-outage tests assert the field
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->

<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->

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
