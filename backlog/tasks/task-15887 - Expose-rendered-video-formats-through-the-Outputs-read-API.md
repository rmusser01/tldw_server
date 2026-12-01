---
id: TASK-15887
title: Expose rendered video formats through the Outputs read API
status: To Do
labels:
- backend-audit
- collections
- outputs
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
A real presentation-render Jobs receipt downloads its MP4 file, but the generic Outputs detail and list endpoints return 500 for the same record on SQLite and PostgreSQL. The read model only accepts md, html and mp3, and download headers report application/octet-stream for supported videos. Expose both supported rendered video formats consistently across mounted read routes and the generated API contract. This follow-up was verified on dev as well as on the Slides publication PR.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 GET by output ID and listing a mixture of existing output formats and rendered MP4/WebM metadata succeed through the mounted Outputs API on both stores.
- [ ] #2 MP4 and WebM downloads and HEAD responses return their registered video MIME types by ID and by name where supported. Existing text and audio behavior is preserved.
- [ ] #3 The published read schema and generated client artifacts reflect the two video formats. Manual text creation and re-encoding retain their existing supported inputs.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Follow-up to TASK-15721.3294. Native review independently reproduced the read-model error on unmodified dev and on the Slides PR. PostgreSQL purge eligibility is separately tracked by TASK-15721.1120.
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
