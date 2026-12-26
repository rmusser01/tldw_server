---
id: TASK-17870
title: Bound Reading import multipart body before Starlette spooling, chunk staged
  reads, and stage atomically (#5186)
status: Done
labels:
- bug
- security
- collections
- reading-import
- retro-review
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Retroactive review follow-up remediating Critical and Important defects in PR #5186. ADR required: no (request-body transport bound matching FlashcardsTextImportRoute and staging bugfixes).
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Mount POST /api/v1/reading/import with ReadingImportRoute(NotesPublicationRoute) bounding Content-Length and chunked receive before Starlette multipart spooling (#5186 C1)
- [x] #2 Read staged import files in 64 KiB chunks in _read_staged_import without upfront MAX_READING_IMPORT_BYTES+1 allocation (#5186 I1)
- [x] #3 Write staged files atomically via NamedTemporaryFile + os.replace, check S_ISREG, and offload staging/job creation/cleanup via asyncio.to_thread (#5186 I2)
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Fixed #5186 reading import upload DoS and staging issues: added ReadingImportRoute enforcing Content-Length and streaming request-body byte limit (MAX_READING_IMPORT_BYTES + 256 KiB) before Starlette multipart parsing (returning HTTP 413 on oversized chunked or Content-Length uploads), offloaded staging/cleanup to asyncio.to_thread, switched _read_staged_import to 64 KiB chunked reads, wrote staged imports atomically via NamedTemporaryFile+os.replace, and enforced stat.S_ISREG in resolve_reading_import_file. Verified with test_reading_import_limits.py (8 passed) + 0 new ruff/mypy/guard/bandit findings. ADR required: no.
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
