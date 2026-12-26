---
id: TASK-16951
title: Anchor PDF highlight geometry rects to rendered canvas box
status: Done
labels:
- webui
- document-workspace
- annotations
- follow-up
dependencies:
- TASK-16068
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Follow-up polish from TASK-16068 / ADR-146 live UAT: ensure useTextSelection normalizes PDF highlight rects against the rendered .react-pdf__Page__canvas box (falling back to .react-pdf__Page / [data-page-number]), merges overlapping same-line fragments, and aligns PdfPage highlight overlays with unit test coverage.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 useTextSelection normalizes PDF highlight rects against .react-pdf__Page__canvas when present (falling back to [data-page-number]) and merges overlapping same-line fragments
- [x] #2 Unit tests verify canvas-relative rect normalization and fragment merging even when outer [data-page-number] wrapper has offset
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR check: ADR required: no; refines PDF highlight geometry rect capture under ADR-146 without changing schemas or API contracts. Verification: Vitest useTextSelection.test.tsx (2/2), Shared UI lint + import cycles + strict typecheck (0 failures). Bandit not applicable (TypeScript-only change).
Opened PR #5948 against dev: https://github.com/rmusser01/tldw_server/pull/5948
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Updated useTextSelection to anchor normalized PDF highlight rects to .react-pdf__Page__canvas (falling back to [data-page-number]) and merge overlapping same-line fragments, with unit test coverage.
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
