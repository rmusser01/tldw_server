---
id: TASK-16422
title: Docs/Published/ADR is stale on dev, and mirroring ADR 157 breaks the strict
  docs build
status: To Do
labels:
- docs
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
tests/Docs/test_docs_published_refresh.py fails three tests on dev: test_refresh_replaces_clean_and_stale_destinations_deterministically, test_refresh_output_matches_tracked_published_files and test_refresh_preserves_committed_destination_when_backup_cleanup_fails. At origin/dev 97a7593376, 19 ADRs in Docs/ADR have no copy in Docs/Published/ADR (155, 157, 158, 160-166, 308, 309, 312-318), the published copies of ADR 153 and 154 differ from their sources, and the ADR README differs from the refresh output. Running Helper_Scripts/refresh_docs_published.sh mirrors them, but then tests/Docs/test_release_docs_contract.py::test_strict_local_build_preserves_canonical_site_sources fails: the mirrored ADR 157 links to ../Design/2026-12-10-audio-studio-audiomass-fork.md and ../superpowers/plans/2026-12-10-audio-studio-audiomass-implementation-plan.md, which are not published. Found in PR A of the AuthNZ follow-up burn-down, which left ADR 157 unmirrored.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 Docs/Published matches the output of refresh_docs_published.sh and tests/Docs passes, including the strict local build (ADR 157's two links fixed, or the files they point to published).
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
