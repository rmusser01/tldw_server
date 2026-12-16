---
id: TASK-16471
title: Repair strict published links after the ADR index refresh
status: Done
labels:
- docs
- mkdocs
- adr
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Fix broken source destinations in the published ADRs and guides after PR #5695, preserving the curated publication boundary and decision wording.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 All 25 broken references lead to verified targets from the site and the repository.
- [x] #2 Canonical sources and published copies agree after regeneration.
- [x] #3 Strict MkDocs, documentation tests and publication boundary checks pass.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. Only reference destinations and generated publication parity changed. No decision, publication policy, site configuration or production code changed. The initial strict build identified 25 broken links across 15 sources. Verified all 25 rendered Markdown hrefs and 20 distinct destinations against origin/dev, including the four distinct heading anchors. Regenerated with Helper_Scripts/refresh_docs_published.sh into an isolated directory. The refresh also restored the existing ADR-293 and its index entry. Compared every file with Docs/Published and found no drift. python -m pytest -q -p pytest_asyncio.plugin tldw_Server_API/tests/Docs tldw_Server_API/tests/test_public_private_boundary.py passed 225 tests, including strict MkDocs. git diff --check passed. Bandit does not apply to Markdown-only changes.
After rebasing onto dev 198f465bc2a, the official refresh also published the four-line Quickstart recovery note from #4652. A second complete docs and public/private boundary run passed all 225 cases in 249.18 seconds, including strict MkDocs. The entire published directory matches the refreshed output byte for byte.
PR #5759 replayed unchanged on dev b763341c2c8. The intervening merges #4637, #4664 and #4665 added three ADRs and updated the index and Watchlists API. The isolated publication diff showed three missing files and two stale copies. Restored the five generated copies without changing their sources. The refreshed tree matches byte for byte and its isolated strict MkDocs build passes.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Repaired the 25 site references to repository files, preserved all decision wording and restored the missing publication of ADR-293. All 225 checks passed.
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
