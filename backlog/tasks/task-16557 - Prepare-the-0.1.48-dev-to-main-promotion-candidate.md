---
id: TASK-16557
title: Prepare the 0.1.48 dev to main promotion candidate
status: Done
labels:
- release
- documentation
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Freeze the reviewed development range, prepare a local patch candidate with release validation and upgrade notes, and record the remaining promotion checks. Keep publication separate.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Both branch tips are ancestors and the candidate has no unrelated working tree changes.
- [x] #2 Document the frozen range, upgrade notes, protected source and outstanding release decisions.
- [x] #3 Verify the local release and licensing contracts and record pending live checks.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Initial candidate history before the #5890 cutoff
ADR required: no. This preparation follows ADR-096, ADR-115 and proposed ADR-335 without changing controls. Freeze dev c95f1e5ef01167825d43bc7b1b603633edab41c7 and main c786f6fdd819a506df6bc33389e2435c99bfe2c7. Prepare only. No push, grant approval, merge, tag, publication or ruleset change.
The requester chose 2026-12-18 and 2028-12-18T12:00:00Z. The source-only manifest contains 9,266 files. Changed only release metadata, validation, documentation and tests since the cutoff. Strict documentation validation caught a link outside the published site. Use the repository path in the ADR and regenerate curated documentation.
All 460 tests passed with release source verification enabled, including strict MkDocs and release record consistency. Fast CI passed including Bandit, Ruff, mypy, 117 static tests and 192 selected tests. Both 0.1.48 server distributions passed backend-only and Twine checks. Installed wheel smoke passed with existing Python 3.12 dependencies. Live platform qualification, PR and license review, and post-merge verification remain pending for the separate promotion.

Current candidate
Protected source: `13b94533277e96b36810b42eb8911fad35210511`.
Protected manifest SHA-256: `c2d8c239a2aebcae964d9072f9a625e7f6558ed68fd7414fa7c9028cc4102319`.
The requester selected #5890 at 8a6cbe10c831899127e898f14d7be6a874b02057. The development range contains 9,147 commits and 1,548 first-parent merges. The refreshed source record contains 9,268 files. Includes the updated WebUI isolation test and Watchlists extension scenarios. The latest record also covers the corrected Watchlists translations in all 17 non-English locales. Earlier shared UI changes cover navigation, sidebar defaults, media ownership and regression tests. The next eleven changes cover dual prompts, strict TypeScript checks and credential-free discovery. The updated record also covers command palette selection, its regression test and the stricter lint count. It now also covers the saved key and sign-out repair, the Page Help tab fix with its new test, and corrected chat title, admin users and Watchlists tests. New human review is required. TASK-16558 tracks qualification.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Prepared the refreshed 0.1.48 candidate through #5890 with a 9,268-file manifest, release verification, change inventory and upgrade notes. TASK-16558 tracks review and publication checks.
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
