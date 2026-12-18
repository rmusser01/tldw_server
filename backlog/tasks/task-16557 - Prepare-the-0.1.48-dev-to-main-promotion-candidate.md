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
ADR required: no. This preparation follows ADR-096, ADR-115 and proposed ADR-335 without changing controls. Freeze dev c95f1e5ef01167825d43bc7b1b603633edab41c7 and main c786f6fdd819a506df6bc33389e2435c99bfe2c7. Prepare only. No push, grant approval, merge, tag, publication or ruleset change.
Protected source: `c95f1e5ef01167825d43bc7b1b603633edab41c7`.
Protected manifest SHA-256: `1a4089f0a9b5fcc4f588f2dd113e81f180982fdcd2eaa6773ec9c25aa6b5330d`.
The requester chose 2026-12-18 and 2028-12-18T12:00:00Z. The source-only manifest contains 9,266 files. Changed only release metadata, validation, documentation and tests since the cutoff. Strict documentation validation caught a link outside the published site. Use the repository path in the ADR and regenerate curated documentation.
All 460 tests passed with release source verification enabled, including strict MkDocs and release record consistency. Fast CI passed including Bandit, Ruff, mypy, 117 static tests and 192 selected tests. Both 0.1.48 server distributions passed backend-only and Twine checks. Installed wheel smoke passed with existing Python 3.12 dependencies. Live platform qualification, PR and license review, and post-merge verification remain pending for the separate promotion.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Prepared the local 0.1.48 candidate through #5873 with the release validator, review inventory, upgrade notes and dated 9,266-file source manifest. Both branch tips matched the frozen range. No remote changes, publication or tag.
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
