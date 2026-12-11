---
id: TASK-16182
title: Keep legacy CI below the GitHub workflow file size limit
status: In Progress
labels:
- ci
- github-actions
references:
- https://github.com/rmusser01/tldw_server/pull/4572
- Docs/ADR/096-tiered-development-and-release-ci.md
- Docs/ADR/106-dev-pr-sanity-only.md
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
GitHub Actions rejects .github/workflows/ci.yml before creating jobs when it exceeds the 500 KiB workflow file limit. The first dev zero-job push started at 512253 bytes; the previous head was 511818 bytes. Restore startup without changing CI coverage or routing.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 The legacy workflow stays below the GitHub file size limit and a CI contract test detects a regression.
- [x] #2 All parsed workflow jobs, shard rows, triggers, permissions and release outputs are unchanged.
- [x] #3 The repair is published as a separate draft PR without merge or auto-merge.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
No new ADR: the existing dev and release qualification policies remain unchanged. The first GitHub zero-job push (48232018982) crossed from 511818 to 512253 bytes; 48755318724 also created zero jobs at 523426 bytes. Shared YAML data reduces ci.yml to 354751 bytes; all 26 parsed jobs and top-level settings are identical. Independent review moved the real-file size assertion into the required dev workflow contract suite instead of advisory actionlint. It rejects the exact base and 512001 bytes, accepts the repair and 512000 bytes. Exact required contract suite: 451 passed locally. Broader validation of the initial repair found one unchanged and independently reproduced Admin coverage failure (four missing shard assignments). Pinned actionlint, scoped Ruff, Bandit baseline comparison, diff checks and ordinary pre-commit passed. Published as draft PR #4572; no merge or auto-merge.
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
