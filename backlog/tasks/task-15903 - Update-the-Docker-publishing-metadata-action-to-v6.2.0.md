---
id: TASK-15903
title: Update the Docker publishing metadata action to v6.2.0
status: In Progress
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Land the two publishing workflow pin changes proposed in Dependabot PR #2720 through the dev merge queue.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Pin the Docker and GHCR publishing workflows to the same upstream v6.2.0 commit.
- [ ] #2 Verify the release workflow contracts and independently review the pin update before merging.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. Existing release identities and workflows are retained. The maintainer waived the human Change summary for this replacement.
The workflow-only diff is patch-identical to #2720. Verified v6.2.0 resolves to dc802804100637a589fabce1cb79ff13a1411302. Actionlint passed both workflows. Bandit has no Python scope in this change.
111 focused release, required-workflow, SBOM, and tracker-format tests passed. Pre-commit and git diff --check passed.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Both Docker publishing workflows use the verified v6.2.0 commit from #2720.
<!-- SECTION:FINAL_SUMMARY:END -->

## Definition of Done
<!-- DOD:BEGIN -->
- [ ] #1 Acceptance criteria completed
- [x] #2 Tests or verification recorded
- [ ] #3 Documentation updated when relevant
- [x] #4 Bandit run for touched code when applicable or document non-code/environment skip
- [ ] #5 Final summary added
- [ ] #6 Known skips or blockers documented
<!-- DOD:END -->
