---
id: TASK-15702
title: Keep recoverable rebases in the dev merge queue
status: Done
labels:
- ci
- merge-queue
- bugfix
references:
- https://github.com/rmusser01/tldw_server/issues/3705
- TASK-13462
- Docs/ADR/063-in-repo-merge-queue.md
- Docs/Development/CI_REQUIRED_GATES.md
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
GitHub issue #3705 reports that replaying commits can conflict after the branch has resolved the same change by merging dev. Preserve a queued PR when a pinned merge update can carry those resolutions forward. Clarify how the active queue serializes eligible landings.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 A rebase-specific conflict on the current armed front can fall back to a pinned merge update and start the existing required gates on the resulting head.
- [x] #2 Actual dev conflicts and permanent workflow permissions are reported with actionable recovery guidance. Stale or transient updates do not consume an eviction strike.
- [x] #3 The merge runbook and contributor instructions cover the generated OpenAPI recovery and queue-only landing for eligible PRs.
- [x] #4 Focused merge queue and workflow checks pass with regression coverage for the fallback and its race handling.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR check: ADR-063 governs the existing queue authority and required gates. The fallback changes how the already-selected PR branch is updated and the documentation clarifies the existing serial landing rule. No new ADR is required.
GitHub’s queue comments for PR #3611 recorded PullRequest::RebaseConflictError. A local Git reproduction confirmed that replay can recreate a generated-file conflict after a prior merge resolved it. A subsequent merge into the PR branch preserved that resolution and incorporated the current base.
The queue now tries a pinned merge update on that response when the front PR is still enrolled and GitHub has established a mergeable state. It waits through the existing bound for UNKNOWN, rechecks enrollment while the ref update lands, and starts the existing gate handling on the new head. The runbook covers OpenAPI regeneration and enrollment for eligible PRs when the queue is on.
PR #3269 already has three conflicts in the queue script and one in its action tests against dev. A three-way test on the exact PR files found the same four blocks after adding this work.
The remote dev merge of PR #3453 reserved the earlier task ID. The merge queue work uses TASK-15702.
The initial regression run reproduced the missing fallback. Independent review identified two race paths. Added failing tests before handling a still-unknown merge state and an enrollment change while a ref update lands.
On final dev b5d13949ab, the six merge queue suites passed 514 tests with one Bash-version skip. The broader CI sweep on d4b8d058d8 passed 1,383 with six environment-gated skips and flagged a fixture assertion. Moving that assertion into the regression test brought its quality finding count back to the existing baseline. The quality gate passed on rerun and the final action module passed all 221 tests.
Bandit reported no findings in the production script. The test file retained the existing subprocess-import Bandit finding with pytest assertions excluded, and its Ruff diagnostics matched dev. Python compilation and repository checks passed. The queue tests exercised a simulated GitHub API and the local Git conflict reproduction.
Pull request: https://github.com/rmusser01/tldw_server/pull/3722.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
A front PR can stay in the dev merge queue when GitHub refuses to replay its commits but a pinned merge update can preserve the branch’s resolution. The updated head uses the required gate sequence. The runbook documents recovery for actual OpenAPI conflicts and queue enrollment for eligible PRs.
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
