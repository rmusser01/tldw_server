---
id: TASK-16556
title: Verify release CI for the exact main merge and its reviewed tree
status: Done
labels:
- ci
- release
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
The PR-only aggregate is absent on the pre-bump main merge. Bind release evidence to the exact promotion and qualification on the resulting main commit without publishing protected names on pushes.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 A merge can be verified without copying PR-only checks onto a push.
- [x] #2 Reject stale, missing, skipped, failed and unrelated evidence and changed trees before metadata writes.
- [x] #3 Exercise release, workflow and documentation regressions and document safe operation.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: yes. Docs/ADR/335-main-merge-release-evidence.md adds the evidence contract for pre-bump main validation alongside ADR-096 and ADR-115. Preserve PR-only contexts and validate the actual merge before release.
Reproduced missing main contexts, movement of the remote tip or checkout, skipped unknown checks and the unsupported Security changelog section. The release helper now checks reviewed tree equality and Actions evidence on the exact main promotion. Verified against GitHub that v0.1.47 has no qualifying PR run and is correctly rejected. The next promotion must prove the live success path. Recovery of an already started release remains separate.
426 release, workflow, Backlog, licensing and documentation tests passed with strict MkDocs. Local fast CI passed including 117 static tests and 192 affected tests. Ruff passed and production Bandit returned zero findings. Independent review corrections verified. The 0.1.48 metadata preview now preserves Security and reports zero warnings.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Added read-only --verify-main and used the same evidence before fresh metadata writes. The exact base, PR, reviewed head, Actions attempts and main push must agree. Retained pull-request-only contexts, all compatibility reporters and independent branch protections.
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
