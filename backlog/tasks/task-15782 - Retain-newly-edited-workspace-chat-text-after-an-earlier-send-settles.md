---
id: TASK-15782
title: Retain newly edited workspace chat text after an earlier send settles
status: Done
labels:
- webui
- chat
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Fix the Chat Workspace composer clearing the next message when an earlier send settles, including late effects after workspace replacement. Reproduces audit TASK-15723.113 (#3732) on dev 99bb66c1ae.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Send A, edit to B, resolve A, and submit B exactly once; clearing and retyping identical text also counts as an edit.
- [x] #2 An unchanged success clears, skipped or failed sends preserve retry text, and existing staged-context and keyboard behavior remain intact.
- [x] #3 Old success or failure cannot clear or report an error in a newly selected workspace, including a return to the same workspace.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Plan: reproduce through mounted controls on receiving dev; correct the composer ownership boundary; verify regression controls, native browser behavior and branch quality checks. ADR assessment: no new ADR. The change stays within existing client form state and preserves service and persistence contracts.
Receiving dev 99bb66c1ae reproduced five mounted regressions with 27 existing controls passing. Open PRs #3071 and #3159 retain the unconditional same-workspace clear after their turn checks, as do #3269 and #3611. None of those heads owns this edit-revision fix. The draft has a revision, the pending send has a workspace lifetime, and successful sends remove only submitted staged source IDs through the normal workspace callback.
Validation: 91/91 shared WebUI tests in all ten ChatWorkspace suites (33 panel tests). Chromium 145.0.7632.6 with the production panel and a controlled send boundary exercised a delayed send, editing while the Send button was disabled, Ctrl+Enter, an unchanged-success clear, and a stale failure after switching workspaces. Scoped TypeScript and ESLint passed; git diff --check, canonical Backlog and unique task ID checks passed. Bandit found no Python in this frontend-only change.
Review and native verification are in https://github.com/rmusser01/tldw_server/pull/3791 against dev.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Workspace chat preserves text edited during a pending send, including text retyped with its original value. It ignores a closed or replaced workspace’s result and clears submitted sources individually. An unchanged successful draft still clears and failed or skipped messages can be retried.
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
