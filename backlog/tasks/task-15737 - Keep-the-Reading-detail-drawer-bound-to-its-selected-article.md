---
id: TASK-15737
title: Keep the Reading detail drawer bound to its selected article
status: Done
labels:
- webui
- reading
- collections
references:
- TASK-15723.209
- https://github.com/rmusser01/tldw_server/pull/3732
- apps/packages/ui/src/components/Option/Collections/ReadingList/ReadingItemDetail.tsx
- apps/packages/ui/src/store/collections.tsx
- apps/packages/ui/src/components/Option/Collections/ReadingList/__tests__/reading-item-detail-ownership.test.tsx
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Implement TASK-15723.209 from audit PR #3732 on current dev. Changing articles or closing the drawer while a load or edit is pending can replace the selected article with stale data, clear its draft, dismiss it, or misdirect later actions.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 B remains selected and actionable when A details, highlights or linked notes finish later or fail. Opening B immediately removes A actions and a stale completion cannot change B loading, errors or note-link availability.
- [x] #2 Close and reopen while a request or note save is pending, including reopening the same article. Stale callbacks cannot clear another session’s edits or close its drawer.
- [x] #3 Current note editing and autosave, favorites/status/tags, summary, audio, deletion, highlight and linked-note workflows preserve their target and normal success or error feedback. Cover changes through the real view and store.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. This corrects the lifecycle of the existing Reading drawer, using its existing store and HTTP client. The API, persistence model and navigation architecture stay compatible. Audit source: TASK-15723.209, https://github.com/rmusser01/tldw_server/pull/3732.
Reproduced on dev 0cb8fe10f705ab2b14e46925783c4fdc49b53a51. In a clean archive, 15 of 16 permanent tests failed and the active detail-error control passed. The previously committed Collections suite passed all 31 tests. An open PR file-path check found no competing Reading detail change among 100 open PRs, including paginated diffs for large PRs.
Each open starts a drawer visit. The store clears the previous article before the new item can be acted on, and the keyed view owns its editor, supporting panel loads and action indicators. Pending detail failures, save-and-close callbacks, notices and discard confirmations check that their visit is still current. Successful mutations merge by article ID into the list and patch the detail only for the originating visit. Concurrent summary, audio and notes completions preserve each other’s fields.
All 47 Collections tests passed across 13 files, including all 16 new regressions against the real drawer, Ant Design and Zustand store with controlled API promises. The panels, current autosave, discard feedback, favorites, status, tags, summary, audio, delete and article-scoped highlight and note-link mutations are covered. The 35 related Reading client, saved-search and theme assertions also passed on dev and on this branch, for 82 passing checks on the repair.
Scoped TypeScript completed with zero diagnostics on baseline and head. The repository shared-UI ESLint gate passed, and an unsuppressed comparison found 17 inherited warnings against 18 on baseline. The new test passes Prettier, and git diff --check passed. Bandit scanned the touched directories and found zero Python lines or findings. Node 25.6.0, Vitest 4.0.18, React Testing Library 16.3.2, TypeScript 5.9.3 and ESLint 9.39.2. These checks used controlled API responses in jsdom; no live server or browser run was needed for the race reproduction.
Implementation and verification are available in PR https://github.com/rmusser01/tldw_server/pull/3750 against dev.
PR 3750 integration follow-up. The larger UI run found the Discard button during the static confirmation’s leave animation after selecting the next article. Verify that the old confirmation cannot act on the next selection, and make the transition check deterministic in jsdom.
Verified the integration failure on PR head 3f952cb2b0 with the Reading and Sidepanel suites together. The original assertion timed out on the leaving portal (149 passed, one failed). The revised test observes the real confirmation begin closing, clicks its old Discard button, checks that article B stays selected, dispatches the browser animation-end events in jsdom, and checks physical removal. Ant Design also supports removal without motion. No production change or timeout increase was needed.
Both independent negative controls failed as intended on disposable copies. Removing the callback ownership guard made the click clear B. Removing dialog cleanup kept the old dialog open. Under concurrent test load, all 189 shared-UI Collections, Billing and Sidepanel assertions passed in 15 suites, and all 47 Next.js Collections assertions passed in 13 suites. Scoped TypeScript, ESLint and Prettier passed. Bandit found zero Python lines in the touched test directory.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Reading details and actions stay with the selected article across rapid switches, closure, reopening the same article and out-of-order completion. Current saves and feedback remain available. The full Collections suite and related Reading client checks passed.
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
