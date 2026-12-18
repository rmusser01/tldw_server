---
id: TASK-15744
title: Recover pending Writing Playground session drafts on exit
status: Done
labels:
- webui
- writing
- regression
references:
- TASK-15723.231
- https://github.com/rmusser01/tldw_server/pull/3732
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Address TASK-15723.231 from audit PR #3732. Leaving the ordinary Writing Playground session editor before its 800 ms debounce expires currently drops the latest edit. A failed last write needs a visible recovery path that preserves the correct session, payload and expected version.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Editing A and leaving before 800 ms preserves the latest text on reopening. Selecting B preserves A’s ownership and never sends A’s content to B.
- [x] #2 An in-flight save and a newer edit settle in order using the acknowledged revision. Rich text, revision history, schema version and other metadata survive.
- [x] #3 Failures remain unsaved and recoverable, including explicit retry and revision conflict handling. Normal typing continues to coalesce into one write after 800 ms.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Reproduced at dev 0cb8fe10f7. At 799 ms, leaving unmounted the only map and cancelled its timer. Switching sessions lost pending writes, reopening during a save replaced the latest edit and a rejected last write lost its retry. The initial controls had four failures and one passing 800 ms debounce control. The original SPA discard prompt and document beforeunload protection were present. All 107 open PR file inventories were checked, including the complete large PR #3730 inventory. PR #3269 calls the same session hook. No open PR changed the owning hook or held TASK-15744.

Store unacknowledged payloads in the application QueryClient while that account and tab are active. Serialize by originating session and expected version, and wait for acknowledgement before normal route changes. Explicit retry of a version conflict applies local edits to the current remote revision while preserving other fields. A first failed leave stays in the editor. The user can retry or choose to leave the draft in this tab on a subsequent navigation. The hard-navigation beforeunload prompt and the separate confirmation for an uncommitted manuscript or generation are preserved. Account, credential and server changes retire pending work. No document-close or tab-crash persistence is claimed.

ADR assessment. Reviewed Docs/ADR/README.md. This repair reuses the established authenticated session API, optimistic version header, app QueryClient, account boundary and shared route guard. It adds no durable storage contract or API change requiring a new ADR.
Follow-up PR https://github.com/rmusser01/tldw_server/pull/3761 targets dev.
Follow-up verification on the combined checkout from current dev 99bb66c1 using its fresh frozen dependency graph: the exact same 73 Writing suite paths from the original comparison passed 529/529 tests. These include all three previously failing files, WritingActionBar, WritingRevisionQueue and WritingWorldInfoImportControls. The additional four cases come from subsequent integrated test coverage. The original per-branch baseline and native receipt above remain the historical comparison.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
The Writing Playground now flushes the latest session draft on exit and retains a rejected write for the current account and browser tab. Normal SPA navigation proceeds after its write succeeds. A failed attempt leaves the editor open with Retry. A second attempt can explicitly keep the draft in this tab and navigate. Rich text, revision history, expected version and schema travel with the owning session. A newer edit waits for the prior acknowledgement. A conflict refresh preserves unrelated remote payload fields and waits for explicit retry. The change retains the 800 ms debounce, provisional generation and manuscript discard prompts, and the existing hard-navigation warning. Unacknowledged drafts are in memory and expire on a hard reload, closed tab or changed account.

Verification against dev 0cb8fe10f7. All 13 new regression cases passed. The 73-file Writing, related service and router unit run completed all 525 cases, with 513 passing. Each of the 512 pre-existing cases matched the immutable base by full name and outcome. The same 12 assertions failed on both revisions, eight in WritingActionBar, two in WritingRevisionQueue and two in WritingWorldInfoImportControls. All 25 focused hook, completion clock and shared/Next route guard cases passed. A native Chromium run through the real Next route with controlled session responses passed. It exercised an early exit, rejected write, cancel/accept leave with a retained draft, reopen, explicit retry, successful navigation, history back and request versions 7, 7 and 8 with unchanged metadata. No live user or server was used.

Scoped TypeScript including both adjusted component fixtures passed. ESLint reported zero errors and no new warning signatures. Formatting of the new test and cache helper, git diff whitespace, and canonical task formatting were checked. Bandit found no Python files in the changed frontend scope.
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
