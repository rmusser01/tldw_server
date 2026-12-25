---
id: TASK-15730
title: Preserve structured slide edits across asynchronous autosave responses
status: Done
labels:
- webui
- presentations
- autosave
references:
- TASK-15723.201
- https://github.com/rmusser01/tldw_server/pull/3732
- apps/packages/ui/src/hooks/usePresentationStudioAutosave.tsx
- apps/packages/ui/src/store/presentation-studio.tsx
- apps/packages/ui/src/hooks/__tests__/usePresentationStudioAutosave.test.tsx
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
A successful autosave in Presentation Studio currently replaces a later edit or another open project with the submitted snapshot. Preserve edits and project identity while advancing the acknowledged version through the existing ETag, conflict and request contracts.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 With the first structured-slide PATCH held, edit either the submitted slide or a sibling. The later edit stays visible and dirty until a second PATCH with the acknowledged ETag succeeds.
- [x] #2 Navigating away, switching projects, or reloading the active project cannot apply an earlier project session's successful response, failure, or conflict recovery to the current editor.
- [x] #3 Preserve current edits while recovering a precondition failure. Reconcile using the server ETag, retain remote additions, and keep an unsuccessful current draft recoverable.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Reproduced on 0cb8fe10f7 with the real store and deferred transports. Plan: add permanent failing concurrency tests; guard structured autosave snapshots and owners; verify store/editor and conflict cases. ADR required: no. This local race correction preserves the accepted API, storage, ETag and module boundaries. Audit TASK-15723.201 is recorded in PR #3732.
Implementation: the store identifies each newly loaded structured project and counts editable draft changes. The hook admits one PATCH at a time. A response advances the accepted ETag without replacing edits made during that PATCH. Conflict reads merge the current draft and preserve remote additions. An abandoned editor or replaced load cannot deliver a late result into the next one. A current failed save remains dirty, shows its error and retries after another edit.
Verification: eight new permanent cases failed against the original implementation at 0cb8fe10f7. The finished suite has ten new cases, including both successful and failing late delivery, reopen with identical ID and ETag, an unmounted workspace, and edits during conflict retrieval and retry. All 431 Presentation Studio cases in 21 Vitest files passed, including the pinned real Monaco fixtures. The temporary Vitest filesystem allowlist granted access to the preinstalled dependency tree. Scoped TypeScript and package ESLint checks passed. Git patch whitespace validation passed. No Python sources changed; scoped Bandit has no applicable files.
The direct repository Vitest configuration also passed all 27 autosave and presentation-store cases. A separate TypeScript control compiling only unchanged Watchlists fixtures reproduces TS2322 in OverviewTab/__tests__/pipeline-wizard-sources.test.ts:132 (existing versus new) and RunsTab/__tests__/run-notifications.test.ts:17 (partial is outside RunStatus). The touched TypeScript files and their import closure passed with no diagnostics. The structured-slide fix does not modify these Watchlists fixtures.
Published for review in https://github.com/rmusser01/tldw_server/pull/3738.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Structured-slide autosave preserves intervening edits, sends them under the newly accepted version, and ignores stale completions after navigation or a new load. The existing conflict reconciliation and remote-slide retention remain covered by the passing suite.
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
