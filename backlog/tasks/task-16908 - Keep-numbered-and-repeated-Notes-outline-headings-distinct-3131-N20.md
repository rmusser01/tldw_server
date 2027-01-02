---
id: TASK-16908
title: Keep numbered and repeated Notes outline headings distinct (#3131 N20)
status: Done
labels:
- frontend
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
A generated duplicate suffix can collide with a literal numbered heading, making rich-text outline jumps select the wrong section.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Allocate unique heading IDs in document order in both the outline and rich editor while retaining existing non-colliding IDs.
- [x] #2 Cover literal suffixes before and after repeated headings and verify selection lands on the intended heading.
- [x] #3 Exercise the jump in Chromium.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. Share document-local heading ID allocation between the existing outline and rich-text converter without changing the saved note or public APIs.
Before the fix the third heading selected the second, both identified by section-2. From apps/packages/ui, node_modules/.bin/vitest run --testTimeout=60000 --maxWorkers=1 NotesManagerPage.stage40.advanced-editing-navigation notes-manager-utils.wysiwyg-dom passed all 74 tests. Playwright Chromium on /notes with fixture data verified all five rich heading targets and matching IDs plus unchanged Markdown on return. Shared UI lint, strict tsc and ratchet, full frontend typecheck, extension compile, backlog ID verification and four backlog format tests passed. No Python edits for Bandit. No API or documentation changes.
PR #5913 shares its original task ID with the earlier Notes row link PR #5911. Renumbered this task only to preserve both records.
PR #5913 review. A heading such as ## *** has no outline label, but the rich editor includes it. Reproduced an ID mismatch and then an actual click on the preceding heading. Reserve every rendered heading ID and keep its document index when hiding the empty label. No saved data or API changes. All 86 navigation and editing checks passed. Together with #5912, 77 checks passed. An isolated Chromium page using the actual Markdown helpers and jump callback verified 11 selections. ESLint passed and TypeScript reported no diagnostics in the seven relevant files.
PR #5913 merge verification. Resolve overlap with #5824 in the rich Markdown converter while preserving its lossless rendering. Test repeated headings and document positions with #5912. ADR-031 and ADR-142 govern Notes persistence and workspace behavior. No new ADR needed for document-local IDs.
Integrated #5824's converter commit 1fe71ad219d and the later TASK-16452 table and code corrections from 8e4df2f65b, excluding the unrelated graph changes. Reproduced a heading index mismatch when fenced code and a table header look like headings. Matched block precedence and checked source positions with LF and CRLF. All 146 local tests and 148 tests with #5912 passed across navigation, rich typing and DOM conversion. An isolated Chromium fixture using the actual converter and jump callback verified 11 selections and unchanged Markdown. Strict frontend TypeScript passed. ESLint found no errors and 11 existing NotesManagerPage hook warnings. Bandit found no Python in scope and no issues. https://github.com/rmusser01/tldw_server/pull/5913
Carbon review follow-up: cherry-picked R2-WRI-01 E2E regression update (998afab582b) for lossless Rich tables/indented-code fallback, switched data-md-* root tag replacement in notes-manager-utils.ts to a replacer callback, and tightened the fenced trailing-space unit test.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Keep repeated and numbered headings distinct in both the outline and rich editor, accounting for hidden headings without counting fenced examples or table headers. Navigate by heading position and preserve Markdown offsets.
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
