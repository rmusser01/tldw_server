---
id: TASK-15857
title: Validate trimmed Data Tables column names before accepting the draft
status: Done
labels:
- webui
- data-tables
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
TASK-15723.532 records a column with a blank normalized name entering the generated and saved table editors. The content update API rejects it at save time. Validate the shared Add Column form against the value it actually submits.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Whitespace-only input leaves the dialog and draft open with its translated required-field feedback and no appended column.
- [x] #2 A padded valid name trims once, remains compatible with the content schema and preserves case-insensitive uniqueness; keyboard cancellation returns to the opener.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Both TablePreview and EditableDataTable use the shared handler. No open PR changes the modal or either caller. The existing Ant Design form owns validation and the backend schema already requires a nonempty column name. No ADR required.
The shipping generated preview accepted whitespace and lacked its required-field error on dev. Running the final shared-form regression against unmodified dev independently failed at the same error. The fixed form rejects whitespace including a nonbreaking space, preserves the description and prevents normalized duplicates, including padded existing names. The Data Tables component/store suite passed 55 tests and six backend content API tests passed. In native Chromium the existing-table editor retained the draft, made no failed save request, returned focus to Add Column after keyboard Cancel, reopened, and sent a single column named Reading time in the outgoing PUT. The real Python DataTableContentUpdateRequest accepted that browser payload with both columns and one row. The route used a controlled HTTP fixture. WebUI TypeScript and scoped ESLint passed. No Python code or documentation changes were needed.
Published the verified fix against dev in https://github.com/rmusser01/tldw_server/pull/3820. All repository pre-commit checks passed.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
The shared Add Column form rejects a name made entirely of whitespace before either editor appends it and checks normalized duplicates. Valid names still arrive at the content API trimmed.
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
