---
id: TASK-16624
title: Keep Markdown quotation styling out of the side-tab design warning (#3132)
status: Done
labels:
- frontend
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
The sole side-tab warning in Markdown.tsx targets the configurable blockquote border. Scope an Impeccable exception to that rule and file.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Verify the detector flags the semantic quotation marker before the exception and reports no findings afterward.
- [x] #2 Verify the exception is limited to Markdown.tsx and the side-tab rule.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. Detector configuration only. impeccable detect reported one side-tab finding on line 45 before the scoped exception and none afterward. A separate check still flagged RagSearchBar.tsx at line 946. Node strict assertions confirmed one entry, the exact file and rule, and empty global ignores. No runtime or Python changes requiring browser checks or Bandit.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Preserved the existing configurable Markdown quotation marker. Scoped the design hook exception to side-tab on Markdown.tsx.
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
