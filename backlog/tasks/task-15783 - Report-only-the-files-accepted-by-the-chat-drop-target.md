---
id: TASK-15783
title: Report only the files accepted by the chat drop target
status: Done
labels:
- webui
- chat
references:
- https://github.com/rmusser01/tldw_server/pull/3795
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
On /chat the drop target reports all incoming files as ready while the form has one image field. Keep the actual single-image provider contract, preserve a previously selected image, and identify omissions before sending. Reproduces TASK-15723.114 (#3732) on dev 99bb66c1ae.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 After two valid images are dropped, preview, before-send status and submitted bytes agree and the omitted image is named.
- [x] #2 A prior image is preserved, documents still attach, the five-file cap names overflow, failed files count as omitted, and RAG mode accepts eligible documents only.
- [x] #3 Single-file picker and sidepanel behavior remain compatible; focused tests and a native browser fixture exercise the shipped intake and submission paths.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Plan: reproduce through mounted controls on receiving dev; correct the composer ownership boundary; verify regression controls, native browser behavior and branch quality checks. ADR assessment: no new ADR. The change stays within existing client form state and preserves service and persistence contracts.
On dev 99bb66c1ae five red behavioral tests exposed the misleading drop count, replacement of an explicitly chosen image, and submission before decode settled. A sixth failing ownership check showed that a new account needed immediate access to Send while the old decoder was pending. The census covered 139 open PRs and 8,064 changed paths. Overlapping #3269 retains last-image replacement and the original pre-decode status.
The composer admits one successfully decoded image and eligible documents from the first five entries. It returns actual retained filenames and named omissions to the drop target. A current image, rejected documents and RAG restrictions use the existing form/provider contracts. The picker still permits deliberate replacement. Submit waits for the current drop result, and a replaced owner can start a new batch immediately.
Verification: 253/253 passing across 13 shared UI and Sidepanel Vitest suites. Chromium 145.0.7632.6 used real DataTransfer/File and PNG decoding with the shipped drop and submit hooks, an isolated network sink and synthetic data. The preview and outgoing red PNG agreed byte-for-byte and blue was named before sending. Mixed six-file, existing chooser, document and RAG controls passed. Production and test TypeScript passed. ESLint had zero errors and 100 inherited warnings (101 on dev). Bandit found no Python in the touched scope. git diff --check, canonical task formatting and unique task ID checks passed.
Published for review against dev in https://github.com/rmusser01/tldw_server/pull/3795.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Chat now identifies what a drop actually attached. It preserves the selected image, reports extra or rejected files by name, and waits for the retained files before sending. Browser and form-level checks confirmed the visible image and submitted bytes agree.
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
