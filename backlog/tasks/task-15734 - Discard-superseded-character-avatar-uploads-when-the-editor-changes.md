---
id: TASK-15734
title: Discard superseded character avatar uploads when the editor changes
status: Done
labels:
- webui
- characters
- persistence
references:
- TASK-15723.542
- https://github.com/rmusser01/tldw_server/pull/3732
- apps/packages/ui/src/components/Option/Characters/AvatarField.tsx
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Implement TASK-15723.542 from audit PR #3732 on current dev. A completed browser read can overwrite a newly entered avatar URL or publish a stale field change after the character editor closes.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 After clearing an existing avatar and starting a slow replacement, choosing URL and entering an address preserves that mode and value through later file success or failure.
- [x] #2 Closing or switching the editing context invalidates the previous local read, clears loading for the current owner, and prevents obsolete field changes or error notifications. A fresh valid upload can still be saved.
- [x] #3 Preserve the existing image size/type checks, stored previews, ordinary Clear behavior and create/edit submission payloads. Verify with focused component and editor tests.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. This is lifecycle management for FileReader inside the existing character avatar editor and changes no durable API, storage, or ownership architecture. Audit: TASK-15723.542, https://github.com/rmusser01/tldw_server/pull/3732.
Checked all 91 open pull requests, including complete paths for PRs over the 100-file listing cap. No open PR changes AvatarField; the cumulative UAT #3269 touches related editor forms but has the same AvatarField blob as dev. Five permanent regressions failed at dev 0cb8fe10, including both reported races. The stale read replaced the actual form submission URL, called a closed form once, and displayed an obsolete read error.
The upload picker now owns its current FileReader. Switching source, restoring a stored image, resetting AntD Form or closing the field unmounts the picker and aborts the read. A retired reader cannot change the form, display a stale error, or clear a newer upload’s loading state. All six ownership cases passed including an actual FileReader encoding a valid PNG. A separate mounted CharactersManager Create workflow confirmed the submitted client payload kept the selected URL through a delayed file completion.
A separate mounted CharactersManager Edit check started with a stored inline avatar, cleared it, started a replacement, entered a new URL and released the previous read. The client update received the correct record ID, original version 4, chosen URL and no inline bytes. Scoped TypeScript (including the regression tests) and formatting passed. ESLint had zero errors and the same pre-existing explicit-any warning in image generation as the untouched baseline. Bandit had no Python files in the changed directory.
All nine focused tests across upload ownership, upload size and avatar generation alerts passed with no skips. Both end-to-end component checks exercised real Create/Edit forms and their mocked HTTP-client boundaries. The temporary probes used isolated fixtures and required no credentials or server writes. The six permanent ownership cases include a real FileReader round trip. This internal lifecycle correction needs no API or user-documentation change.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
The visible upload picker owns its browser FileReader. Removing or superseding that picker retires the read before any later success, error, or cleanup can affect the editor. Existing previews, Clear, native image validation and normal create/edit payloads remain usable.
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
