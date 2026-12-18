---
id: TASK-16781
title: Verify browser history and titles with the shared Notes and Chat workspace
  trials (#3132 S6)
status: Done
labels:
- frontend
- accessibility
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Exercise the saved-item route prerequisites in the browser with the shared controls enabled. Check that changing the item keeps content, address and document title together through reload, Back and Forward.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Exercise saved Notes links, switching, reload, Back and Forward through the WebUI.
- [x] #2 Check saved Chat navigation and title behavior against the supported route contract, documenting any remaining dependency.
- [x] #3 Capture deterministic browser results and update the trial guide.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. Verify existing saved-item URL, history and title behavior using the established WebUI fixture without changing the navigation model.
Initial mock failed to capture selected Chat history. Reused the repository history server and supplied the unfiltered list endpoint after a second run showed no server chats yet. Playwright workspace-trials.spec.ts --project=chromium --workers=1 --retries=0 -g 'keeps saved item' passed 2/2, then both passed in the full run. That run exposed a separate Quick note focus bug tracked by TASK-16782 and a dark Chat startup timeout. WebUI typecheck --incremental false, ESLint for this spec, strict tsc, shared hooks and strict ratchet passed. No Python for Bandit. These checks cover WebUI sample data only.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Added WebUI tests of Notes and saved Chat navigation. Each checks content, document title and URL across a direct link, keyboard switch, reload, Back and Forward.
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
