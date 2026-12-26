---
id: TASK-16744
title: Explain side panel Chat document handoff failures with shared recovery copy
  (#3132 Q14)
status: Done
labels:
- frontend
- accessibility
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Replace generic retry advice when a document draft cannot open in WebUI because the server, account, permission, size or connection changed. Preserve the existing fallback and stale-request guard.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Route document handoff failures through the shared server request classifier and localized recovery copy.
- [x] #2 Prevent diagnostic leaks and keep superseded failures silent.
- [x] #3 Verify failure, fallback and successful handoff behavior.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. Use the existing server-error-message recovery classifier and translation catalog inside the existing document handoff guard.
Six red tests reproduced generic advice on recognized failures. From apps/packages/ui, ./node_modules/.bin/vitest run --maxWorkers=2 form.webui-document-handoff.test form.document-processing.test server-error-message.test useAntdNotification.test passed 110 tests. node /private/tmp/check744.cjs ran the extracted production callback with real i18next catalogs, shared classifier, Ant Design notifications and simulated upload failures at 360px in Chromium. All six keyboard checks passed for scope changes, 401, 403, 413, 429 and 500 with a single safe alert and no partial handoff. Shared UI lint, strict tsc, strict ratchet and git diff --cached --check passed. No Python for Bandit or separate docs needed. No packaged extension, live server or native listening test.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Use shared request recovery advice for recognized document transfer failures and retain the remove-files fallback. Stop logging the raw exception and test stale failures.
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
