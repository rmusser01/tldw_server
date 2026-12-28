---
id: TASK-16920
title: 'WebUI: direct requests ignore the build-time API key'
status: Done
labels:
- webui
- auth
- bug
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
The WebUI direct request reader (resolveDirectBrowserConfig) never merged the build-time NEXT_PUBLIC_X_API_KEY, while TldwConfigService and the extension worker did, so with no key saved in the browser requests went out keyless and owner-scoped requests failed the single-user key scope check. The scope lease storage watcher (storedConfigMatchesScope) compared the raw keyless tldwConfig with the env-key scope, so any tldwConfig write revoked the owner.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Direct requests and owner-scoped requests carry NEXT_PUBLIC_X_API_KEY when no key is stored
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Known gap filed as TASK-16921: the scope lease watcher still reads the raw stored record, so a session-saved key or a legacy bare key can revoke the owner on a settings write. It predates this change and is no worse after it.
ADR required: no — bugfix aligning direct browser request config fallback with existing build-time API key resolution (dev/test builds only per TASK-17962).
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Added withBuildTimeApiKey in apps/packages/ui/src/services/tldw/direct-browser-config.ts, mirroring the extension worker and TldwConfigService: a keyless, non-cookie-session config gets the build-time key outside quickstart. resolveDirectBrowserConfig and the scope lease storage watcher (storedConfigMatchesScope in service-prompts.ts) now apply it. Tests: apps/packages/ui/src/services/__tests__/direct-browser-config.build-time-key.test.ts (7 tests: env fallback, stored device key kept, first run stays null, quickstart excluded, agreement with TldwConfigService, a scoped workflow request sent with X-API-Key, and a keyless tldwConfig write no longer revoking the env-key owner). CHANGELOG Fixed entry added. Bandit skipped: TypeScript-only change. Known pre-existing failure, unrelated: background-proxy.web-clipper-scope.test.ts "rejects unsupported capture route /api/v1/workspaces/ws/sources POST" fails identically on dev without this change.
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
