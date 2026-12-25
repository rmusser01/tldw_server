---
id: TASK-15871
title: Recover failed model discovery from Companion Home
status: Done
labels:
- webui
- companion
- reliability
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Audit finding TASK-15723.124. Dev already distinguishes authoritative empty catalogs from pending requests and transport failures. Companion Home still gives an uncached failure no visible message or retry action. Keep the existing shared model catalog, preserve the configured and offline states, and let the user retry in place.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 A failed uncached connected lookup shows a clear message and a keyboard-accessible Retry without setup instructions.
- [x] #2 A retry uses the shared query. Populated recovery clears the error, a genuinely empty result shows setup, and disconnected or demo states offer their existing guidance.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Reuses the model authority and query adopted in 9e39483e3e and 839d7a04ee. Existing implementation and test coverage support the earlier pending and successful empty cases. No new architecture decision is needed.
The two new regression cases failed on dev because no alert or Retry was rendered. All 84 Companion and shared model catalog tests pass on the frozen graph, including disconnected, demo, pending, failure, empty and configured states. In Chromium on the shipping /companion route, two controlled HTTP 503 responses in separate sessions each produced an accessible error. Pressing Enter on Retry sent one successful 200 request per session. The configured catalog cleared the alert and setup guidance. The empty catalog displayed the link to /settings/model. The full WebUI TypeScript and scoped ESLint passed. Bandit had no Python lines to analyze in this TypeScript change.
Published against dev in https://github.com/rmusser01/tldw_server/pull/3833. Product commit e3f6113723.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Companion Home gives a connected user a keyboard-accessible retry when model discovery fails. The shared query still controls when a genuinely empty catalog shows model setup.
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
