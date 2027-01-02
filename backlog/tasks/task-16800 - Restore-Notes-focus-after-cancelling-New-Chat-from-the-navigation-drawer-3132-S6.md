---
id: TASK-16800
title: Restore Notes focus after cancelling New Chat from the navigation drawer (#3132
  S6)
status: Done
labels:
- frontend
- accessibility
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
The packaged keyboard trial lost editor focus after Stay on this note. Wait for the drawer to finish restoring focus before starting a Chat transition from Notes.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Opening New Chat from the Notes drawer waits for close and runs once, cancelling stale requests on route changes.
- [x] #2 Retain immediate desktop and Chat behavior, including temporary-chat cancellation.
- [x] #3 Verify keyboard draft recovery and confirmed discard in WebUI and packaged Chromium with regression tests and frontend gates.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. Apply the existing drawer close callback to New Chat from Notes under ADR-142 and ADR-151. Packaged notes-ux.spec.ts:803 failed with Expected focused, Received inactive after Stay on this note. The editor still contained Keep this extension draft!
The component regression observed one clear before drawer close instead of zero. After the fix, apps/packages/ui node_modules/.bin/vitest run --maxWorkers=1 ChatSidebar.coordinator Layout.shell-overrides useClearChat.settings-navigation passed 94. From apps/extension, bun run build:chrome:prod then TLDW_E2E_EXTENSION_HEADLESS=1 TLDW_E2E_SKIP_EXTENSION_BUILD=1 ./node_modules/.bin/playwright test tests/e2e/notes-ux.spec.ts tests/e2e/sidepanel-chat-reading.spec.ts --workers=1 --retries=0 passed all 22, then notes-ux.spec.ts --grep 'workspace trials' --repeat-each=3 passed all three repeats. From apps/tldw-frontend, ./node_modules/.bin/playwright test e2e/smoke/workspace-trials.spec.ts --project=chromium --workers=1 --retries=0 passed 41 during the change. Reran with -g 'NewMenu works independently|New Chat waits|cancelling New|combined workspace trials' against final code, all 10 passed. Local fixture accounts. Shared lint, strict TS project and ratchet, full WebUI typecheck, extension compile and all 26 type/color guard tests passed. No Python changes for Bandit. Native listening, participant sessions and rollout approval remain pending.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Use the existing drawer close callback for New Chat from Notes. The drawer finishes its focus restoration before the unsaved note prompt, so Stay on this note can return the keyboard to the editor. Keep the normal Chat cancellation flow.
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
