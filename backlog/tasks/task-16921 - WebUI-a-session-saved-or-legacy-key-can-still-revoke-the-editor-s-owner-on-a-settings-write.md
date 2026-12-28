---
id: TASK-16921
title: 'WebUI: a session-saved or legacy key can still revoke the editor''s owner
  on a settings write'
status: Done
labels:
- webui
- auth
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
The scope lease watcher (storedConfigMatchesScope in apps/packages/ui/src/services/service-prompts.ts) reads the raw stored tldwConfig record, so a session-area key or a legacy bare key that resolveEffectiveTldwConfig would hydrate or scrub compares as key:none or as the raw key. A settings write can then revoke an owner bound to the effective key. This predates TASK-16920; no worse after it.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 The watcher compares the same effective key the direct reader resolves, and a test pins a session-key owner across a tldwConfig write.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
PR #5919. Reproduce saves with session and legacy credentials, align the editor with existing manual credential and build-time fallback rules, then verify account changes, cookie sessions and direct requests. ADR assessment: no new decision, existing storage and origin rules are unchanged.
Reproduced five failures before the fix. Verified replacement, deletion, origin mismatch, release during a session read, immediate target revocation, legacy settings, device and cookie sessions. All 1,071 checks in 34 files passed from a fresh checkout. Earlier editor runs timed out loading the lazy Execution panel on both dev and this branch. No deadlines or assertions changed. ESLint and targeted TypeScript diagnostics passed on all three changed TypeScript files with the WebUI Node types. Bandit does not apply to TypeScript. The existing #5919 changelog covers the fix.
ADR required: no — bugfix preserving session-saved and legacy device keys across settings writes without revoking editor ownership.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Settings saves now compare the same validated credential as direct requests. The watcher reads session-bound keys only when needed, discards unbound legacy keys and retains immediate revocation on a device or server change. No credential is written to persistent storage.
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
