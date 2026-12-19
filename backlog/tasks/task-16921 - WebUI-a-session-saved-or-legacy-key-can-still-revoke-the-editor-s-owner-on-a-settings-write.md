---
id: TASK-16921
title: 'WebUI: a session-saved or legacy key can still revoke the editor''s owner
  on a settings write'
status: To Do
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
- [ ] #1 The watcher compares the same effective key the direct reader resolves, and a test pins a session-key owner across a tldwConfig write.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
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
