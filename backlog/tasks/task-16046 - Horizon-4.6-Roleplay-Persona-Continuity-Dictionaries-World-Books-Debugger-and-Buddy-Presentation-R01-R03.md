---
id: TASK-16046
title: 'Horizon 4.6: Roleplay Persona Continuity, Dictionaries/World Books Debugger,
  and Buddy Presentation (R01-R03)'
status: Done
labels:
- chat
- webui
- horizon-4
- roleplay
- buddy
dependencies:
- TASK-16040
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
ADR check: ADR required: no (implements existing /chat roleplay, lorebook, dictionary, and buddy contracts under ADR-097/ADR-138). Support tracked persona continuity and clean impersonation without contaminating ordinary chats, wire conversation World Books and Dictionaries with live per-turn activation debugging, and stabilize Buddy listening/thinking/speaking states across JWT token refresh.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 R01: Roleplay persona continuity and explicit impersonation options work cleanly while ordinary chats remain uncontaminated
- [x] #2 R02: Playground wires real conversation worldBookIds and dictionaryIds, displays real server per-turn lorebook_diagnostics, and exposes inline Dictionary activation/replacement diagnostics
- [x] #3 R03: Buddy emits listening/thinking/speaking states tied to main /chat and dictation, and IndependentBuddyHost preserves session/drafts across accessToken refresh
- [x] #4 Vitest covers persona scoping, lorebook/dictionary activation diagnostics, and Buddy state/token-refresh continuity
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Delivered R01 roleplay persona continuity & impersonation scoping (roleplay-identity.ts), R02 real conversation worldBookIds/dictionaryIds wiring in Playground.tsx + real settings & server turn diagnostics in LorebookDebugPanel.tsx + DictionaryDebugPanel.tsx, and R03 Buddy listening/thinking/speaking state wiring + same-user JWT refresh stability in IndependentBuddyHost.tsx. Verified with 42/42 frontend Vitest.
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
