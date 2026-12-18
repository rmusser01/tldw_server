---
id: TASK-16732
title: Enforce plain English in avatar settings and recovery messages (#3132 Q14)
status: Done
labels:
- frontend
- accessibility
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Include the Buddy catalog in Chat copy lint. Use consistent chat names for targets and protect settings and attachment errors from raw backend details.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Guard new avatar copy and update catalogs, visible fallbacks and browser selectors.
- [x] #2 Distinguish artwork, reply identity and workspace defaults while preserving API values.
- [x] #3 Show actionable recovery for failures and preserve partial-save and retry behavior.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. Extend the established English copy guard and reuse shared request recovery. Attachment and chat identifiers remain unchanged.
Red tests reproduced dropped HTTP status, leaked diagnostics, stale avatar reaction labels and gaps in lint. From apps/packages/ui, ./node_modules/.bin/vitest run --maxWorkers=1 --hookTimeout=120000 --testTimeout=60000 BuddyManagementModal.test.tsx IndependentBuddyHost.test.tsx services/__tests__/buddies.test.ts buddies.passive-transport.test.ts IndependentBuddyHost.emotes.test.tsx IndependentBuddyHost.poll-gating.test.tsx BuddyInteraction.test.tsx glossary-terms.test.ts CharacterReactionSettings.test.tsx BuddyShellHost.integration.test.tsx passed 177/177 after switching to ApiError for the client response wrapper. node --test scripts/check-chat-notes-copy.test.mjs passed 20/20, check-chat-notes-copy.mjs --all and origin/dev passed. English avatar settings catalogs match. In apps/extension, CI=true FORCE_BUILD_CHROME=1 node_modules/.bin/playwright test tests/e2e/buddy-independent-setup.spec.ts --grep 'independent Buddy extension' --workers=1 --timeout=180000 passed both fresh and upgraded profiles (build started before the final error adapter change). No live WebUI or emote fixture run. Shared UI lint passed 7032 files, strict tsc and ratchet passed, scoped UI tsc passed. No Python changes for Bandit or separate documentation changes needed.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Use avatar for artwork and character for the reply identity in Chat settings and reactions. Keep server diagnostics out of recovery prompts and preserve saved artwork and workspace defaults when a later step fails.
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
