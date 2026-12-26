---
id: TASK-16470
title: 'Fix the eight deferred minors from the chat composer Tools redesign and reconcile
  with #3071'
status: Done
labels:
- frontend
- chat
- review
references:
- apps/packages/ui/src/hooks/chat/usePromptPersistence.ts
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
PR #5483 fixes the eight minors deferred by the final review of #5048 (stored prompt hydration, Compare from the picker, chat-level settings leaking to other pages, default instructions saving, Tools row loading/a11y gaps, malformed or briefly unreadable chat records, a real-loader integration test, unrun e2e specs). Dev moved under it: #3071 made /chat ignore the stored system prompt in both directions, which the redesign spec wants (a new chat starts from the default prompt), so the merge takes that and drops the saved-chat-only guard. ADR required: no — keeps the existing per-chat storage and ownership model.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Each of the eight minors has a test that failed before its fix
- [x] #2 Merge with dev keeps #3071's prompt isolation and the branch's retry and record checks, with both sides' tests passing
- [x] #3 Frontend gates, type check and a live browser check of the final commit pass
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Merged origin/dev (a7ecd7b4345 #3071 and later). usePromptPersistence takes dev's version: /chat ignores the stored prompt for drafts too, as the spec says (a new chat starts from the default prompt); the old 'still restores into a new draft' test is replaced and fails on the pre-merge code. useChatToolState keeps the branch's version (retry, record checks, merge of pending edits), which covers everything dev's copy did. Gates: check-shared-hooks 0 failures; strict tsc 0; strict ratchet 13 new files pass; tsc 69 = dev's 69, identical set; 15 targeted Vitest files 357/357.
Verified on 0a621f2ca8f. Broad Vitest (Playground, hooks/chat, store, utils, Settings, Prompt; 645 files): the 12 files with failures fail the same 14 tests on origin/dev when run alone. Production build:dev against a backend from the same commit with CI's UX Smoke Gate env and the mock OpenAI server: composer-calm + chat-tool-approval-parity 20/20; chat-cockpit.real-server 20 passed, the same 4 character/persona/MCP-arrival failures as dev. Live browser check (scratch Playwright, real backend): Settings default saved without blur and sent by a new chat; a chat's own instructions sent, kept across New chat, reopen, in-app navigation away from /chat and reload; two simulated IndexedDB read failures retried to the right values; persistent failures left the stored record untouched and recovered.
2026-12-15, second reconciliation. A Codex session pushed 3c44a64c595 to the PR (its own dev merge plus TASK-16455 fixes: Prompts 'Use in chat' survives an active model scope via pendingChatPrompt, and a visible warning after tool-state reads keep failing). Merged it into the verified merge (4612370320d), then merged dev 77931ed441b (13a82fdc6db). Decision: usePromptPersistence stays as dev has it (#3071): an empty new /chat draft does not restore the last browser-stored library prompt; spec line 136 says a new chat starts from the default. Codex's version, which restored it, was not taken. useChatToolState takes Codex's version (the branch's plus the failure flag). Owner waived the human-written Change summary for this PR. Verification on 13a82fdc6db: check-shared-hooks 0 failures; strict tsc 0 errors; strict ratchet passes; UI tsc 69 errors, identical to the dev baseline list; vitest 278/278 across the 16 test files the branch and 3c44a64c595 touch; live UAT on a production build_dev build against the real backend + mock provider passes, including the Prompts handoff with a model selected (instructions arrive, are sent, and New chat drops them) and the on-screen warning while reads fail (gone after recovery, record not overwritten).
Wide vitest sweep on 13a82fdc6db (src/store, src/hooks/chat, Option/Prompt, Option/Playground, Option/Settings, chat-tool-state): 6,795 passed, 32 failed in 9 files. Run alone, the same 32 fail; the same 9 files on dev cdf2a8b8b4d fail the same 32 tests by name.
Renumbered from TASK-16456 on 2026-12-15: PR #5694 filed a different TASK-16456 (SSO email linking) a day earlier. Commits on this branch before the renumber still say TASK-16456.
Reconciled #5483 with #5703 on b57e919e07c. Preserved the tool read warning and all three composer labels alongside the Buddy entries in both the nested and extension locales. Parsed both files and checked every leaf against both parents. All 23 existing catalog differences remain unchanged. Only the two catalogs intersected. The application and test files from #5483 match the tested f1db14c80ca revision. All 156 tests in nine suites passed with #5735, which has now merged. The earlier wider run had 32 failures also reproduced by name on dev. No Python changed over dev for Bandit. The existing composer plan and tests cover this translation reconciliation. No architecture change.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Fixed the eight deferred minors from #5048, each with a test that failed first, and merged dev under #3071's prompt isolation, which matches the spec: a new /chat draft starts from the default prompt, not the last one used.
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
