---
id: TASK-16683
title: Explain selected-source Chat retrieval failures without raw diagnostics (#3132)
status: Done
labels:
- frontend
- accessibility
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Selected-source errors are rendered as Markdown in Chat. Use the shared recovery helper for actionable text and keep technical details out of the reading surface.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Keep provider error text and Markdown out of the selected-source failure reply.
- [x] #2 Distinguish connection failures from source readiness with translated recovery.
- [x] #3 Preserve local-only behavior and propagation for cancellation, scope and HTTP errors.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. Existing selected-source preflight, recovery classification and storage rules are unchanged. Three red cases reproduced provider details, connection advice and empty-result copy. In apps/packages/ui, bunx vitest run --maxWorkers=2 ragMode.sanitization chatModePipeline.provider-recovery service-prompts.test.ts server-error-message.test.ts passed 553 tests across 11 files. After adding cancellation coverage, bunx vitest run --maxWorkers=2 ragMode.sanitization passed 29/29. bunx vitest run --maxWorkers=2 --testTimeout=60000 normalChatMode.history-selection.integration useChatActions.saved-normal.integration ragMode.sanitization -t 'full fresh local RAG|local through actual action|ragMode sanitizer' passed 32 selected tests including 6 integration cases. Isolated Playwright Chromium at 320px used real preflight, English resources and Markdown with simulated retrieval. Confirmed distinct empty, offline and failed replies, zero links, no raw code and no horizontal overflow. Three English keys matched across clients. node scripts/check-chat-notes-copy.mjs --all and git diff --check passed. In apps/tldw-frontend, node scripts/check-shared-hooks.mjs passed 7018 files with 0 failures, scoped TypeScript and tsc -p tsconfig.strict.json passed, node scripts/check-strict-ts-ratchet.mjs passed 30 files. No native screen reader session. No Python changes for Bandit.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Explain a failed connection, an unavailable source or a search with no evidence while keeping provider text in diagnostic metadata only. The question stays local and is excluded from subsequent prompts.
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
