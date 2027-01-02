---
id: TASK-16848
title: Explain Quick Chat failures without putting errors in model history (#3132)
status: Done
labels:
- frontend
- accessibility
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Apply Q14 recovery copy to both Quick Chat modes. Keep interruption feedback separate from generated Markdown and later model requests.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Show actionable shared recovery for chat and documentation errors while respecting cancellation and account changes.
- [x] #2 Keep partial answers visible and exclude failure notices from subsequent prompts. Verify the rendered feedback.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. Uses shared request recovery and optional in-memory feedback in the existing Quick Chat transcript. bunx vitest run --maxWorkers=1 useQuickChat. QuickChatHelper/ option-quick-chat-popout.test.tsx server-error-message.test.ts passed 152 tests across 13 files after red regressions. Playwright Chrome mounted the hook, store and message with simulated transport and Markdown at 320/375/768/1024/1920px. Confirmed Docs fallback, rate limit advice, preserved partial text, no raw diagnostics, no resend of failed history and no overflow. Shared UI lint, strict and scoped TS, strict ratchet, copy lint with five tests and git diff --check passed. No touched Python.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Keep localized recovery outside generated content, exclude failed exchanges from later requests, validate pop-out recovery data and avoid rendering incomplete diagrams.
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
