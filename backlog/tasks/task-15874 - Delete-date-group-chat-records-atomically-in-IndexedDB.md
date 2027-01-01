---
id: TASK-15874
title: Delete date-group chat records atomically in IndexedDB
status: Done
labels:
- webui
- chat
- storage
references:
- TASK-15723.412
- TASK-15747
- https://github.com/rmusser01/tldw_server/pull/3758
- Docs/ADR/049-chat-history-selection-ownership.md
- https://github.com/rmusser01/tldw_server/pull/3840
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Address the residual TASK-15723.412 range deletion reproduced by TASK-15747. A second history with an outstanding settings save or a failed write can leave the first history and its attachments deleted.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 A selected local chat group commits as one IndexedDB transaction across histories, messages, search tokens, comparison state and attachments, or preserves every selected row.
- [x] #2 Preserve date and pin selection, keep unrelated rows intact and use existing migration ownership checks for retained extension data.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. ADR-049 governs local chat selection and ownership. Use the existing Dexie schema and legacy-storage lock. Plan: reproduce interruption on the second selected history, group selection and local writes in one transaction, then verify current and migrated histories. The date-group UI remains disabled.
On unmodified dev, two isolated Chromium cases showed the first selected chat, messages, tokens, comparisons and attachment disappearing when the second could not be deleted. A success control passed. On the fix all three native Chromium cases pass, including pin and date boundaries, unknown groups, document contents, retrieval metadata and unrelated rows. 600 Dexie and on-device tests passed in 35 files, including undo, single deletion, full clear, migration locks and group retry. Scoped ESLint and whitespace checks passed. All code changes are TypeScript; Bandit cannot parse this scope.
Historical Chrome storage and IndexedDB have independent commits. The extension can erase an earlier retained source before a subsequent browser-storage failure. The canonical IndexedDB group is then intact and retry revalidates each source receipt before cleanup. A migration test exercises that exact case. The grouped UI remains disabled; it exposes no undo entry point. Supported single and full-clear behavior and existing undo operations are preserved.
Combined WebUI typechecking identified TS2352 in the new Playwright fixture lookup. The browser tests passed at runtime. Align the injected storage lookup with the test harness and rerun the typecheck and three Chromium cases.
The Playwright page now checks that the injected history API is present before using it. Full WebUI TypeScript and scoped ESLint passed with the updated fixture. All three native Chromium IndexedDB workflows passed again, including interrupted deletion and successful group deletion.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Date ranges are selected under a single IndexedDB write transaction. All selected settings guards are checked before writes, then all five owning stores commit together. Verified by native Chromium with both pending writes and injected storage failures. Retained extension-source cleanup is independently committed and retryable.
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
