---
id: TASK-16911
title: 'Wave 12b: settle selected Chat history for Sync owners'
status: Done
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Implement decisions 37, 45, 48-50 for #3182 and #3107 per Docs/Development/2026-11-12-ux-burndown/wave12b-12c-scope.md.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Native Chat inputs and settled rows publish transactionally on SQLite and PostgreSQL without bypassing owner or scope guards
- [x] #2 Saved context capability preserves system and excludes errors with older-server fallback
- [x] #3 Document CM-04 sources design and validate API contract and regression tests
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. Follow ADR-049, ADR-034 and ADR-312; reuse selection proofs, outbox and existing access controls without new persistence or ownership rules. Plan IMPLEMENTATION_PLAN_wave12b_selected_chat.md.
Implemented decisions 37, 45 and 48-50 from Docs/Development/2026-11-12-ux-burndown/wave12b-12c-scope.md. Use the existing outbox transaction for the complete admitted chain and each settlement. Preserve the durable-turn ledger, linked-document and workspace exclusions. Saved rows require an explicit capability on the client. CM-04 source metadata remains a design proposal only in Docs/Design/2026-12-xx-cm04-sources-at-server-settlement.md. This is not the scheduled sweep fix in #5915 or all of #3107.
Red/green: captured Sync refusal, document-link omission and late attachment at drain, dropped or duplicated system instructions, Continue using a diagnostic prefix and string metadata. Reviewed fixes. 25 API/guard tests, 10 action/document cases and 52 final prompt tests passed; separate 53-case prompt and truncation check included both stores. Counts overlap. 200 Vitest tests passed. OpenAPI fingerprint and drift check passed. Shared lint, strict boundary and cycle checks passed. Standalone package-wide TypeScript check failed on dependencies and unrelated test diagnostics; all seven changed TS files passed a focused compiler check. Initial WebUI check could not resolve sibling Playwright imports. Initial mypy diff reported optional IDs and untyped settlement. Remaining verification in progress.
Final verification: the seven-module integration run (started before the final prompt and missing-ID changes) completed with 325 passed, 8 failed, 0 skips. All eight had the wrong test expectation for user text parts, corrected to the actual structured content. All eight matched passing IDs in the 52-case prompt run. The 50 two-device, 91 completion-save, 13 PostgreSQL contract and 63 drain tests passed in the broad run. Added missing-ID rollback (red before guard), typed settlement, then 12 focused transaction cases passed on SQLite and restricted PostgreSQL including streaming, order, rollback and truncation. Across overlapping reports 373 distinct pytest IDs passed, not a single fresh integrated run. No real provider or browser acceptance performed.
WebUI tsc passed after aligning cached Playwright and Axe packages with the lockfile in this isolated worktree; the intermediate mixed-version check failed. No tracked dependency changes. mypy ratchet passed (11 files, no new findings), Ruff ratchet and syntax passed. Bandit raw exit 1: test assertions B101 plus two inherited B608 in conversation_store.py, no new production findings, no scanner errors. Rechecked changed Python files after the metadata and ID guards. No full-repo or hosted qualification. Remaining follow-up: source design owner review, Wave 12c and integration after #5915.
Renumbered before publication because #5916 holds TASK-16909. No application or test changes. Fresh publication checks at 7d56be634e9: all 75 selected backend tests passed, including restricted PostgreSQL and SQLite; 198 tests passed across all three changed Vitest files.
2027-01-01: Resolve #5917 against dev 05e20c3ae81 after disarming. Retain chacha_operation around executor work and both selected-history Sync imports. ADR required: no; existing checkout ownership and settlement rules unchanged. Ruff ratchet (19 files) and Bandit on completion_preparation.py clean of new findings. Python 3.11 collection failed (itertools.batched); Python 3.12 runtime checks in progress with a two-device failure to inspect.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Selected Chat turns for Sync owners now publish their saved input chain and results via existing outbox transactions. Negotiated saved context retains system instructions once, excludes diagnostic replies, and preserves older-server fallback. Keeps private chats excluded and documents proposed source support separately.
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
