---
id: TASK-16845
title: Announce Chat document generation and side-panel image outcomes (#3132)
status: Done
labels:
- frontend
- accessibility
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Use shared live announcements for document and image feedback. Avoid stale or repeated background job feedback and provide plain recovery for generator failures.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Document actions and side-panel image outcomes announce the visible result once at the correct priority.
- [x] #2 Report terminal job transitions once, without replaying old failures or publishing after a chat switch. Keep raw errors out of alerts.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. Reuses the existing shared live announcer, clipboard-independent image handling and request recovery. bunx vitest run --maxWorkers=1 DocumentGeneratorDrawer Sidepanel/Chat/__tests__/form. useComposerAttachments useAntdMessage codeql-source-contracts passed 232 tests in 22 files. Shared UI lint, strict TypeScript and ratchet, scoped TypeScript, copy lint and five tests, and diff checks passed. Bandit found no Python on touched paths. Playwright Chrome at 320 and 1024 tested the mounted drawer with simulated job responses and the composer callbacks with real image decoding. Verified one announcement per result, finished jobs skipped, raw errors hidden, unsupported ZIP and corrupt PNG rejected and valid PNG accepted.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Document jobs announce completion, cancellation and safe failure details without repeating completed work or publishing into another chat. Side-panel image feedback covers unsupported and undecodable files and confirms the accepted filename.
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
