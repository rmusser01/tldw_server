---
id: TASK-17810
title: Show read-only claim ledger in Research Studio
status: Done
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Implement Phase 1 of TASK-16534 (af3b9e67d06, Docs/superpowers/plans/2026-12-17-research-workspace-evidence-and-interactive-briefs.md). Verify the real response shape, preserve coverage and safe passage access.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Reproduce nested verification data and normalize legacy and current reports.
- [x] #2 Read-only owner ledger shows honest coverage and evidence, navigation and safe failure diagnostics.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. Docs/ADR/145-research-workspace-calm-ia-evidence-integrity-and-server-first-persistence.md and ADR-165/166 govern the current UI. No new authority or Sync fields. Manual open PR and dev ID check 16533, local planning task 16534.
L1–L3 on origin/dev f34f2c70ebe. Confirmed with the real serializer that claim_verification.report.claims is nested and unitResults provides the ID join. The original detail failed the nested text regression. Extended existing Studio table, detail, evidence drawer and error handling, documented in Docs/Guides/Research_Workspace_Claim_Ledger.md. No API, publication, review authority or Sync changes.
Passed 101 Vitest checks across five suites and 25 Python verifier tests. Additional smoke test used the real verifier with a fake engine, Studio draft codec, temporary SQLite workspace database, close and reopen, and Studio decoder. Row one retained exact text, ID and complete coverage. TypeScript diagnostics were clean for 12 touched files and strict checks passed for both new files. ESLint baseline unchanged. Ruff passed and Bandit found no new issues.
Isolated headless Chromium on Apple M5 Max with 500 synthetic rows, 30 alternating search interactions and two animation frames per interaction. p95 41.7 ms at 360 px and 42.5 ms at 1440 px. Keyboard focus reached row 500 from a filtered table at both widths. Added full-route Playwright coverage to research-workspace.spec.ts. Next.js did not finish route compilation in the local run, so full-route browser assertions remain unverified.
Local fast CI passed on f34f2c70ebe, including changed tests and static lint. Frontend strict project type check passed. Shared UI lint checked 6,987 files with zero failures.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Phase 1 exposes the existing nested verifier results for standard owner Studio tables. Search, filter and locate checked rows, open only authorized workspace previews, see incomplete coverage and inspect rejected drafts without adding review writes. Full-route browser verification remains outstanding due to the local Next.js compilation timeout.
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
