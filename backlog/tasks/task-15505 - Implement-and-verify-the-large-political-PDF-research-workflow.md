---
id: TASK-15505
title: Implement and verify the large political PDF research workflow
status: Done
labels:
- research
- pdf
- ux
- uat
dependencies:
- TASK-15504
references:
- Docs/Design/POLITICAL_PDF_VIP_FIXES_2026_11_15.md
- Docs/Reviews/POLITICAL_PDF_VIP_RETEST_2026_11_15.md
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Implement the approved priority sequence from TASK-15504 for retained originals, page provenance, scoped QA, focused retrieval, complete chapter summaries, portable research and NN/g heuristic tracking. Rerun the same922pagePDF and DeepSeek through ingestion, summaries, cited answers and export.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Implement linked priority fixes with regression coverage and reviewed source provenance
- [x] #2 Complete real PDF and DeepSeek browser walkthrough including chapter coverage and exported research
- [x] #3 Maintain NN/g heuristic and severity ledger with evidence and retest disposition
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
User explicitly approved implementation and end-to-end verification on2026-11-15. Baseline a1ec6cc5d1. This task owns design, implementation plan, integration and UAT; child units own product changes. Preserve unrelated original-checkout work.
Managed worktree /Users/macbook-dev/.codex/worktrees/political-pdf-vip-fixes/tldw_server2 on codex/political-pdf-vip-fixes. Three parallel implementation units own provenance, scoped RAG and chapter Jobs; coordinator owns cited-page review/export. Plan and NN/g severity ledger created. ADR assessment: no new ADR; extend existing owners under ADR-003,007,065.
Final verification: integrated frontend TypeScript exit0; all29 changed production Python files Bandit0; focused regressions and independent reviews pass. Full repository suite, vector retrieval, participant usability study and full accessibility conformance not run. Final report records quality failures and all limits. Completed task plan removed per repository policy; durable design/retest evidence retained.
2026-12-31, merge with dev (c4ec8cc8a31): the number check's second answer now gets numbered passages with page locations like the first one, on both retry paths. A knowledge strip is cited with its own page instead of the first page of its passage, and without a page when a passage has several pages and the strip cannot be placed. Duplicate key in the golden file and an unneeded size exception removed.
2026-12-31, second answer of the number check: taken over from PR 5991 (TASK-17848) with numbered passages. The second answer replaces the first only together with its documents, citations and provider, and only once its sources can be cited. If the call fails, reaches the limit or returns a blank or canned text, the first answer and its documents stay.
2026-12-31, last review of the number check's second answer: the citation list covers all five numbered passages even with a smaller result limit; the extra search stays inside the selected media; a passage found again keeps its page; an addition outside the prompt no longer triggers a second answer; a moderation refusal keeps the first answer; and the groundedness and claim checks run again for the second answer.
2027-01-02: merged dev (af4a0d558f8). One text conflict: the shared info notification mock in the role-play form suite. The Opus review found a clash without a conflict: dev's new full-text translator (#5585) reads every bracket as a group and an ampersand as PostgreSQL syntax, so deliberate chunk searches such as Clean Air Act (1990) penalties found nothing. Fixed in the retriever with _explicit_sqlite_fts_query; the shared translator is unchanged and still needs its own fix on dev.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Implemented prioritized PDF research fixes and completed the same-PDF/DeepSeek desktop walkthrough, including fresh ingestion, all 30 selected chapter summaries, individual cited QA, evidence review, Notes/text export and completed ZIP roundtrip. Maintained 43 NN/g findings with severity, evidence and retest disposition. Exact provenance passes; overview/comparison semantic errors remain TASK-15505.6 and mobile/draft feedback remains TASK-15505.5. Temporary credentials and services removed; no pending isolated jobs. Full report: Docs/Reviews/POLITICAL_PDF_VIP_RETEST_2026_11_15.md.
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
