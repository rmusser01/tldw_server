---
id: TASK-15740
title: Classify Quick Ingest duplicates once per queue revision
status: Done
labels:
- webui
- ingestion
- performance
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Large pasted batches repeatedly copy queue prefixes and normalize both URLs on each candidate comparison. Use the existing canonicalizer and one ordered classification for queue rows, eligibility and retry decisions.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 500 and 1,000 unique URLs take proportional work and retain order and canonical duplicate behavior.
- [x] #2 File name and size, playlist skip and overwrite, explicit process-again, invalid/unselected rows and removing the first copy preserve their queue behavior.
- [x] #3 Wizard render, review and processing callers use the same eligibility results without rescanning the queue per row.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Source finding TASK-15723.123 in PR #3732. On dev 0cb8fe10 the per-addition validator has moved into shared queue eligibility; the existing helper still copies each prefix and repeatedly canonicalizes. ADR assessment: existing Quick Ingest contracts apply. This is an in-memory queue projection; it changes no persistence or API rule.
The current-dev queue canonicalized 500 unique links 249,500 times and 1,000 links 999,000 times. Both mounted wizard layouts normalized a 32-link paste 1,984 times. All four cases failed before the fix; the same inputs now require 500, 1,000, 32 and 32 canonicalizations. Compared exclusion reasons, eligible order and retry identity with unchanged dev across 3,000 mixed queues including repeated row objects, playlist policy, explicit reprocessing, file metadata and equivalent URLs.
The final 37 Quick Ingest suites passed 794 of 794 tests, including the mounted source step in both layouts. Scoped TypeScript passed, the touched ESLint output matched dev with one pre-existing warning, and Backlog normalization, unique IDs and diff checks passed. Bandit is inapplicable to the changed TypeScript. The supported input formats and HTTP requests remain the same.
Implementation and verification are available in PR https://github.com/rmusser01/tldw_server/pull/3752 against dev.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Quick Ingest computes the duplicate reason and eligible queue in order with one canonicalization per participating URL. Source rows, review, processing and retry reuse the same classification within each queue revision.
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
