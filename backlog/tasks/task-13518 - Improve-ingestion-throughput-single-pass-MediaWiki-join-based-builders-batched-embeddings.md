---
id: TASK-13518
title: Improve ingestion throughput (single-pass MediaWiki, join-based builders, batched
  embeddings)
status: Done
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Batch 6. Plan: Docs/Plans/2026-10-06-perf-batch-6-ingestion-throughput-implementation-plan.md. MediaWiki single-pass count (Media_Wiki.py:1001); hoist ChromaDBManager + buffer page embeddings (:642); += to join in PDF/EPUB/XML/scraped-article builders; HTML single-parse reuse (Upload_Sink.py:1095, Plaintext_Files.py:240); safe_read_file sampled decode (Utils.py:534); contextual chunking bounded concurrency (ChromaDB_Library.py:1015); async embeddings array-input batching (async_embeddings.py:233); sync embeddings sub-batching + pooled session (chat_calls.py:303); sitemap bounded-concurrency scraping + cluster extractor single DOM (Article_Extractor_Lib.py:711, cluster.py:427).
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Progress: S1 (single-pass MediaWiki + shared chroma manager; content-key fix in review), S3 (five += builders -> join, goldens verified), S4 (safe_read_file bounded), S6-async (array-input OpenAI batching; provider-crash/dead-gate/URL-parity fixed in review) complete. Remaining: S2 HTML single-parse, S5 contextual concurrency, S6-sync, S7 sitemap/cluster.
S2 (HTML single-parse + regex rel-injection), S5 (contextual chunking bounded concurrency, order+fallback parity), S7 (sitemap bounded concurrency in URL order; cluster single DOM + Counter scoring; iterparse+minidom sub-items descoped as follow-up) complete and reviewed. Remaining: S6-sync only.
All stages complete: S1 single-pass MediaWiki + shared chroma manager (content-key); S2 HTML single-parse + regex rel-injection; S3 five += builders -> join (goldens byte-identical incl. PDF vs pre-change module); S4 safe_read_file bounded; S5 contextual chunking bounded concurrency (order+fallback parity); S6-async array-input OpenAI batching (provider-crash/dead-gate/URL-parity fixed in review; cache-preserving bypass); S6-sync 2048-item split; S7 sitemap bounded concurrency + cluster single DOM/Counter. Descopes: sitemap iterparse, minidom pretty-print, HF mini-batch, sync token-budget split. Stage tests 8+2+8+1 new; selections green; bandit 0 new throughout. Reviews: 4 dispatched (S1/S3/S4, S6-async x2 rounds, S5+S7, S6-sync), all Approved after fix rounds; 4 review-caught bugs never shipped (None-announcement, id()-keyed cache, non-OpenAI crash, dead cache gate).
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Batch 6 landed: MediaWiki imports are single-pass with one shared vector manager, all five quadratic document builders are join-based with byte-identical outputs, HTML parses once per document, contextual chunking and sitemap scrapes run bounded-concurrent, and embeddings use array-input batches (async) / provider-cap sub-batches (sync) instead of per-text round trips.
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
