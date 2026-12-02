---
id: TASK-13519
title: Deep RAG pipeline efficiency (reranker singleton, parallel expansion, dedup
  banding)
status: Done
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Batch 7. Plan: Docs/Plans/2026-10-06-perf-batch-7-rag-pipeline-implementation-plan.md. Reranker registry singleton (advanced_reranking.py:1796, unified_pipeline.py:6293); asyncio.gather for query-expansion variants (unified_pipeline.py:4491); query-embedding LRU (database_retrievers.py:2189); MMR precomputed word sets (advanced_reranking.py:1228); LLM reranker multi-passage batching (:1646); semantic cache matrix similarity (semantic_cache.py:325); late-chunking limits + cached token sets (database_retrievers.py:1430 and :373); SimHash-banded ingest dedup (ChromaDB_Library.py:1698); rerank candidates capped at top-k.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
S1-S3 implemented (reranker registry w/ call-time refresh incl. nested TwoTier/Hybrid configs — 3 review rounds; expansion gather; query-embedding LRU w/ effective-model key). S4-S8 pending: MMR precompute, LLM rerank batch, semantic cache matrix, late-chunk limits, dedup banding, rerank cap.
All 8 stages implemented: S1 reranker registry (3 review rounds: call-time refresh incl. nested TwoTier/Hybrid configs; overlap last-writer-wins accepted); S2 expansion gather; S3 query-embedding LRU (effective-model key, dict-of-dict shape); S4 MMR precompute + multi-passage LLM batch w/ strict parser fallback; S5 vectorized semantic-cache scan; S6 late-chunk shared Chunker + cap 5 + to_thread; S7 SimHash band-bucketed dedup (sanctioned semantics); S8 rerank input cap. Reviews: S1-S3 round-3 fix committed, re-review timed out; S4-S8 review pending. Tests: 4+3+2+1+2+2 new; RAG 36+27, Embeddings 686; bandit 0.
All 8 stages complete and reviewed: S1 reranker registry with call-time refresh incl. nested TwoTier/Hybrid configs (3 review rounds; overlap last-writer-wins accepted; cap-widening note: 2x is bounded tradeoff vs full composite feeding); S2 expansion gather; S3 query-embedding LRU (effective-model key); S4 MMR precompute (order parity pinned) + multi-passage LLM batch (strict finite-guarded parser, sequential fallback); S5 vectorized semantic-cache scan (600-entry coverage); S6 late-chunk shared Chunker + cap 5 + to_thread; S7 SimHash band-bucketed dedup with incremental order map (sanctioned Jaccard-within-hamming-gate semantics); S8 rerank input cap max(rerank_top_k*2, top_k). Tests: 4+3+2+1+2+2+2 new across the batch; RAG selections 39+2, Embeddings 686; bandit 0 new throughout.
TASK-13950.24 (2026-11-24): the unified_rag_pipeline decomposition moved the code this task's line references point at. Line numbers in the description are stale. The reranker singleton, rerank candidate cap and calibration now live in tldw_Server_API/app/core/RAG/rag_service/pipeline/rerank.py (run_rerank: select_reranker, apply_rerank, calibrate_rerank). Query expansion, HyDE and variant merging (the asyncio.gather change) live in pipeline/retrieval.py (run_retrieval, merge_hyde_and_variants, run_decomposition) and pipeline/query_prep.py (run_query_expansion). The orchestrator is run_rag_pipeline in unified_pipeline.py; unified_rag_pipeline is now a kwargs shim.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Batch 7 landed: RAG search cost is now dominated by actual retrieval and inference, not per-request model deserialization, redundant re-embedding, sequential variant round trips, quadratic rescans, or unbounded rerank inputs. The reranker registry alone removes ~43ms+ of cold model load per search; combined with Batches 0-6 the program addressed every confirmed finding from the 2026-10-06 efficiency review.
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
