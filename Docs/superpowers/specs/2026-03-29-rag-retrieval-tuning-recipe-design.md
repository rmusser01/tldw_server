# RAG Retrieval Tuning Recipe Design

## Summary

This design introduces a new evaluation recipe, `RAG Retrieval Tuning`, for comparing retrieval and indexing configurations against a specific data corpus or media collection inside tldw.

The recipe is intentionally retrieval-focused. Its job is to answer:

- which retrieval setup works best for this corpus
- whether the best setup changes at media-level versus chunk-level relevance
- which candidate is the best overall, best quality, best cheap, and best local option

The recipe should support both:

- `labeled` mode, where users provide queries plus relevance targets
- `weak-supervision` mode, where the system bootstraps queries and provisional relevance judgments, then reserves a human review sample

The primary user path should optimize around already-ingested tldw media collections, while still supporting standalone dataset snapshots for reproducibility and offline workflows.

This recipe should be the first half of a future two-recipe RAG family:

- `RAG Retrieval Tuning`
- `RAG Answer Quality`

The first version explicitly does not try to solve both at once.

## Goals

- Give users a corpus-specific way to tune retrieval for RAG without requiring deep eval expertise.
- Keep the recipe aligned with the new recipe framework and shared WebUI wizard.
- Support both media-level and chunk-level relevance targets as first-class options.
- Support both manually supplied candidates and a bounded auto-generated tuning sweep.
- Work with both labeled datasets and weakly supervised datasets.
- Make already-ingested media collections the primary happy path.
- Produce recommendation-first reports with confidence and failure examples.
- Preserve reproducibility through dataset snapshots, normalized candidate configs, and stored artifacts.

## Non-Goals

- Evaluating end-to-end answer quality and generation faithfulness in V1.
- Building a general hyperparameter search engine for retrieval.
- Running a large blind sweep across many unrelated knobs without explainability.
- Treating weak labels or judge outputs as trustworthy by default without review.
- Replacing the existing unified RAG evaluator or existing recipe framework abstractions.

## Current State

### Existing Recipe Foundation

The recipe framework already has:

- a built-in recipe registry under `tldw_Server_API/app/core/Evaluations/recipes/registry.py`
- concrete recipes for `embeddings_model_selection` and `summarization_quality`
- recipe run persistence, Jobs execution, CLI support, launch readiness, and report fetching
- a shared `Recipes` tab in the WebUI with guided controls and advanced JSON fallback

This means the new RAG recipe should be added as another built-in recipe rather than a parallel subsystem.

### Existing RAG Evaluation Capability

The backend already includes a standalone RAG evaluator in:

- `tldw_Server_API/app/core/Evaluations/rag_evaluator.py`
- `tldw_Server_API/app/core/Evaluations/unified_evaluation_service.py`

That evaluator is useful for scoring a single `query + contexts + response (+ optional ground truth)` tuple, but it is not a retrieval tuning workflow. It should remain available for future answer-quality recipes, while the new recipe focuses on retrieval and indexing quality.

### Skill Review Takeaways

Before finalizing this design, the following external eval skills were installed and reviewed from `hamelsmu/evals-skills`:

- `evaluate-rag`
- `generate-synthetic-data`
- `eval-audit`
- `validate-evaluator`
- `write-judge-prompt`
- `error-analysis`
- `build-review-interface`

The most important design constraints reinforced by those skills are:

- separate retrieval evaluation from generation evaluation
- optimize first-pass retrieval primarily for `Recall@k`
- use `Precision@k`, `MRR`, and `NDCG@k` as complementary ranking metrics
- prefer real queries and traces over synthetic data when available
- use synthetic data to fill gaps, not to replace real corpus behavior
- treat weak-label judges as untrusted until validated against human labels
- reserve human review as a first-class part of weak-supervision workflows

## Requirements Confirmed With User

- The recipe should tune the RAG system against a specific corpus or media collection.
- The V1 goal is retrieval pipeline tuning, not end-to-end answer quality.
- The recipe should support both labeled and weak-supervision modes, defaulting to labeled when available and weak supervision otherwise.
- Competing candidates should support both manual configuration and auto-generated sweeps, with a small auto-generated sweep as the default path.
- Both media-level and chunk-level relevance should be supported from day one.
- The corpus should support both already-ingested tldw media and standalone dataset snapshots, with the primary path optimized around ingested media collections.

## Approaches Considered

### Approach 1: Retrieval Tuning Recipe

Compare retrieval and indexing candidates on a shared query set using relevance targets and retrieval metrics.

Pros:

- Directly answers the user’s corpus-specific tuning question
- Keeps the signal focused and reproducible
- Cheaper and less noisy than generation-inclusive evals
- Fits the installed `evaluate-rag` guidance well

Cons:

- Does not directly measure final answer quality
- Requires a second recipe later for generation-quality assurance

### Approach 2: Full RAG Configuration Recipe

Compare indexing, retrieval, and generation together in one recipe.

Pros:

- More end-to-end in principle
- Easier to market as “RAG quality”

Cons:

- Generation variance can hide retrieval problems
- Harder for users to debug and interpret
- More expensive and less reproducible

### Approach 3: Two-Recipe Family

Make `RAG Retrieval Tuning` the first recipe, then add a later `RAG Answer Quality` recipe that consumes strong retrieval candidates.

Pros:

- Keeps each recipe focused and understandable
- Maps well to how RAG systems are actually debugged
- Allows answer-quality evaluation to reuse retrieval winners later

Cons:

- Requires users to understand that retrieval tuning and answer evaluation are separate tasks

## Recommendation

Use Approach 3 and implement the retrieval half first.

The new recipe should be `RAG Retrieval Tuning`, focused on retrieval and indexing quality against a specific corpus. Future answer-quality evaluation should be a separate recipe, not mixed into this one.

## Proposed Architecture

### Recipe Purpose

The recipe should compare candidate retrieval configurations against one corpus and produce recommendation slots such as:

- `best_overall`
- `best_quality`
- `best_cheap`
- `best_local`

The recipe should not require users to understand ranking metrics up front. The beginner question should be closer to:

- “Which retrieval setup should I use for this collection?”

### Corpus Sources

The recipe should support two corpus source modes:

1. `Ingested corpus` as the primary path
   - selected by explicit source-qualified ids
   - V1 should support `media_db` and `notes`

2. `Dataset snapshot` as a secondary path
   - uploaded or referenced snapshot containing the benchmark payload

The report should always persist the effective corpus scope so a run remains reproducible even if the live collection changes later.

For V1, the corpus scope should live at the run level, not the per-sample level. The primary run-level corpus selector should conceptually support:

- `sources`: limited to `media_db` and `notes` in V1
- `media_ids`: optional explicit media selection
- `note_ids`: optional explicit note selection
- optional retrieval filters where already supported by the RAG request surface

For ingested-corpus runs, persisting scope alone is not sufficient. The recipe should also persist:

- a stable corpus snapshot reference where feasible
- a dataset or corpus content hash
- the effective media id set used at execution time

Recipe runs must not rely on a mutable live collection definition as the sole source of truth for later report interpretation or rerun reuse.

“Saved collections” should not be part of V1 unless there is a real server-backed corpus abstraction that can represent both media and notes. The current repo uses “collection” for multiple unrelated concepts, so the safe first version is explicit run-level source selection across `media_db` and `notes`.

### Supervision Modes

The recipe should support:

- `labeled`
- `weak_supervision`

#### Labeled Mode

Users provide queries plus one or both of:

- `relevant_media_ids`
- `relevant_note_ids`
- `relevant_chunk_ids`

This is the preferred mode when users already know what the retriever should find.

#### Weak-Supervision Mode

The system bootstraps:

- candidate queries
- provisional media-level and/or chunk-level relevance judgments
- a reserved human review slice

The weak-supervision flow should follow these rules:

- prefer real queries and traces if they exist
- use synthetic query generation only to fill coverage gaps
- use dimension-based generation instead of generic freeform prompting
- reserve a human review sample in every run
- explicitly lower confidence when labels are synthetic or judge-derived

The recipe should also define a concrete source precedence for weak-supervision inputs:

1. user-supplied queries
2. existing product queries or traces, if the product exposes them safely for this workflow
3. synthetic query generation to fill the remaining coverage gaps

### Dataset Contract

The recipe should use the existing recipe framework pattern of a common envelope plus task-specific payload.

Each retrieval sample should conceptually include:

- `sample_id`
- `query`
- `targets`
- `metadata`

`targets` should support:

- `relevant_media_ids`
- `relevant_note_ids`
- `relevant_chunk_ids` only when chunk ids are stable for the candidate set being compared
- canonical passage/span targets for chunking-sensitive comparisons, such as `source + record_id + character/token offsets`
- optional graded relevance values for media-, note-, and chunk-level targets

This allows several valid dataset shapes:

- media-level only
- note-level only
- chunk-level only
- both
- weak-supervision with missing targets initially

Chunk-level labels need an additional rule:

- if the candidate sweep changes chunking, overlap, or chunk boundary logic, chunk-level gold labels must not depend on ephemeral chunk ids alone
- chunk-level evaluation in those runs should use canonical passage/span targets that can be remapped into each candidate’s chunk space
- if canonical span targets are unavailable, chunk-level evaluation must be disabled for chunking-changing comparisons or constrained to a fixed indexing baseline

V1 should support both binary and graded relevance, but it must define the semantics up front:

- media-, note-, and chunk-level targets may carry either binary relevance or graded relevance on a shared bounded scale
- the implementation plan should pick one bounded graded scale for V1 and document it explicitly
- if both binary and graded labels are allowed in the same schema, normalization rules must be explicit before scoring
- chunk-level relevance does not automatically imply media- or note-level relevance unless that rule is stated in the dataset contract
- report aggregation must define how multiple relevant chunks for one media or note item roll up into media-/note-level scores

### Candidate Model

Candidate configs should normalize into two layers:

1. `indexing_config`
   - chunking strategy
   - chunk size
   - overlap
   - heading/title augmentation flags if supported
   - embedding model
   - optional reranker model

2. `retrieval_config`
   - search mode
   - `top_k`
   - `hybrid_alpha`
   - filters
   - reranker enabled/disabled plus params

This separation matters because some candidate changes require a fresh index while others can reuse the same index.

The recipe should distinguish explicitly between:

- `retrieval_only` candidate changes that can reuse an index
- `index_affecting` candidate changes that require a separate materialized index

Recipe execution must never overwrite or mutate the live serving index used by normal product retrieval. Candidate indexes should be isolated artifacts keyed by:

- corpus snapshot or dataset content hash
- normalized indexing config hash
- user id / tenant scope
- recipe run or reusable artifact id

The Jobs worker resolves the base from the job owner's serving stores. A fixed Media vector or hybrid candidate requires its existing Media collection. Fixed Notes uses the serving text retriever, including its selected-note behavior. Each persisted candidate index plan records the actual mode per source in `source_modes` and distinguishes `owner_base` from `attempt_snapshot`.

On first rebuild, the worker copies active, selected Media and Notes into private temporary SQLite storage. It reads each owner's SQLite source under a read transaction, or reads the shared PostgreSQL content database in a repeatable-read transaction scoped to that owner. The baseline and compact presets use 256 words with 32 words of overlap and 96 with 12, respectively. Each body passage retains its original record identity and half-open character offsets. A record with only a title contributes one searchable passage and embeds its title without claiming a span in the body. Rebuilt candidates search the private FTS5 index, an in-process Chroma collection using the configured embedder, or both. Hybrid retrieval combines the word and vector rankings using the requested weight. At weights zero and one the worker runs only the lexical or vector stage, respectively. A candidate sweep with fresh chunk boundaries requires record or span judgments. Opaque serving chunk IDs are accepted only when every candidate uses the serving index.

Candidates with the same index signature share one build within an attempt. The index key in the report identifies that plan, and `materialized_chunks` gives its actual passage count. A fresh attempt reads a fresh source snapshot. The worker closes temporary files and removes its own Chroma collections on success or failure, and neither resource survives process termination. A successful search against an empty rebuilt corpus returns zero hits.

The supported V1 candidate surface should be explicitly whitelisted rather than inferred from the full RAG API. The first implementation should choose a small supported subset such as:

- one chunking preset axis
- `top_k`
- `hybrid_alpha`
- `enable_reranking`
- a restricted `reranking_strategy` subset
- `rerank_top_k`
- a narrow set of already-supported filters

Other RAG controls should remain out of scope until the recipe proves out.

### Candidate Creation

The recipe should support both:

- `auto_sweep`
- `manual_candidates`

Default path:

- build a small bounded sweep from a base config
- vary only a few explainable knobs
- keep the number of candidates intentionally small

Examples of safe auto-sweep axes:

- `top_k`
- `hybrid_alpha`
- reranker on/off
- one or two chunking presets

The system should not default to large unbounded tuning grids.

The default sweep should also have an explicit budget envelope, for example:

- a maximum candidate count
- a maximum number of index-affecting candidates
- a maximum number of expensive hosted reranker or embedding combinations

The UI should communicate that the recommended sweep is intentionally small and diagnostic, not exhaustive.

### Execution Flow

Recommended execution flow:

1. resolve corpus scope
2. validate dataset mode and target completeness
3. generate or normalize candidate configs
4. materialize indexes only for candidates whose indexing config differs
5. run retrieval for every query/candidate pair
6. capture retrieved media ids, retrieved chunk ids, ranks, scores, and latency
7. compute media-level and chunk-level metrics separately
8. if reranking is enabled, compute first-pass retrieval metrics separately from post-rerank metrics
9. combine into recommendation slots and confidence summary
10. reserve or present review samples where required

The execution path should stay retrieval-only in V1. It should not call answer generation for the main scoring loop.

### Scoring Framework

Primary metrics:

- first-pass `Recall@k`
- post-rerank `MRR`
- post-rerank `NDCG@k`
- post-rerank `Precision@k` when labels support it

Secondary metrics:

- median and p95 retrieval latency
- indexing/build time when indexing changes are part of the candidate
- storage/index footprint when available
- estimated hosted cost where relevant

The recipe should compute:

- `media_relevance_score`
- `chunk_relevance_score`
- `first_pass_recall_score`
- `post_rerank_quality_score`
- `retrieval_quality_score`
- `overall_score`

The default weighting should be configurable, but the report should keep media-level and chunk-level performance visible rather than collapsing them too early.

If a candidate includes reranking, the report should show at least two stages:

- pre-rerank retrieval coverage
- post-rerank ranking quality

This prevents reranking gains from hiding a degraded first-pass retriever.

If only one relevance level exists in the dataset, the scoring model should degrade cleanly to that level.

Live tuning runs resolve the scoped owner's media, notes and vector identity together and disable generation and retrieval caching. Each query records the ordered identities and character offsets at first-pass retrieval and final evidence selection, up to the candidate's respective cutoffs. An observed empty list has zero hits. A run that cannot observe the first pass or encounters a pipeline error records a Jobs failure. This evaluation-only capture does not require the HTTP debug response or persist document bodies, titles, or paths.

### Hard Gates

Candidates should be disqualified or heavily penalized for:

- frequent empty retrievals
- catastrophic regressions in one relevance level
- latency beyond configured caps
- invalid or incomplete retrieval outputs

Hard gates should be explicit in the report so users understand why a candidate did not win.

### Confidence Model

Confidence should be derived from:

- sample count
- spread between candidates
- winner margin
- weak-label versus labeled mode
- agreement between weak labels and reviewed samples, when available

Weak-supervision runs should carry lower default confidence than labeled runs unless validated human review evidence materially increases trust.

Weak-supervision runs also need explicit operational limits and review thresholds. V1 should define defaults for:

- maximum synthetic query count per run
- maximum judged label generation volume per run
- reserved review sample size or minimum review percentage
- conditions under which `best_overall` remains provisional until review is completed

### UI And Results Contract

The WebUI should expose a recipe card like `RAG Retrieval Tuning`.

Beginner wizard steps:

1. choose corpus source
2. choose goal emphasis:
   - media retrieval
   - chunk retrieval
   - balanced
3. choose supervision mode
4. choose candidate creation mode:
   - recommended sweep
   - manual candidates
5. review runtime constraints
6. run

The results page should lead with:

- `Recommended config`
- `Why it won`
- `Best cheap`
- `Best local`
- `Failure cases to inspect`

Then show:

- leaderboard
- per-metric breakdown
- media-level versus chunk-level split
- candidate config diffs
- review sample links

The page should avoid opening with raw metric tables only.

### Manifest And Framework Extension

This recipe requires richer manifest metadata than the current framework exposes. The manifest upgrade should be treated as a prerequisite for a clean implementation, not a later polish step.

The current manifest surface only exposes a small set of generic fields, while the current `Recipes` tab already hardcodes per-recipe behavior. Implementing this recipe cleanly should include a manifest/schema extension that supports wizard-oriented hints such as:

- supported corpus source types
- supported candidate generation modes
- supported metric families
- whether human review is required or optional

That should be handled as an intentional framework improvement rather than by adding another bespoke branch inside the tab component.

## Weak-Supervision And Human Review

Weak supervision should not be presented as equivalent to gold labels.

The recipe should make this explicit in both run status and reports:

- labels were synthetic, judge-derived, or user-supplied
- a human review sample was reserved
- confidence was adjusted accordingly
- recommendations may be provisional until the minimum review threshold is met

If the system later uses LLM judges for relevance or realism checks, the workflow should encourage:

- binary criteria where possible
- separate validators for separate failure modes
- later validation against human labels before those judges become trusted decision signals

The first version does not need to solve full judge validation inside the recipe itself, but it should not hide the distinction between judged labels and trusted labels.

## Testing Strategy

### Backend

Add:

- unit tests for dataset validation across media-level, chunk-level, mixed, and weak-supervision cases
- unit tests for candidate normalization and bounded auto-sweep generation
- unit tests for score aggregation and recommendation slot selection
- worker/service tests covering index reuse versus rebuild behavior
- integration tests for recipe run creation, readiness, and report retrieval

### Frontend

Add:

- wizard tests for corpus source selection
- tests for labeled versus weak-supervision UI branches
- tests for auto-sweep generation defaults
- tests for media-level versus chunk-level emphasis handling
- report rendering tests for recommendation cards and failure sample presentation

### Browser

Add at least one guided smoke flow that:

- selects an ingested corpus
- chooses retrieval tuning
- validates a dataset
- launches a bounded candidate sweep
- renders a completed report with recommendation slots

## Future Expansion

This recipe should be the first half of a broader RAG evaluation family.

Future follow-on work should include:

- `RAG Answer Quality` as a separate recipe using retrieval winners as candidate inputs
- optional review interface support for trace-level labeling and weak-label auditing
- later judge-validation tooling for subjective relevance or realism checks
- integration with real trace sampling and error-analysis workflows

Keeping retrieval tuning and answer-quality evaluation separate is a design feature, not a temporary limitation.

### Retrieval tuning metric version 2

The tuning worker accepts integer or string target IDs, including objects with `id` or `record_id`. An omitted or null grade means 1. Explicit grades range from 0 to 3, and 0 records a negative judgment. Target identity includes its kind. A span also includes the source, record ID and half-open offsets. Repeated judgments for the same identity use the highest grade.

First-pass recall is the fraction of distinct positive judgments matched within the configured first-pass cutoff. Post-rerank nDCG uses gains of `2^grade - 1`, discounted by `log2(rank + 1)`. The ideal ranking is the highest available judgment grades up to the post-rerank cutoff. One hit can match several targets, including overlapping spans. It covers each for recall and earns the highest newly matched grade at that rank for nDCG. Later hits receive no further credit for those targets. Empty rankings and queries without positive judgments score zero. Candidate scores average the per-query results.

A version 2 candidate records its metric version, query judgments, matched target indices, stage cutoffs and grades alongside its existing metric names. Legacy results without a metric version use version 1. Their stored values remain readable. The recipe version participates in run reuse, so new submissions use the corrected scores.
