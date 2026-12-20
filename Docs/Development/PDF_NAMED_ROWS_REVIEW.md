# Named table rows and comparison length

**20 December 2026 · TASK-15505.53 · [PR 3480](https://github.com/rmusser01/tldw_server/pull/3480)**

## How the runs were scored

The [Mandate bank](../../Helper_Scripts/Evals/configs/mandate_15.v1.json) contains 15 questions. The [new bank](../../Helper_Scripts/Evals/configs/pdf_named_rows_10.v1.json) pairs a table lookup and a 110–160 word summary for each PDF. The table questions test grouped totals, units, estimate and revision markers, corrected rates and a time series. I checked the printed pages and froze the new bank before retrieval. Its SHA-256 is `51d767ef08954aff5791172990bb21e82ada945bb4cccf774d16b589cc0ce8e4`.

- Fresh databases, workspaces, media and embeddings isolated each source. Only local model weights and input materials were reused. A retrieval pass checked 200 hybrid results against exact offsets before generation. Two older table controls ran separately.
- Each writer answered all 25 questions three times. GPT-6 Luna used medium reasoning and a 16,384-token output budget. DeepSeek Flash used 128,000. The verifier used Luna for both. Each summary used one shared Luna outline across all six attempts. This measures variation after planning.
- I compared each answer with the cited passages under shuffled labels. A usable answer has to be accurate, complete, cited at the claims, supported by those citations and within any explicit length request. Default comparison length is a drafting target. I counted prose words without citation labels. The grades are one assistant’s judgments. Verifier approvals, anchor hits and page matches are separate diagnostics.
- I kept initial responses even when an optional revision was available. The original trial used [684d5cfbe28](https://github.com/rmusser01/tldw_server/commit/684d5cfbe286e60e5414d997b2f1b9b6dd9287e2). Any subsequent trials with these PDFs are regression checks. See the [single-source guide](MANDATE_15_REVIEW.md) and [panel guide](PDF_CORPUS_REVIEW.md) to repeat this process.

## ADR assessment

No new ADR is required. The changes affect source selection within a document and wording within the existing response format. They preserve [cross-source fusion](../ADR/053-rag-cross-source-fusion.md) and the [citation and media contract](../ADR/138-chat-horizon-4-native-fork-sync-v2-citations-roleplay-media-and-spec-voice.md). [The proposed citation verification ADR](../ADR/152-research-citation-bound-claims-verification.md) describes the verification boundary.
