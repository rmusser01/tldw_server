# Luna walkthrough and citation review

December 17, 2026 · [PR 3480](https://github.com/rmusser01/tldw_server/pull/3480) · TASK-15505.6 · [Previous review](POLITICAL_PDF_LUNA_RESUME_20261216.md) · [Evaluation guide](POLITICAL_PDF_MODEL_EVALS.md)

**Keep reviewer approval in place.** All 30 chapters and the overview were generated. Every checked citation location matched. Direct reading still found mistakes in three approved statements and five likely false rejections in a targeted sample.

## What changed

- A numbered chapter title can identify a reference section. Its number supplies no evidence for a quantity. The numeric comparison recognizes a currency scale joined to an annual rate by PDF extraction. The original quotation and offsets stay intact.
- Pronouns reach semantic review. A unique, explicitly marked heading containing a punctuated title and an adjoining byline with a middle initial can close the preceding contribution. Ambiguous matches remain unresolved. This restored the chapter 30 boundary on PDF page 916.
- The verifier distinguishes repeated spans from adjacent spans of one source revision. If an unfinished list crosses the boundary, it shows the text on both sides in source order, even with reversed citation IDs. No uncited continuation is fetched.
- A backward rejection followed by an alternative gets a second reading. For a standalone rebuttal the verifier also identifies the explanation and the alternative from the original clauses. This rule assigns no verdict.
- Chapter 5 exposed a 24,041-character input after the source header was added. The chapter writer now repeats the header and packs whole claims within the existing 24,000-character budget. The affected input became two parts of 23,606 and 493 characters. Rejoining their claims reproduced the original exactly.

## Cold walkthrough

The local run used OpenAI `gpt-6-luna` with medium reasoning for verification. It started with a new database, workspace and [original PDF](https://static.heritage.org/project2025/2025_MandateForLeadership_FULL.pdf), SHA-256 `7f2e97507370bbadb109034ecda0085c5a2e5f3837cfb843da272c3a41523c4c`. It did not reuse earlier generated text, retrieval results or decisions. The downloaded original matched all 4,721,064 bytes. Ingestion produced 922 pages, 2,434,384 characters and 2,595 indexed passages. Text and hybrid retrieval hit the expected pages on all 13 questions. Vector retrieval alone missed R03 and R04.

The initial job completed all 110 portions and 29 chapters. Chapter 5 exceeded the synthesis limit, the incomplete overview failed coverage and 414 checks timed out or failed. Recovery used only this run’s checkpoints. It synthesized chapter 5, regenerated the overview with all 30 chapters cited and completed the interrupted checks. Three interrupted QA checks were rerun separately with identical evidence. Their results are reconciled in the review packet only.

| Surface | Supported | Unsupported | Contradicted | Uncited | Evidence limit | Citation links |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Extraction | 3,408 | 419 | 39 | 0 | 2 | 4,817 |
| Chapters | 822 | 80 | 3 | 9 | 0 | 1,167 |
| Overview | 55 | 10 | 0 | 0 | 0 | 80 |
| Reference-page QA | 62 | 5 | 0 | 0 | 0 | 84 |
| Retrieved QA | 61 | 7 | 0 | 0 | 0 | 94 |

All 6,242 citation links matched the text hashes and PDF page ranges. Of 26 answers, 10 of 13 with reference pages and 8 of 13 with retrieved passages had every finding supported. The strict summary gate failed. Among 4,847 draft findings, 560 were unsupported, contradicted or uncited. Two bibliography descriptions in chapters 10 and 12 cited 21 and 19 passages respectively and exceeded the evidence budget. Neither counted as a decision.

The verifier changed during this walkthrough. The final check validated all 141 reports against the actual text, parsed claims, provider, model and source receipts. There were 87 compatible v27 reports, 49 v28 reports and five v30 reports. The last change rechecked exactly five affected extraction claims. All five stayed supported and the other 4,842 findings were unchanged. No QA finding required a further protocol upgrade.

## Controls

The 186 frozen controls contain 94 expected positives, 91 deliberate distortions and one uncited statement. All labels are provisional agent assessments. Each full run rejected every distortion and identified the uncited statement.

| Run | Frozen labels matched | Positive labels rejected | Additional labels matched |
| --- | ---: | ---: | ---: |
| December 16 checkpoint | 177/186 | 9 | — |
| v27 | 180/186 | 6 | 16/16 |
| v28 | 177/186 | 9 | 16/16 |
| v29 | 179/186 | 7 | 15/16 |
| v30 | 179/186 carried forward | 7 | 16/16 rerun |

The final change affected only the two split-list cases in the [new panel](../../Helper_Scripts/Evals/configs/political_pdf_continuity.v1.json). A per-case compatibility check confirmed all 186 baseline inputs were unaffected. Nine baseline cases crossed the approval boundary at least once across v27–v29. The versions changed, so these counts cannot isolate model randomness. The two-label improvement over December 16 is smaller than the observed variation.

The six standalone rebuttal cases matched 18/18 decisions across three submissions with clause mapping. The two split-list cases matched 6/6 with the joined view. These repeats include their first applicable panel submission. Earlier versions had intermittently reversed the substitution argument on page 846 and missed the shared subject on pages 684–685.

To rerun the 16 new cases, set `verification_regressions.path` to `Helper_Scripts/Evals/configs/political_pdf_continuity.v1.json` and `verification_regressions.sha256` to `7f279aa0d9529122d95c431c353f0c0688d5ddeb3eed8cd70bad4b8d82bbd15d` in a local copy of the configuration. Use the guide’s `source,verification_regressions` stage with a new run directory each time. Keep the original expectations and each first result for comparison.

Of the seven remaining positive-label rejections, direct review found one likely false rejection concerning the reporting obligation of two regulators. Three were ambiguous concerning tariff reciprocity, who voiced privacy concerns and the conditions on broadening the consumer welfare standard. Three were defensible concerning congressional review before program termination, similar versus identical standards of proof, and an unsupported pronoun for a named contributor. Original labels were preserved.

## Review against the PDF

Luna read 259 statements again without seeing the verifier’s decision. These covered all 135 QA findings, all 65 overview findings and 59 chapter findings. Chapter sampling selected one approval and one rejection when available per chapter, using seed 11000 plus chapter number. The second reading used the same model and is a screening step.

I checked 74 statements against their cited passages, covering every rejection in that sample, every disagreement and selected approvals. I agreed with 40 decisions, found 26 ambiguous and identified the following eight likely errors. This targeted sample cannot establish a document-wide error rate. No new human labels were added.

| PDF pages | Surface | Likely error and source reading |
| --- | --- | --- |
| 127 | Chapter 4 | False approval. The allies rely on the US nuclear deterrent. The statement makes the US the party relying on it. |
| 486–487 | Retrieved answer H03 | False approval. Limits on certain CDC assessments became an exhaustive description of the agency’s role. |
| 760–761 | Overview | False approval. The excerpt refers back to an unnamed field. Identifying export finance needs the preceding text. A chapter finding citing the same passage was rejected. |
| 387 | Chapter 11 | False rejection. The chapter advocates a specific congressional amendment through the administration. The summary describes the advocated change. |
| 597 | Chapter 17 | False rejection. The heading supports the broader description of requests for investigations. The paragraph discusses threats. |
| 643 | Chapter 18 | False rejection. The additional premium changes continue the same congressional reform proposal. |
| 708–709 | Retrieved answer H02 | False rejection. The heading recommends transferring survey functions. The following passage gives the efficiency rationale. |
| 881–882 | Overview | False rejection. The summary retains consideration of potential authority for transparency rules. |

## Export and engineering checks

The portable draft passed the research pack checks. All 41 manifest files verified, the original PDF matched, all 30 offline chapter pages were linked, and 14,947 page links were in range. The saved analysis matched the workspace artifact. Browser restoration was outside this run. Approved Markdown, HTML and JSON exports correctly returned HTTP 409 while the draft awaited review.

The focused pytest selection passed 976 tests across Claims, PDF page provenance, chapter generation and attribution, API verification, adapter sanitization and evaluation workflows. Local fast CI passed across the branch through `9638b42837b` and against that base through `c92b634314c` with 405 tests on the final changes. Ruff and Bandit passed on the changed production paths. The privately retained packet includes all decisions, repeat results, source excerpts and adjudications.

The focused command runs from the repository root in the project environment.

```bash
python -m pytest -q --tb=short \
  tldw_Server_API/tests/Claims/test_citation_support.py \
  tldw_Server_API/tests/Research_Workspace/test_{section_claim_verification,section_attribution,section_summary_jobs,citation_verification_api}.py \
  tldw_Server_API/tests/Media/test_pdf_page_provenance.py \
  tldw_Server_API/tests/Evaluations/test_political_pdf_{eval_workflow,eval_report,footnote_regressions}.py \
  tldw_Server_API/tests/LLM_Adapters/unit/test_adapter_error_sanitization.py
```

ADR required: no. [ADR-152](../ADR/152-research-citation-bound-claims-verification.md) covers source-bound verification and the separate review decision.
