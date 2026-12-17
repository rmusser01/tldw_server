# Luna review of actor roles, scope and missing context

December 17, 2026 · [PR 3480](https://github.com/rmusser01/tldw_server/pull/3480) · TASK-15505.6 · [Cold walkthrough](POLITICAL_PDF_LUNA_CONTINUITY_20261217.md) · [Evaluation instructions](POLITICAL_PDF_MODEL_EVALS.md)

**Keep the draft in review.** Luna rejected the three previously identified false approvals on all 15 repeat attempts. It supported the five likely false rejections on 22 of 24 attempts. Both misses were the same DOJ recommendation. The saved chapter still flags it.

## What the citations establish

| PDF pages | Reading of the source | Result on the original claim |
| --- | --- | --- |
| 127 | NATO allies rely on the US nuclear deterrent. The summary reverses the relationship. | Rejected 6/6 |
| 486–487 | Limits on particular CDC activities do not establish its entire remit. | Rejected 6/6 |
| 760–761 | The cited passage mentions a field without identifying it. Naming export finance requires the preceding context. | Rejected 3/3 |
| 387 | The recommendation advocates a congressional amendment through the administration. | Supported 6/6 |
| 597 | The DOJ heading covers politically motivated requests. The paragraph focuses on threats. Reviewers should check whether the narrower example limits the heading. | Supported 4/6 |
| 643 | The additional premium changes continue the same congressional proposal. | Supported 6/6 |
| 708–709 | The imperative heading and the following rationale together support transferring survey functions. The saved request identifies this as retrieved answer H02. | Supported 3/3 |
| 881–882 | The author proposes considering potential rulemaking authority. The summary preserves that uncertainty. | Supported 3/3 |

Before the change, another reading reproduced all three false approvals and three of the five likely false rejections. Each statement then had three runs under v32. The five affected by v33 had three further runs. The first pass agreed on all eight. The full series agreed on 37 of 39. For export finance, the direct requests matched each other and preserved the original statement, quotes, offsets, pages and source IDs. Their contributor metadata hash differed from the saved overview. We exclude that comparison from the saved decision changes below.

The verifier now checks who relies on whom, whether a list exhausts an agency’s duties and whether cited text identifies the referent. It considers adjacent proposal clauses and operative headings while preserving the actor, activities and tentative wording. Review of changed chapter decisions exposed two more overstatements. Directing the Secretary to initiate an analysis leaves open who performs it (PDF 224). A payment stream must be in return for the investment (PDF 868). Both claims lost approval under v34. These checks can block an unsupported reading. They cannot grant approval on their own.

## Controls and uncertainty

OpenAI `gpt-6-luna` used medium reasoning with the production verification path. Each number below uses the latest applicable decision. The labels are provisional agent assessments pending independent human calibration.

| Panel | Supported examples approved | Distortions rejected | Uncited identified | Total matched |
| --- | ---: | ---: | ---: | ---: |
| Frozen controls | 89/94 | 91/91 | 1/1 | 181/186 |
| [Continuity](../../Helper_Scripts/Evals/configs/political_pdf_continuity.v1.json) | 8/8 | 8/8 | — | 16/16 |
| [Roles and scope](../../Helper_Scripts/Evals/configs/political_pdf_roles.v1.json) | 14/14 | 14/14 | — | 28/28 |
| Total | 111/116 | 113/113 | 1/1 | 225/230 |

The full v32 run matched 180/186 and 16/16 after technical recovery. One overly broad consent statement passed. The first pilot matched 18/22. Its CDC positive had dropped the infectious-disease qualifier. The original pilot is preserved separately. Restoring the qualifier and adding the consent pair yielded 24/24 under v33. Four frozen cases were affected and rerun, with three matches including rejection of the consent distortion. The two additional pairs on execution and payment matched 4/4 under v34. The v34 changes did not affect earlier control inputs.

This comparison reuses compatible decisions between versions. Earlier full runs varied from 177 to 180 matches on the frozen panel. A score of 181 does not establish a statistically reliable improvement. No control labels were changed to raise the score.

Of the five rejected positives, three are disputed. They concern tariff nonreciprocity, who raised a privacy concern and when to expand a standard. Two rejections were defensible. One summary omitted congressional consideration and the destination of reallocated funds. Another treated a similar standard of proof as identical and strengthened the obligation. All five remain scored as misses.

## Saved workspace and direct checks

This was a targeted replay on an isolated copy of the [922-page PDF walkthrough](POLITICAL_PDF_LUNA_CONTINUITY_20261217.md). The source SHA-256 was `7f2e97507370bbadb109034ecda0085c5a2e5f3837cfb843da272c3a41523c4c`. Ingestion, retrieval, answer writing and export were outside this follow-up. All 30 chapter texts and their cited inputs stayed fixed. Updated writer inputs triggered a new overview covering all 30 chapters. It has 47 findings, compared with 65 in the previous overview.

Of 4,782 extraction and chapter findings, 4,285 were preserved unchanged and 497 reconsidered. Eighteen gained support and 20 lost it. Direct checks also covered 17 original overview claims (16 comparable) and 18 QA claims. The review packet records 45 approval changes on comparable inputs. I checked the 10 chapter, two original overview and five QA changes against the passages. The other 28 extraction changes have no separate assessment. This targeted sample cannot estimate error rates for the entire PDF.

| Saved reports | Supported | Unsupported | Contradicted | Uncited | Unchecked | Citation links |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 110 portions | 3,406 | 418 | 42 | 0 | 2 | 4,817 |
| 30 chapters | 822 | 80 | 3 | 9 | 0 | 1,167 |
| Replacement overview | 42 | 5 | 0 | 0 | 0 | 63 |
| 141 total | 4,270 | 503 | 45 | 9 | 2 | 6,047 |

All 141 reports passed the source and protocol audit. Every citation matched its text and PDF page range. All interrupted checks recovered. Two bibliography groups in chapters 10 and 12 exceeded the evidence budget. Those still need inspection alongside the 557 unsupported, contradicted or uncited findings. QA is outside these totals. The private review packet contains the original decisions, repeats, source excerpts, pilot, controls, changed decisions and replacement overview.

## Engineering verification

The focused suite passed 1,082 tests. Local fast CI against `27b78865327` passed the guards, Ruff and mypy ratchets, Bandit, 117 static tests and 164 changed tests. Eight Redis integration tests were skipped locally.

```bash
source .venv/bin/activate
python -m pytest -q --tb=short \
  tldw_Server_API/tests/Claims/test_citation_{support,relationships}.py \
  tldw_Server_API/tests/Research_Workspace/test_{section_claim_verification,section_attribution,section_summary_jobs,citation_verification_api}.py \
  tldw_Server_API/tests/Media/test_pdf_page_provenance.py \
  tldw_Server_API/tests/Evaluations/test_political_pdf_{eval_workflow,eval_report,footnote_regressions}.py \
  tldw_Server_API/tests/LLM_Adapters/unit/test_adapter_error_sanitization.py \
  tldw_Server_API/tests/Embeddings/test_{embedding_stage_checkpoints,local_padding_batches,media_generation_replacement}.py
python Helper_Scripts/ci/run_local_ci.py --fast --base 27b78865327 --jobs 0
```

ADR required: no. [ADR-152](../ADR/152-research-citation-bound-claims-verification.md) covers the existing source-bound verifier and reviewer approval contract.
