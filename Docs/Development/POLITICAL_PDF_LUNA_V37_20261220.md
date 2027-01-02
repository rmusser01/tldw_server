# Luna v37 walkthrough and citation audit

December 20, 2026 UTC · [PR 3480](https://github.com/rmusser01/tldw_server/pull/3480) · TASK-15505.6.1 and TASK-15505.6.2 · [Evaluation guide](POLITICAL_PDF_MODEL_EVALS.md)

**Keep the draft in review.** Luna completed all 30 chapters, an overview citing every chapter, and 26 answers. The exported draft includes the PDF and the saved findings. Every final citation link resolved to the recorded text and pages. The strict approval check correctly stayed red.

All 113 deliberate distortions were rejected. Five of 116 expected positives were also rejected. Direct reading of a separate, targeted sample of 98 document findings found nine likely false rejections and no clear false approvals. Eight of the 49 approvals inspected were debatable. This sample cannot establish the error rate across the document.

## What ran

The local production APIs used OpenAI `gpt-6-luna` with medium reasoning for verification and Claims `propositions-v37`. A new database and workspace received the [original PDF](https://static.heritage.org/project2025/2025_MandateForLeadership_FULL.pdf). The downloaded original matched all 4,721,064 bytes, SHA-256 `7f2e97507370bbadb109034ecda0085c5a2e5f3837cfb843da272c3a41523c4c`. The questions, chapter selection and control fixtures stayed fixed. No generated text, retrieval results, embeddings, verdicts or job receipts from earlier evaluations were used to produce results.

- Upload to job completion took about 22 minutes 38 seconds on a busy CPU host. PyMuPDF4LLM yielded 2,434,384 characters across 922 pages. The workspace reported full-text, vector and citation readiness with 2,595 passages. The entire run through technical recovery took about 5 hours 46 minutes.
- Text and hybrid search covered all expected pages for 13/13 questions each. Vector search covered 11/13. It missed both pages for R03 and PDF page 752 for R04. All 39 retrieval requests returned HTTP 200.
- All 26 answers passed the output format checks. Initially 19 passed strict citation review. Five individual checks errored. Rechecking only those findings on identical wording and evidence supported all five. With those supplemental results, 12/13 reference-page and 11/13 retrieved answers had full support. The original reports remain unchanged.
- Verification checks both the displayed answer and its structured evidence rows. The 114 QA findings form 58 groups within question and route after normalizing case, punctuation and spacing and matching passage IDs. Three groups were consistently rejected. Two H06 groups received opposite decisions for the same content. The wording concerns which Labor recommendation is primary and whether a proposal is limited to traditional workplaces. The other flagged question was R03, where a financing warning omits part of the author's premise.

### Recovery and citation repair

The run began at `bcbe3cb3244`. The test server stopped during chapter 22 with 86 portions completed. The worker resumed the same job from its own database. The normal retry path completed the two portions that had returned provider refusals in chapters 2 and 21.

The original chapter 17 extraction had six extra unchecked fragments with 12 unresolved links. A trailing group such as `[P2, P3]` duplicated the structured citations and separated the statement from its saved evidence. The [repair](../../tldw_Server_API/app/core/Research_Workspace/section_verification.py) recognizes the entire suffix only when its IDs match the structured list in order. Embedded labels, mismatches and malformed groups survive for review. Saved rows require validated source bindings before rewriting. The verifier and scoring criteria stayed at v37.

The restarted server included this repair. The affected portion went from 54 to 48 findings, including six repaired statements. Among 42 unchanged statements in that rebuilt portion, two earlier rejections became approvals. The statement about a subset of DOJ employees was supportable. The description of DOJ's role in immigration enforcement is debatable because the source specifies assistance. Outside that portion all 3,417 previously finished decisions stayed identical.

At first completion, 108 checks had reached the verification deadline and two had errored. One explicit workspace resume retained the other 5,077 decisions byte for byte and resolved all 110 outstanding checks, with 98 supported and 12 unsupported. No negative finding was resubmitted merely because of its verdict. All 141 saved reports recorded v37. On the integrated branch the verification input builder reproduced the same 110 portion texts and 26 QA texts. The live walkthrough predates concurrent branch updates to other prompts and retrieval code.

## Final results

| Surface | Supported | Unsupported | Contradicted | Uncited | Citation links |
| --- | ---: | ---: | ---: | ---: | ---: |
| 110 extractions | 3,764 | 351 | 33 | 0 | 5,092 |
| 30 chapters | 897 | 87 | 1 | 5 | 1,235 |
| Overview | 45 | 3 | 1 | 0 | 60 |
| Reference-page QA | 55 | 2 | 0 | 0 | 65 |
| Retrieved QA | 51 | 6 | 0 | 0 | 63 |

The 6,515 link checks compared each source slice, SHA-256 digest and intersecting PDF page spans. Repeat references count separately. The five uncited chapter findings comprise one bold chapter title and four passages with bylines, author notes or enactment caveats. A real distinction survived verification on PDF page 785. Chapter 25 gives a deadline relative to submission for publication. The overview shortens it to publication itself and was flagged.

### Frozen controls

| Panel | Supported examples approved | Distortions rejected | Uncited identified | Matched |
| --- | ---: | ---: | ---: | ---: |
| Original 186 | 89/94 | 91/91 | 1/1 | 181/186 |
| [Continuity](../../Helper_Scripts/Evals/configs/political_pdf_continuity.v1.json) | 8/8 | 8/8 | — | 16/16 |
| [Roles and scope](../../Helper_Scripts/Evals/configs/political_pdf_roles.v1.json) | 14/14 | 14/14 | — | 28/28 |
| Total | 111/116 | 113/113 | 1/1 | 225/230 |

All 230 cases across 20 fixture files ran again. The initial pass had 223 matches, five misses and two technical errors. Rechecking those two errors against the identical statements and evidence produced two matches. All 323 cited links matched the source. The 225/230 total equals the [prior review](POLITICAL_PDF_LUNA_ROLES_20261217.md), which combined compatible results across versions. Two decisions exchanged places. The Ukraine summary lost approval and the consumer-welfare summary gained it. Neither comparison establishes an improvement.

The frozen positive rejection rate was **5/116 (4.3%)**. Three misses are disputed over tariff nonreciprocity, attribution of privacy concerns, and conditions on troop deployment. Two rejections are defensible. One summary omits congressional consideration and the destination of reallocated funds. Another equates similar and identical standards of proof. All five labels remain unchanged. These are provisional development controls pending independent human review.

## Direct source review

Luna screened 222 findings without seeing their verdicts. This included all 114 QA and 49 overview findings and 59 chapter findings. The chapter sample used seed 11000 plus the chapter number to choose one approval and one rejection per chapter where available. This second reading used the same model.

Direct agent review covered every rejection and disagreement in that screen, additional approvals, the repaired extraction group, its two changed approvals and all eight numeric mismatches. Of 98 findings, 64 decisions were well supported, 25 were debatable and nine appeared wrongly rejected. No new human labels were added.

| PDF pages | Likely false rejection | Source reading |
| --- | --- | --- |
| 288 | Foreign assistance | The proposed position gives its holder the two coordination duties. Referring to the position preserves that meaning. |
| 334–335 | WIC | The 50 percent share is printed in emphasis marks. |
| 349 | Food production | The recommendation follows a completed bibliographic citation. The verifier assigned it to the referenced letter. |
| 564–565 | Land and ocean acreage | The caveat repeats 440 million acres in hyphenated form. The numeric check also sought an unscaled 440. |
| 724 | Treasury | Dropping the adjective describing the policies as constructive does not change the listed policy channels. |
| 739–740 | Transaction reports | The PDF separates the decimal point from the leading digit in 2.7 million. |
| 752 | EXIM | The numeric check counted chapter 23 as a quantity. Removing that locator alone makes the figures match. |
| 771 | Monetary policy | The numeric check combines 1960 and the K in the name of the K-Percent Rule. |
| 805–806 | Trade simulations | Table 4 supplies the billion-dollar unit in its headers. The claim reproduces the total row. |

Two more numeric objections concern a shared billion-dollar unit on PDF page 365 and a list number on pages 791–792. Both statements have separate scope or wording questions, so they remain disputed. The private review packet retains the individual readings.

**Source warning.** On PDF page 806 the second scenario's printed total is $45.6 billion. Its six displayed amounts sum to $147.4 billion. Quoting the printed total faithfully cannot resolve the discrepancy. A reviewer should flag it before disseminating the figure.

## Export and regression checks

The local production Chatbook export, frontend workspace hydration, complete pack builder and parser succeeded. The saved draft and findings matched the workspace. All 41 manifest files verified, the original PDF matched, all 30 chapter pages were linked and all 15,701 offline PDF page links were in range. Approved Markdown, HTML and JSON exports returned HTTP 409 while awaiting review. The evaluation runner passed the structural and pack checks and returned nonzero for the unsupported content. Browser restoration and a new human usability session were outside this run.

The grouped citation tests went from three failures to 19 passes. The focused selection passed 749 tests on the walkthrough code and 763 after integrating the shared branch and dev. From the repository root in the project environment, run

```bash
python -m pytest -q --tb=short tldw_Server_API/tests/Evaluations/test_{answer_reliability,political_pdf_eval_workflow,political_pdf_eval_report,political_pdf_footnote_regressions}.py tldw_Server_API/tests/Research_Workspace/test_{section_claim_verification,section_summary_jobs,section_attribution,section_footnote_bindings,section_overview_coverage,citation_verification_api}.py
```

ADR required: no. [ADR-152](../ADR/152-research-citation-bound-claims-verification.md) already defines this verification boundary.
