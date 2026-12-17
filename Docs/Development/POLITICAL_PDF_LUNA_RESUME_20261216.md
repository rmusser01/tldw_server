# Luna checkpoint recovery and source review

December 16, 2026 · [PR 3480](https://github.com/rmusser01/tldw_server/pull/3480) · TASK-15505.6 · [Earlier checkpoint](POLITICAL_PDF_LUNA_RECOVERY_20261216.md) · [Evaluation guide](POLITICAL_PDF_MODEL_EVALS.md)

**All 387 interrupted checks completed. Keep reviewer approval in place.** Luna rejected every deliberately distorted control. Direct source review still found errors in the generated draft. The control suite and the draft measure different things.

## Scope of the retry

The local evaluation used OpenAI `gpt-6-luna` with medium reasoning on the [original 922-page PDF](https://static.heritage.org/project2025/2025_MandateForLeadership_FULL.pdf), SHA-256 `7f2e97507370bbadb109034ecda0085c5a2e5f3837cfb843da272c3a41523c4c`. The source, retrieval, summaries and answers were unchanged. All 141 saved reports matched the original text, parsed statements and source receipts. Each of the 323 failed findings was isolated with its exact citations and attribution context and checked by the section verifier using the local chat gateway for semantic decisions. The 64 pending controls used their original requests through the workspace citation endpoint. No earlier terminal control was submitted again.

The reconciliation preserves 4,118 prior findings under v25 and records the new 323 under v26. It covers every finding in the saved analysis, including uncited statements. It is an offline evaluation copy. The saved workspace and its approval status remain unchanged. A full v26 refresh would also recheck 718 earlier decisions affected by changed protocol rules. They were outside this retry.

## Results

| Surface | Supported | Unsupported | Contradicted | Uncited | Provider errors |
| --- | ---: | ---: | ---: | ---: | ---: |
| Newly checked statements only | 262 | 59 | 2 | 0 | 0 |
| All extraction findings | 2,728 | 453 | 47 | 0 | 0 |
| All chapter findings | 1,006 | 143 | 6 | 11 | 0 |
| All overview findings | 43 | 4 | 0 | 0 | 0 |
| Whole draft, including retries | 3,777 | 600 | 53 | 11 | 0 |

All 16 outstanding overview findings passed. The four earlier rejections remain. In total, 664 findings need attention. The 11 uncited findings never had evidence for a semantic check. One of the 323 resumed items was rejected by a local attribution rule before a model call. The other 322 required 578 gateway requests including clause checks and additional assessments.

All 6,039 source links in the analysis matched the uploaded text and page boundaries. The separate QA results from the prior run are unchanged. A valid source link establishes where a passage came from. A reviewer must still check whether it supports the full statement.

## Controls

| Frozen expectations | Matched | Positive cases rejected | Distorted cases approved |
| --- | ---: | ---: | ---: |
| Previously complete | 119 / 122 | 3 / 59 | 0 / 62 |
| Resumed | 58 / 64 | 6 / 35 | 0 / 29 |
| Entire suite | 177 / 186 | 9 / 94 | 0 / 91 |

The uncited case was identified correctly. Two suites reuse the name `weather-priority-retained` for different statements. Counting by suite and ID retains all 186 cases.

Source review of the nine positive misses found three likely false rejections, four ambiguous cases and two defensible rejections. Two likely false rejections restate the same financing rebuttal. The author rejects a preceding argument and then explains that other financing would have occurred anyway. Luna read the explanation as the rejected position. The third concerned publication of a joint annual report. Among the defensible rejections, one summary changed a similar standard of proof to an identical one. Another omitted congressional consideration of a report as a condition for further action. All frozen labels and scores were preserved.

## Draft source review

I reviewed 119 distinct resumed findings against the cited passages, including all 61 rejections and 58 approvals. The selection included all 16 overview items, all three approval changes and all 13 cases with repeated source offsets. To include additional approvals without selecting by the new verdict, I sorted case IDs by SHA-256 and examined 20 chapter findings and 12 previously unfinished extraction findings. I also checked 12 single-passage cases that were approved twice. The groups overlap. This is a targeted agent review with no new human labels. It does not yield a document-wide error rate.

| Initial source reading | Agreed with verifier | Likely error | Ambiguous |
| --- | ---: | ---: | ---: |
| 58 approvals | 53 | 2 | 3 |
| 61 rejections | 48 | 8 | 5 |

On a second reading, five of those eight possible false rejections were convincing. Three are disputed. Protecting an existing role may differ from expanding a program through it, a possible benefit may differ from an intended benefit, and one recommendation names a particular incoming administration. The packet keeps the initial readings and these qualifications separately.

The two likely false approvals concern the scope of a proposal on federal lands and the name of a program. On PDF page 719 two IDs repeat a passage referring to a program by acronym, without binding its name to the funding proposal. The preceding paragraph identifies the Hollings Manufacturing Extension Partnership. This is a citation gap even though the surrounding document supplies the missing support.

Of the 72 interrupted extraction findings with an earlier completed judgment, 69 kept the same approval decision. Three crossed the approval boundary. This comparison spans different verifier versions and an earlier evidence projection. It cannot isolate model randomness.

| PDF pages | New decision | Source assessment |
| --- | --- | --- |
| 472–473 | Reject | The proposal concerns repealing programs that award grants. The summary changes the object to grants. |
| 776 | Approve | Endnote 24 discusses monitoring incentives for both named groups. It gives no individual author for that note. |
| 887–888 | Approve | Likely false approval. The proposal on federal lands concerns Internet infrastructure. The summary generalizes to infrastructure. |

### Reproducible failure modes

- **Chapter locators and PDF spacing.** On page 548 the numeric guard rejected the chapter number 15 despite matching 40 percent. On page 545 the extraction joined `billionper-year`, losing the scale in the numeric comparison. Removing the locator from the first diagnostic input and restoring the missing separator in the second made both pass offline. Deliberately changing the values to 41 percent and $51 billion still failed. Production code and saved verdicts were unchanged.
- **A sentence split between citations.** On pages 684–685 the first excerpt names the HR system and associated databases. The second completes that list with shadow systems. Luna read the last item alone and rejected the broader, supported statement.
- **Repeated spans.** Thirteen resumed findings cite distinct IDs for identical offsets. Some have enough evidence. On page 685 both citations for a staffing proposal end before the recommendation to consult Congress and the Office of Personnel Management. The next sentence supplies the missing evidence. Retrieve the continuation before accepting that statement.
- **A pronoun mistaken for a name.** On page 890, the attribution guard read “It argues” as a named contributor called “It” and rejected a supported statement before requesting a model judgment. In contrast, all 13 resumed chapter 30 extractions named a person with no resolved byline in the supplied evidence. Those rejections were justified.
- **Agency and instrument.** Pages 888–889 explicitly introduce the Treasury rules to illustrate the administration’s permission for overbuilding. The verifier rejected this paraphrase because the passage also names the administration. This looks like an overly literal distinction.
- **Source ambiguity.** On page 788 the surrounding discussion names STTR, while the recommendation spells the acronym SBTT. Flag the inconsistency for the reader instead of silently normalizing it.

## Validation

`python -m pytest -q tldw_Server_API/tests/Evaluations/test_claims_calibration.py tldw_Server_API/tests/Evaluations/test_political_pdf_eval_report.py tldw_Server_API/tests/Research_Workspace/test_section_claim_verification.py --tb=short` passed 217 tests. The local packet includes the per-item results, source assessments, a repeat comparison, numeric diagnostics and receipt hashes. It contains draft text and stays outside the PR.

ADR required: no. [ADR-152](../ADR/152-research-citation-bound-claims-verification.md) covers the existing citation checks and separate human acceptance.
