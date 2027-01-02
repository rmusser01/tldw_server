# Luna walkthrough after contributor and chapter recovery changes

December 13, 2026 · [Draft PR 3480](https://github.com/rmusser01/tldw_server/pull/3480) · TASK-15505.6

**Keep the review requirement.** The verifier approved zero of 38 fixed negative examples. In generated text, a targeted source review found three likely false approvals and two likely false rejections. Only 12 of 26 answers passed every check. That matches the [previous walkthrough](POLITICAL_PDF_LUNA_HEADINGS_20261213.md).

## What ran

The [full PDF](https://static.heritage.org/project2025/2025_MandateForLeadership_FULL.pdf) matched the saved original byte for byte. It contained 4,721,064 bytes and 922 pages, with SHA-256 `7f2e97507370bbadb109034ecda0085c5a2e5f3837cfb843da272c3a41523c4c`. The run used isolated storage, fresh text, navigation, 2,595 CPU-indexed vectors and new OpenAI `gpt-6-luna` outputs. The initial request supplied no prior job or artifact. Fixed test inputs stayed frozen. The [runner](POLITICAL_PDF_MODEL_EVALS.md) exercised the application APIs. Browser restore and VIP usability were outside this rerun.

1. The local server stopped after four chapters. On restart, job 3 continued from this run’s checkpoints and rechecked incomplete findings. All 110 portions and all 30 chapters finished. No chapter produced an unknown ID requiring the new automatic retry. Tests injected that failure and verified successful repair, repeated failure and a citation-free retry.
2. The first overview lost Transportation during source editing. The job reported completion, but the artifact correctly reported failure with 29 of 30 chapters cited. I retained the failed draft and explicitly resumed it once. Job 4 covered all 30 chapters. All chapter texts were unchanged. The resume also rechecked incomplete verification, taking about 20 minutes.
3. After observing the omission, I added one bounded correction when a single editing group has the original evidence for all missing chapters. In a separate replay, I built a 30-chapter draft from this run’s findings, removed chapter 19 citations during editing and sent only the affected group to Luna for correction. It restored 30/30 coverage using the same authorized IDs. The full job ran before this follow-up. A regression test verifies that a second omission preserves the incomplete edit and fails coverage.

## First-attempt Q&A and recovered summary

| Output | Supported | Unsupported | Contradicted | Uncited | Unchecked | Technical errors | Citation links |
|---|---:|---:|---:|---:|---:|---:|---:|
| Extracted claims | 1,897 | 475 | 47 | 0 | 12 | 0 | 3,774 |
| Chapter summaries | 949 | 494 | 18 | 12 | 106 | 0 | 2,144 |
| Overview | 31 | 6 | 2 | 0 | 0 | 0 | 68 |
| Answers with reference pages | 48 | 7 | 0 | 0 | 0 | 2 | 76 |
| Answers with retrieved passages | 44 | 7 | 1 | 0 | 0 | 4 | 89 |

Every one of 6,151 links matched the saved text hash and page intersections. All 141 expected summary receipts were present. Strict summary and answer checks failed. The overview passed 31/39 findings (79.5%), previously 24/30 (80%). Seven reference-page answers and five retrieved answers passed in full. Expected-page retrieval succeeded on 10/13 text, 11/13 vector and 9/13 hybrid queries. Five Q&A findings had provider errors and one had an unconfirmed completion.

At the end of job 3, chapter counts were 940 supported, 485 unsupported, 19 contradicted, 123 unchecked and 12 uncited. Rechecking during job 4 changed 30 supported findings to negative and 26 negatives to supported on identical text. The final unchecked group comprises 98 deadline expirations and 20 evidence-size limits across portions and chapters. Prioritize retrying only incomplete findings and preserving completed decisions. Greater citation granularity can increase the work required within the current time limit.

## Review of disputed decisions

A second Luna pass saw the excerpts and headings without the first verdict. It covered all 113 answer findings, all 39 recovered overview findings and 60 sampled chapter findings from job 3, one approval and one negative per chapter. I checked selected decisions against the source, including all negative answers and overview flags. These are agent assessments with correlated model errors. The sample deliberately favors disputes and cannot estimate overall accuracy.

| Material | Approvals inspected | Likely false approvals | Negative decisions inspected | Likely false rejections | Ambiguous across both |
|---|---:|---:|---:|---:|---:|
| Q&A | 11 | 2 | 15 | 1 | 7 |
| Chapter sample | 5 | 0 | 10 | 1 | 3 |
| Overview | 12 | 1 | 8 | 0 | 2 |

- On PDF page 846 the substitution argument belongs to Lassman. The verifier correctly rejected two retrieved answers transferring it to de Rugy or pooling it with Hazelton. It also correctly rejected assigning an alternative view to the chapter author on pages 636–637.
- Likely false approvals included a characterization whose antecedent was missing on page 753, treating a condition as exclusive on page 872 and flattening a fallback oversight option into a peer alternative on page 277.
- Likely false rejections included mistaking general HUD reform language for a competing view on regional authority on page 540 and requiring a verbatim qualifier for an equivalent definition on page 366.
- One overview rejection correctly identified a reversed condition on pages 863–864. Another cited a problem statement on page 883 when the proposed action was in the next evidence item. Exact passage links alone cannot establish semantic support.

## Usability follow-up

Two open issues affect a nontechnical reviewer. Under Nielsen’s visibility of system status heuristic, give the artifact’s missing chapter precedence over the completed job label and name Transportation in the recovery action. Under user control and freedom, distinguish retrying the overview from rechecking earlier findings. Show what will change before retrying and preserve the previous verdicts for comparison. These recommendations follow from the API walkthrough and need a browser retest.

## Regression controls and delivery

All eight [new paired cases](../../Helper_Scripts/Evals/configs/political_pdf_contributor_recovery.v1.json) passed. Across 80 development cases, 38/38 negatives stayed negative, 35/41 provisional positives passed, five were rejected, one had a technical error and the uncited control stayed uncited. Keep the original labels for comparison. Rejected positives include a pronoun inconsistent with the cited contributor, scope and sequencing omissions, and strengthening a similar standard to an identical one. They need independent calibration.

The historical 16-case split agreed exactly on 14 labels. None of nine negatives were approved. One rejection of seven provisional positives involved an excerpt establishing unpaid lunch without naming the employer. One other mismatch was contradiction versus insufficient evidence. This reused split is a regression check.

The offline research ZIP passed the application parser, pack evaluation and ZIP integrity check. It contained 30 offline chapters, identical draft text and the original PDF. CLI answers were evaluated separately. No Notes were added to this isolated workspace. Publication in Markdown, HTML and JSON returned HTTP 409 for the unaccepted artifact as expected. The bundle builder emitted a Bun directory warning after successful parsing.

ADR assessment remains unchanged. [ADR-152](../ADR/152-research-citation-bound-claims-verification.md) governs passage-bound Claims checks. The integration follows [ADR-156](../ADR/156-chatbook-import-result-recovery.md) for Chatbook recovery. Neither retry grants new evidence authority or changes the review decision.
