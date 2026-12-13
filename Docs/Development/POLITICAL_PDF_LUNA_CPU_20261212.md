# December 12 CPU indexing and Luna qualification

PR [#3480](https://github.com/rmusser01/tldw_server/pull/3480) against dev, implementation `072efbbed7`. TASK-15505.8. ADR required: no. The change preserves ADR-022 provider limits, cache identity and positional results. Evaluation follows the proposed ADR-152 citation protocol.

## Decision

Keep research outputs in review. All links resolved, but some claims added meaning to the cited material. This audit is an agent assessment. Human calibration remains open.

## CPU and ingestion

The [source PDF](https://static.heritage.org/project2025/2025_MandateForLeadership_FULL.pdf) was checked against SHA-256 `7f2e97507370bbadb109034ecda0085c5a2e5f3837cfb843da272c3a41523c4c`. The first indexing attempt encountered macOS system-wide file exhaustion. A new run used empty application, jobs and vector stores, fresh upload, fresh generation and fresh checks with the local MiniLM model weights and OpenAI gpt-6-luna. Original download matched all 4,721,064 bytes. All 922 pages and 2,595 vectors of 384 dimensions were present.

Two seeded samples of 600 passages each from the fresh document were encoded in original and descending character-length order, reversing test order on the second sample. The paired benchmark uses the same four CPU threads, local MiniLM model, masked mean pooling and batch size 100. It measures inference and tokenization separately from database writes. Aggregate CPU time fell from 58.63 to 52.61 seconds (10.3%). Wall time fell from 40.25 to 36.15 seconds (10.2%). Minimum corresponding vector cosine similarity was 0.9999999. Padded slots for the whole document at batch size 100 fell from 1,250,605 to 1,165,280. Character count is a proxy. Exact token lengths could improve grouping further.

The full model-loaded-to-storage-start interval rose from 133.45 to 268.46 seconds on a busy machine. Storage took about six seconds. End-to-end acceleration is unproven. Retrieval covered expected pages in 11/13 vector, 10/13 text and 9/13 hybrid searches, matching the earlier run.

## Verification and delivery

All 30 chapters and 110 portions completed in one generation job. The overview cited all 30 chapters. All 141 summary verification records passed integrity checks. The audit checked 5,483 evidence references including repeated references across levels and Q&A. Zero missing IDs, mismatched excerpt hashes or incorrect page intersections were found.

| Level | Supported | Unsupported | Contradicted | Uncited | Unchecked | Error |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Portions | 851 | 288 | 16 | 0 | 28 | 2 |
| Chapters | 289 | 191 | 14 | 10 | 13 | 1 |
| Overview | 20 | 10 | 1 | 0 | 0 | 0 |
| Retrieved answers | 40 | 4 | 0 | 2 | 0 | 0 |
| Reference-page answers | 36 | 11 | 0 | 0 | 0 | 1 |

All 26 answers passed structural checks. Eight of 13 in each context passed strict support, 16/26 overall versus 11/26 previously. Overview support was 20/31 versus 25/36 previously. The outputs changed, so these are descriptive comparisons.

The draft ZIP passed 41 file checks. A second empty server and a clean browser restored the ZIP. The overview with 31 findings survived reload and the downloaded PDF matched. The publication API correctly returned HTTP 409 for the unaccepted draft in Markdown, HTML and JSON. Accepted publication was not tested.

## Fixed controls

Fifty first-attempt cases used the same source-audited expectations as the previous run. Five additional legacy controls could not be uniquely aligned and were excluded. These are development controls, with human labels pending.

| Control | Previous | Current |
| --- | ---: | ---: |
| False approval | 1/23 | 0/23 |
| False rejection | 4/26 | 4/26 |
| Incomplete across 50 | 2 | 0 |
| Uncited correctly identified | 1/1 | 1/1 |

All four rejected positive controls failed again unchanged. The source review below preserves those original labels. Revised variants are diagnostic only.

* **FTC consent.** Separate the chapter’s privacy warning from the preferences of limited-government conservatives. The revised paraphrase still triggered a consent-scope objection. Quoting the tentative consent proposal directly resolved it.
* **SBA programs.** The report must be considered before congressional action. Explicit timing, actors and alternatives resolved the rejection.
* **FTC nonprice factors.** Preserve both appropriate circumstances and strong evidence. Restoring both and the passage’s modality passed.
* **FTC proof standard.** Similar proof is weaker than identical proof. The stronger claim merits rejection. Restoring similar passed.

## Generated claims

A second Luna pass reviewed all 31 overview findings, 59 sampled chapter findings and 92 cited Q&A findings. It used the same model, so it can share errors. I reviewed all 61 opposing supported-versus-revise decisions against the evidence. Of these, 37 favored the original decision, 15 remained ambiguous, five appeared falsely approved and four appeared falsely rejected. No overall error rate follows from a disagreement sample. Agreements and the full portion set were not independently adjudicated.

Likely false approvals were the causal link between export programs and job displacement, converting clarification into narrowing, a chapter-wide negative about Khan from limited passages, adding a supply-chain measure to a trade package, and treating criticism of appeals as an explicit proposal to simplify them. Likely false rejections involved attribution within a quoted EXIM report, a personnel recommendation’s purpose, implied tariff direction, and an author’s opposition expressed through a presidential recommendation.

Prioritize explicit scope for negative claims, distinguishing document proposals from later enactment, and separating quoted speakers from authorial recommendations. Recheck those changes against fresh held-out evidence before enabling automatic acceptance.

## Follow-up on disputed approvals

The v9 verifier and strict Q&A runner were evaluated using fresh model calls against the same stored source. This follow-up did not regenerate the chapters. Strict Q&A now requests JSON mode for OpenAI and DeepSeek and instructs the model to cite limitations and each sentence with individual bracketed IDs.

| First-attempt result | Observations |
| --- | --- |
| Prior negative controls | 22 correctly rejected, zero approved, one unavailable due to an input moderation execution error |
| Prior positive controls | 22 supported, four rejected |
| Uncited control | Correctly identified |
| Eight new negative controls | Seven rejected, one approved |
| Eight paired repairs | All supported |
| Q&A | 26 structured answers, 15 fully supported (9 reference, 6 retrieved) |

The unavailable endnote case was contradicted on an isolated repeat. Keep that repeat separate. The [new fixture](../../Helper_Scripts/Evals/configs/political_pdf_scope.v1.json) caught four of the five original disputed approvals on the final pass. The remaining question is whether an onshoring incentive supports listing reduced supply-chain reliance as an additional measure. The model accepted that inference in v7 and v9. The v8 single-quote requirement rejected both the disputed list and its supported repair. V9 allows multiple exact spans per list item. Leave this example open for human adjudication. Do not silently relabel it or treat tuned probes as a holdout.

The final 98 answer findings comprised 86 supported, nine unsupported, two contradicted and one above the cited evidence limit. None were uncited. The 15 fully supported answers compare with 16 on the earlier run. Fresh generation changes the claims being assessed. These results do not establish better overall accuracy. The mandatory review gate remains in place.

## December 12 follow-up on independent measures and qualifications

TASK-15505.6, PR [#3480](https://github.com/rmusser01/tldw_server/pull/3480). ADR assessment — no new ADR. This follows the proposed [ADR-152](../ADR/152-research-citation-bound-claims-verification.md) and preserves the separate human decision. See [repeat instructions](POLITICAL_PDF_MODEL_EVALS.md#verifying-distinct-measures-and-reviewer-corrections).

Fresh Luna calls used the stored, hash-checked 922-page PDF. The run repeated retrieval, generation and verification. It did not repeat upload, indexing, chapter generation or browser export. These are agent-audited development labels and a historical document split. No human acceptance is implied.

| First attempt | Unsupported claims approved | Supported claims rejected | Other |
| --- | ---: | ---: | --- |
| Original 50 | 0/23 | 2/26 | One uncited case caught |
| Scope pairs | 0/8 | 0/8 | Includes the disputed policy list |
| Additional targeted pairs | 0/3 | 0/3 | Contribution, timing, standard of proof |
| Historical two-document split | 0/9 | 1/7 | Previously exercised, provisionally labeled |

In v9 four of the original positives were rejected and one negative could not be checked. All checks completed in this run. The two original disagreements involve the FTC. One paraphrase broadens a comparison restricted to efficiencies justifying challenged practices. The other turns a similar standard into an identical one. Keep both prior labels for comparability pending human review. The historical manual excerpt establishes unpaid lunch but does not name the employer asserted in the claim. Its source identity needs adjudication.

The onshoring list and its repair both matched expectations in three trials. Twice the judge failed to bind exact evidence for some items, including legitimate items. Only once did the rationale explicitly distinguish a presumed effect from an enumerated policy. This shows a conservative outcome, with variability in the reasoning.

### Fresh answers and disputed findings

All 26 answers parsed. Nine of 13 reference-page answers and five of 13 retrieved answers passed every check, compared with nine and six in v9. Of 92 findings, 78 were supported, ten unsupported, one contradicted and three over the evidence limit. None lacked citations. Only one finding in this run referred to the PDF by its format. After correcting the speaker rule, a separate identical-text replay of H08 retrieved passed all three checks. Do not count the replay as a new full run.

- R04 retrieved used Kent Lassman’s passage to attribute an argument to Veronique de Rugy. The verifier can resolve the heading. The generation input had the passage without that heading. The additional attribution pair tests that distinction.
- R02 and R05 retrieved cited enough text and heading context to exceed the 16,000-character budget. These three findings remain unchecked.
- H06 reference pages warrants a second reviewer. The source first states a general board-representation goal and then limits a specific mechanism to large public companies. The verifier may have applied that limit too broadly.
- Keep the reviewer gate. Zero false approvals on fixed negative controls does not establish a zero error rate for generated answers. The changed answer mix also prevents inferring an improvement in answer quality.

### Usability follow-up

The editable passage preview supports recognition and user control. Hash checks and duplicate protection help prevent accidental insertion. Component tests cover overview and section edits, stale and imported evidence, keyboard focus, explicit save and separate export. This interaction has not had a new uncoached VIP session.
