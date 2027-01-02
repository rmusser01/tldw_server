# PDF answer completeness, table labels and footnotes

**18 December 2026 · [Evaluated commit 7e49d4a33a5](https://github.com/rmusser01/tldw_server/commit/7e49d4a33a539e1877972fa54c0da9a82558a24a) · TASK-15505.49**

On Mandate, **Luna improved from 33 to 37 usable first attempts out of 45** and **DeepSeek improved from 41 to 43**. The number of complete answers across both writers rose from 84/90 to 89/90. The biggest gain came from keeping multiple duties for the same actor. The main tradeoff was much longer answers on that question.

On the five previously unseen PDFs, **Luna scored 19/30 and DeepSeek 24/30**. All six sleep-table answers kept the footnote separate from the percentage. All six cherry-table answers preserved the correct group labels and values but lacked a requested footnote definition. The verifier approved every one of those incomplete answers.

## First attempts on Mandate

| Pass | Pages | Placed | Checked | Approved | Correct | Complete | Claims cited | Citations support claims | Usable |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Luna 1 | 15 | 15 | 14 | 13 | 13 | 15 | 15 | 13 | 12 |
| Luna 2 | 15 | 15 | 12 | 9 | 14 | 15 | 15 | 14 | 13 |
| Luna 3 | 15 | 15 | 13 | 10 | 14 | 14 | 15 | 14 | 12 |
| DeepSeek 1 | 15 | 15 | 11 | 8 | 14 | 15 | 15 | 14 | 14 |
| DeepSeek 2 | 15 | 15 | 15 | 12 | 15 | 15 | 15 | 15 | 15 |
| DeepSeek 3 | 15 | 15 | 12 | 9 | 14 | 15 | 15 | 14 | 14 |

Each pass contains 15 questions. **Pages** counts questions for which retrieval covered every target page. **Placed** counts answers that passed citation placement checks. **Checked** and **Approved** count complete and positive automated verdicts. The remaining five columns are separate judgments from a single reviewer. Usable answers must satisfy the first four review criteria as well as explicit requirements such as length.

The [preceding trial](PDF_SCOPE_AND_BUDGET_REVIEW.md) scored Luna 12, 11 and 10 and DeepSeek 14, 13 and 14. The [frozen NotebookLM result](../../Helper_Scripts/Evals/configs/mandate_15.v1.json) is 8/15 from a single earlier evaluation. The older Luna baseline in the runner predates both trials.

The initial passage hashes matched the preceding trial on all 15 questions. The 14 focused prompts changed. For the short summary, the planning request and writer passages were unchanged, but the new shared outline differed. Generation also varied across repeats, so these results alone cannot establish how much of the improvement came from the prompt.

| Question | Previous usable | Current usable | What the passages showed |
| --- | ---: | ---: | --- |
| X01 · Chief of staff and OMB | 1/6 | 6/6 | All drafts identify both staffs, the lines of authority and the unified OMB position. The congressional communications role now has support in P9. |
| H03 · CDC | 4/6 | 6/6 | All six retain the firewall in P2 and distinguish publication from restricted policy recommendations. |
| R03 · Competitiveness reports | 4/6 | 5/6 | One answer drops the first half of a two-part condition in P7. |
| R04 · Private financing | 2/6 | 3/6 | Three answers lose the restriction in P3 to foreign recipients. Giving examples of foreign firms still leaves the claim too broad. |
| R02 · Regional authority | 6/6 | 5/6 | One answer generalizes an objection to New Deal and subsequent agencies to federal bodies. |
| H01 · Commerce | 6/6 | 5/6 | One answer presents a forecast of increased competition without attributing it to the chapter as the rubric requires. |
| S01 · White House Office | 3/6 | 2/6 | Luna wrote 193, 195 and 191 words against a 180-word maximum. One DeepSeek answer characterized a description of policy coordination as established policy. |

The other eight questions passed all six times in both trials. The median length across the 84 non-summary answers moved from 74 to 75 words using the runner’s prose counter. **X01 grew from a median of 220 to 604 words**, with a current range of 429–701. There is no word limit on that comparison. Some drafts repeat evidence about liaison duties that goes beyond the central question. The extra length is a cost of the improved coverage.

## First attempts on five new PDFs

Each pass contains ten questions, one focused answer (Q1) and one 110–160 word summary (Q2) per PDF.

| Pass | Pages | Placed | Checked | Approved | Correct | Complete | Claims cited | Citations support claims | Usable |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Luna 1 | 10 | 9 | 8 | 5 | 9 | 7 | 9 | 9 | 7 |
| Luna 2 | 10 | 10 | 10 | 6 | 10 | 8 | 10 | 10 | 5 |
| Luna 3 | 10 | 10 | 10 | 6 | 9 | 9 | 10 | 9 | 7 |
| DeepSeek 1 | 10 | 10 | 7 | 6 | 9 | 8 | 10 | 9 | 8 |
| DeepSeek 2 | 10 | 10 | 10 | 8 | 9 | 9 | 10 | 9 | 8 |
| DeepSeek 3 | 10 | 10 | 9 | 8 | 10 | 8 | 10 | 10 | 8 |

Before generation, all 200 retrieved excerpts for the 25 questions matched their source offsets. The new panel had 51/53 expected text markers in both retrieval and writer evidence in every pass. The two misses had different consequences.

| Document | Q1 usable | Q2 usable | Evidence and failures |
| --- | ---: | ---: | --- |
| USDA sheep and goats | 6/6 | 5/6 | All five measures retained their units, years and both notes. One inventory summary ran to 162 words. |
| NCHS adult sleep | 6/6 | 6/6 | P6 separates note 1 from 58.2%. P7 gives both definitions. All answers preserved the confidence intervals. The chart text in P3 still reads 158.2 and some unrelated cells with multiple references remain fused. |
| USGS warning systems | 6/6 | 3/6 | Formatting inside `M4.0` defeated the literal check but P7 retained both inequalities. One summary exceeded the limit, one turned a monitoring goal into an accomplished fact and one implied that webcam data would also go to the tsunami centers. |
| Federal courts | 4/6 | 1/6 | Two answers omitted the Senate’s role in appointments. The summaries had one timeout, two length misses, one missing civil and criminal comparison, and one that broadened jurisdiction over categories into a claim about nearly all cases while omitting the trial role. |
| USDA noncitrus fruit | 0/6 | 6/6 | All six drafts correctly assigned the four tonnages to Fresh and Processed and acknowledged the missing Michigan note. All six highlights summaries covered the rates, rankings and shares. |

**Why the cherry footnote was lost.** P7 ends at character 62,471. A separate line defining the abbreviation for unavailable data interrupts the sequence of numbered notes. The Michigan definition starts with “Estimates began” at offset 62,496 and gives 2024. Another table on that page reuses note 1, so a page-wide match is ambiguous. P8 starts at 63,140 with only the year from the later table. The safe response was to acknowledge the gap. It still leaves one requested part unanswered. The bank and application stayed fixed once this panel was opened.

## Repeated summaries and verification

For each question, hashes of the evidence and common request body matched across all six passes after excluding provider, model, model options and token ceiling. The six summary prompts also matched byte for byte within each question, including the outline. The table gives the first 12 hexadecimal digits of each message digest. Versions counts distinct nonempty drafts across three attempts per writer.

Luna passed **9/18** short summaries and DeepSeek **14/18**. Across all 25 questions Luna passed all three times on 15, varied on seven and passed none on three. DeepSeek passed all three times on 20, varied on four and passed none on one. The sample measures variation with a fixed outline and index. It does not measure how often the planner itself changes.

| Case | Initial passages | Outline claims | Writer passages | Message hash | Luna usable | Luna versions | DeepSeek usable | DeepSeek versions |
| --- | ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: |
| S01 | 13 | 7 | 4 | 0979146d1aa6 | 0 | 3 | 2 | 3 |
| flocks:Q2 | 10 | 7 | 4 | 523f4ab895e4 | 2 | 3 | 3 | 3 |
| survey:Q2 | 10 | 7 | 3 | fca7810faf1b | 3 | 3 | 3 | 3 |
| quake:Q2 | 20 | 8 | 6 | 93286784a656 | 1 | 3 | 2 | 3 |
| courts:Q2 | 11 | 7 | 4 | 7210b8f9c76f | 0 | 2 | 1 | 3 |
| orchards:Q2 | 12 | 6 | 1 | 7e4495825c06 | 3 | 3 | 3 | 3 |

**Failures and verification.** Of 150 first attempts, 149 returned valid structured answers. One Luna court summary received HTTP 502 after 90.79 seconds. The server recorded an upstream read timeout. It remains a zero in the first pass. There were no answer retries. Of 149 verification requests, 131 evaluated every claim. The verifier approved 100 drafts, including 13 that failed review. Six of those 13 lacked the cherry note. A positive verdict on cited claims cannot guarantee that every requested part was answered.

**Separate revisions.** Of 22 suggested rewrites, 15 passed review. Five turned a failure into a pass and two turned a pass into a failure by breaking the length requirement. Four revisions lacked a complete automated check. Of the 14 that passed both automated gates, 12 passed review. No revision replaced an initial score.

**DeepSeek budget.** All 75 first attempts and 11 revisions finished with a stop reason at the 128,000-token setting. Four first attempts and four revisions used more than the earlier 32,768 allowance. The largest observed completion used 45,535 tokens. The higher allowance provided room to finish. It did not ensure compliance with word limits.

## Review by question

The digits show accuracy, completeness, citation coverage, citation support and usability, in order. A 1 means pass. Only `11111` counts as usable. A supported answer outside its word limit receives `11110`.

| Question | Luna 1 | Luna 2 | Luna 3 | DeepSeek 1 | DeepSeek 2 | DeepSeek 3 |
| --- | --- | --- | --- | --- | --- | --- |
| R01 | 11111 | 11111 | 11111 | 11111 | 11111 | 11111 |
| R02 | 01100 | 11111 | 11111 | 11111 | 11111 | 11111 |
| R03 | 11111 | 11111 | 01100 | 11111 | 11111 | 11111 |
| R04 | 01100 | 01100 | 11111 | 11111 | 11111 | 01100 |
| R05 | 11111 | 11111 | 11111 | 11111 | 11111 | 11111 |
| H01 | 11111 | 11111 | 10110 | 11111 | 11111 | 11111 |
| H02 | 11111 | 11111 | 11111 | 11111 | 11111 | 11111 |
| H03 | 11111 | 11111 | 11111 | 11111 | 11111 | 11111 |
| H04 | 11111 | 11111 | 11111 | 11111 | 11111 | 11111 |
| H05 | 11111 | 11111 | 11111 | 11111 | 11111 | 11111 |
| H06 | 11111 | 11111 | 11111 | 11111 | 11111 | 11111 |
| H07 | 11111 | 11111 | 11111 | 11111 | 11111 | 11111 |
| H08 | 11111 | 11111 | 11111 | 11111 | 11111 | 11111 |
| X01 | 11111 | 11111 | 11111 | 11111 | 11111 | 11111 |
| S01 | 11110 | 11110 | 11110 | 01100 | 11111 | 11111 |
| flocks:Q1 | 11111 | 11111 | 11111 | 11111 | 11111 | 11111 |
| flocks:Q2 | 11111 | 11110 | 11111 | 11111 | 11111 | 11111 |
| survey:Q1 | 11111 | 11111 | 11111 | 11111 | 11111 | 11111 |
| survey:Q2 | 11111 | 11111 | 11111 | 11111 | 11111 | 11111 |
| quake:Q1 | 11111 | 11111 | 11111 | 11111 | 11111 | 11111 |
| quake:Q2 | 11111 | 11110 | 01100 | 11111 | 01100 | 11111 |
| courts:Q1 | 10110 | 10110 | 11111 | 11111 | 11111 | 11111 |
| courts:Q2 | 00000 | 11110 | 11110 | 00100 | 11111 | 10110 |
| orchards:Q1 | 10110 | 10110 | 10110 | 10110 | 10110 | 10110 |
| orchards:Q2 | 11111 | 11111 | 11111 | 11111 | 11111 | 11111 |


## What changed

**Focused answers.** The earlier instructions asked for one evidence row per actor and requested issue. That allowed a single example to stand in for several duties performed by the same actor. The shared prompt now asks for a row per independent action. For multi-part questions the writer also gets a short final check pointing to passages with obligations, alternatives and conditions. The check supplies IDs and fixed instructions only. The writer must still decide relevance and cite the supporting text. It adds no provider call. Short plain-language summaries keep their separate outline workflow.

**Table retrieval.** Unrelated hits previously consumed the shared 3,200-character allowance before the locator could finish a named table. A uniquely matched table in a single owned PDF now reserves its space first. The locator can keep adjoining numbered definitions with quotation markers, superscripts or no whitespace after the number. Page, total length and reference checks still apply. Oversized tables and definitions separated by other tables can remain incomplete.

**Numeric footnotes.** Flattened Markdown alone cannot distinguish 12.6 from a raised 1 followed by 2.6. The native PDF ingestion path checks character size, baseline and spacing on the original physical page. It marks the leading number as a superscript only for a unique matching line and cell with an attached definition. It keeps ambiguous cells unchanged. This happens before normalization, hashing, page mapping and indexing. Existing stored documents need fresh ingestion to gain this correction. It does not reconstruct arbitrary OCR, ranges of note numbers or lists of references.

The implementation uses no document names, benchmark IDs or expected facts. Regression fixtures use transit fares, weather, visitor counts, port officials and other unrelated material.

### Live controls on the earlier PDFs

The [preceding trial](PDF_SCOPE_AND_BUDGET_REVIEW.md) found every expected literal marker on two questions that failed all six times. To check the actual evidence, the pilot freshly ingested both documents in separate workspaces. The committed server repeated the four searches, and all 32 hits matched their canonical character ranges. These checks did not generate answers or contribute to either score.

| Earlier question | First hit, physical page and half-open range | Input to the writer after passage splitting |
| --- | --- | --- |
| Citrus Q1 | PDF 7 · [7812, 9435) | P3 now contains the US group label, units and all four requested quantities. P4 has the two definitions. |
| Usual care Q1 | PDF 9 · [14463, 15819) | P12 separates the raised references from 2.6 and 0.7. P13 contains the matching definitions for Figure 4. |

## Reproduction and limitations

Follow the [Mandate guide](MANDATE_15_REVIEW.md) and the [multi-PDF procedure](PDF_CORPUS_REVIEW.md#compare-writers-on-one-fixed-outline). The [new bank](../../Helper_Scripts/Evals/configs/pdf_structure_10.v1.json) contains publisher links and PDF and page fingerprints. Its SHA-256 is `711f5454c3872ea805f7952ab15b9438435ada7c4f080055b1ecab046ba4ceb3`. Freeze new sources before another held-out assessment. This bank is now suitable for regressions.

A fresh local server, database, uploaded files, workspace bindings and vector index were used. Indexing started with the working changes before the application commit. The planning, generation, verification and final diagnostic searches ran on `7e49d4a33a5`. The embedding weights were local all-MiniLM-L6-v2. Each question used its own document, eight hybrid hits, equal lexical and vector weights and no answer cache. All passes shared the new index. Question references and grades remained outside writer requests.

Luna (`gpt-6-luna`, medium reasoning, 16,384 output tokens) prepared the outlines and verified both writers. DeepSeek used `deepseek-flash` and a 128,000-token allowance. The first livestock outline was rejected because individual source fields contained multiple IDs. A single retry with the identical request body passed. The rejected response was retained. Seven planning calls yielded six shared outlines, all before any scored answers. The outline retry contributes no answer to the score.

One assistant reviewed first attempts and proposed revisions separately against their cited passages with writer labels shuffled per question. The previously seen cases and some service outcomes were known. The shared planner and verifier, repeated evidence, small samples and one reviewer limit generalization. The new panel differs in difficulty from the earlier panel. Do not interpret differences in totals across those two panels as a controlled comparison.

ADR assessment for TASK-15505.49 — no new decision. [ADR-053](../ADR/053-rag-cross-source-fusion.md), [ADR-138](../ADR/138-chat-horizon-4-native-fork-sync-v2-citations-roleplay-media-and-spec-voice.md) and [proposed ADR-152](../ADR/152-research-citation-bound-claims-verification.md) cover the unchanged ranking, attribution and verification boundaries.
