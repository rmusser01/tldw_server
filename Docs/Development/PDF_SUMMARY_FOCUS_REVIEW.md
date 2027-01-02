# Summary evidence and comparison length

**19 December 2026 · TASK-15505.52 · [Scored revision becf452319f](https://github.com/rmusser01/tldw_server/commit/becf452319f6343c38dffc32ac73aa592303dd85)**

On Mandate, Luna produced **35/45** usable first answers and DeepSeek produced **42/45**, down from [42 and 43 in the previous trial](PDF_CONCISE_ANSWERS_REVIEW.md). Shortening comparisons exposed a tradeoff. On the chief of staff and OMB question, the median dropped from 376.5 to 195.5 words, while usable answers fell from six to one. The two writers scored **18/30 and 20/30** respectively on five PDFs they had not seen in these trials. Three questions accounted for 18 of those 22 misses.

The scored build recovers short named lists and a relevant first sentence from a long adjoining paragraph. For ordinary comparisons it asks the writer to budget the evidence rows before drafting. Explicit requests for more detail, a specific length or a structured format take precedence. The [follow-up](#follow-up-on-changed-inputs) addresses a clipped subgroup label and the loss of qualifications during shortening. Its measurements are separate from the first attempts.

## Mandate

Each pass contains 15 questions. Pages counts retrievals covering every target page. Placed counts automated citation placement passes. Checked counts complete automated verdicts and Approved counts positive verdicts. The last five columns report passage review. The [frozen NotebookLM reference](../../Helper_Scripts/Evals/configs/mandate_15.v1.json) scored 8/15 on a single earlier pass. We did not rerun NotebookLM.

| Pass | Pages | Placed | Checked | Approved | Correct | Complete | Claims cited | Citations support claims | Usable |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Luna 1 | 15 | 15 | 10 | 9 | 14 | 15 | 15 | 14 | 14 |
| Luna 2 | 15 | 14 | 11 | 10 | 10 | 14 | 14 | 10 | 10 |
| Luna 3 | 15 | 14 | 12 | 10 | 12 | 15 | 15 | 12 | 11 |
| DeepSeek 1 | 15 | 15 | 11 | 10 | 15 | 13 | 15 | 15 | 13 |
| DeepSeek 2 | 15 | 15 | 9 | 7 | 15 | 14 | 15 | 15 | 14 |
| DeepSeek 3 | 15 | 15 | 13 | 12 | 15 | 15 | 15 | 15 | 15 |

Fourteen of 15 initial passage sets matched the preceding trial. Only the Chapter 1 summary gained text, a sentence about communications with DOJ in P5. Eight questions passed all six times. Luna passed nine questions on every pass and DeepSeek passed thirteen. The identical inputs within each set of repeats let us see where the answer varies.

| Question | What cost a usable answer |
| --- | --- |
| R02 | Luna 2 attached the majority disagreement to restoring authority. P10 attaches it to adding regional offices. |
| R03 | Luna 2 and 3 gave both years but dropped one of two conditions behind the warning in P7. |
| R04 | Luna 2 and 3 removed the restriction to foreign beneficiaries in P3. |
| H06 | DeepSeek 1 omitted the nonvoting supervisory seat at large publicly traded corporations. The median fell from 259 to 169 words. |
| H08 | The Luna 2 service request failed during input moderation. |
| X01 | Two Luna answers widened management of procurement policy to management of procurement. A third replaced developing a regulatory agenda and reviewing new regulatory actions with developing those actions. Two DeepSeek answers omitted how authority and responsibility are assigned. |
| S01 | Luna 3 used 184 words against a maximum of 180. |

## Five fresh PDFs

Each pass contains two questions per PDF. The question bank covers grain stocks, emergency department visits, copper, aircraft safety and a tropical cyclone. All target pages appeared on every pass. Only seven questions had every literal evidence anchor, with 54 of 65 anchors present in total. The same anchors reached the writers.

| Pass | Pages | Placed | Checked | Approved | Correct | Complete | Claims cited | Citations support claims | Usable |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Luna 1 | 10 | 10 | 10 | 8 | 8 | 6 | 10 | 7 | 5 |
| Luna 2 | 10 | 10 | 8 | 6 | 8 | 8 | 10 | 6 | 6 |
| Luna 3 | 10 | 10 | 7 | 6 | 8 | 8 | 10 | 7 | 7 |
| DeepSeek 1 | 10 | 10 | 8 | 8 | 8 | 8 | 10 | 8 | 7 |
| DeepSeek 2 | 10 | 9 | 6 | 6 | 7 | 7 | 9 | 7 | 6 |
| DeepSeek 3 | 10 | 10 | 7 | 6 | 9 | 7 | 10 | 9 | 7 |

- **Grain stocks.** The table answer lacked all six exact values. The retrieved note 2 describes an unallocated category in a different table. The summary passage began inside the label for durum wheat and omitted the all-wheat paragraph. Four answers reported 71.1 million bushels as the all-wheat total. Two recognized insufficient evidence. The PDF gives 2.12 billion bushels.
- **Copper.** The statistics passage stopped at primary refinery production before the three requested rows. All six answers lacked the figures. Three cited an estimate marker without the definition. All six production summaries passed.
- **Emergency visits.** All six answers to the age-specific table question passed. One summary reversed the ambulance comparison and ran to 163 words. Another cited the direction of the difference without the percentages. P4 has the percentages.
- **Aircraft and weather.** One Luna answer omitted how lift loss can prevent takeoff. One DeepSeek cyclone comparison failed during input moderation. All twelve summaries passed.

## Live regression checks

In a separate check, each writer answered three earlier table questions and two earlier summaries on the live service. These ten answers are separate controls.

| Control | Result against the passages |
| --- | --- |
| Acreage | Both writers supplied all four values, units, harvest qualification and three definitions. The verifier flagged correct arithmetic. One attribution lacked support in the cited passage. |
| Health figure | Both gave the requested values, intervals and definitions. The compound marker in P10 remained flattened. DeepSeek cited the P11 key alone for the row association. P9 belongs to the preceding table. |
| Orchards | Both writers gave the two pairs of quantities, units and the Michigan note on the first year of estimates. |
| Health summary | Both covered all four comparisons with the correct age groups in 110–160 words. P2 contained the full list. |
| Storm summary | Both recovered the 27-knot motion along with the pause, expansion and intensification. Luna used 164 words, DeepSeek 134. The ceiling was 160. |

The earlier table repairs retained the requested numbers and notes across six answers. Two received automated approval, three were flagged and one verdict was incomplete. Row attribution and automated verification remain fallible. The new grain and copper misses show why checking the requested cells is necessary even when retrieval found the right page.

## Fixed summary evidence

| Question | Planner passages | Outline claims | Writer passages | Writer hash prefix | Luna usable | Luna distinct | DeepSeek usable | DeepSeek distinct |
| --- | ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: |
| S01 | 13 | 7 | 6 | 038c4cbaf307 | 2 | 3 | 3 | 3 |
| stocks:Q2 | 13 | 3 | 3 | 64f82d502db4 | 0 | 3 | 0 | 3 |
| visits:Q2 | 18 | 6 | 6 | f8240223d121 | 1 | 3 | 3 | 3 |
| copper:Q2 | 10 | 4 | 2 | 3b551ca1a7d0 | 3 | 3 | 3 | 3 |
| safety:Q2 | 4 | 2 | 2 | 15e56d00bcd1 | 3 | 3 | 3 | 3 |
| cyclone:Q2 | 14 | 6 | 2 | f8ee091c517c | 3 | 3 | 3 | 3 |

Each writer produced three distinct texts for each brief with the same outline and passages. Of 36 first summaries, 34 met the word limits and 27 passed all five review checks. The verifier approved 98 of the 150 first attempts across both panels. Passage review found 21 of those approvals unusable. Seventeen separate suggested revisions converted two misses to passes. Neither revision scores nor the successful retries of two HTTP 503 requests replace any first result.

## Follow-up on changed inputs

The PR keeps [the version that preserves scope and authority](https://github.com/rmusser01/tldw_server/commit/0b3486ea4a15dac8eca6d27b913c49aae0f7b0e3). The initial result led to two changes. First, restore clipped bold labels and recover an explicitly named adjacent paragraph on the same page, within the original expansion budget. A page-one hit can reach the total even when a subgroup begins on page two. Second, ask the writer to remove optional examples first, keeping the decision maker, the full object of each action and all parts of a joint condition.

The local builds used for the two follow-ups were `46f2314f993` and `8e809d31cf5`. Their links point to the equivalent commits after replaying the unpublished work on PR head `b5ba7357a23`. The two application files and evaluation runner match the tested versions byte for byte. The surrounding server changed during integration. The live scores describe the recorded builds.

We reused the fresh trial index for two diagnostic checks. Each preflight verified 200 exact offsets. Nineteen questions had unchanged evidence and guidance throughout. In the retained version only the grain summary gained passages, and only the five comparisons below changed drafting instructions. Both writers ran three times on each changed input, with no rewrites. The comparisons kept the same passages. We then tested a [stricter closing instruction](https://github.com/rmusser01/tldw_server/commit/0f06b897626d9502c143da070085aa3914519488) on those five comparisons alone, also three times per writer. These were known examples by then. Neither check changes the original scores.

**Grain summary.** P5 now contains the all-wheat total and P6 starts with the complete durum label. The panel reached 55/65 literal anchors, with all anchors present on eight questions. One new shared outline contained six claims. All six attempts used the same four passages and messages (hash prefix `7072d9c5206f`). Both writers consistently reported 2.12 billion bushels and the 6% increase, included the corn and soybean details and used 120–135 words. Previously none passed. The new grain and copper table questions still lack the requested rows.

**Comparison checks.** Each cell gives usable answers out of six and the median prose word count of returned answers. An empty response counts as a miss and has no length. The default length is a drafting target. None of these five questions gave a word limit.

| Comparison | Original | Retained | Stricter experiment |
| --- | ---: | ---: | ---: |
| R03 · competitiveness reports | 4/6 · 133.5 | 5/6 · 130.5 | 4/6 · 125.5 |
| H06 · worker representation | 5/6 · 169 | 6/6 · 197 | 3/6 · 149 |
| X01 · chief of staff and OMB | 1/6 · 195.5 | 5/6 · 230.5 | 3/6 · 130 |
| Safety · wing ice | 5/6 · 93.5 | 6/6 · 90.5 | 6/6 · 99.5 |
| Cyclone · intensification | 5/6 · 98 | 6/6 · 106 | 5/6 · 86 |
| **All five** | **20/30 · 149** | **28/30 · 146** | **21/30 · 127** |

The retained version produced 14/15 usable comparisons per model. Luna 2 still dropped a joint condition in R03 and DeepSeek 2 omitted clear lines of authority in X01. Only 16/30 were at most 150 words. Relative to the preceding trial, the X01 median fell from 376.5 to 230.5 words and the maximum from 531 to 361. H06 fell from 259 to 197 at the median. Long comparisons remain a limitation.

The stricter instruction removed the detailed duty checklist and targeted two sentences per side. It put 24/29 returned answers within 150 words but lost the quorum argument, who elects a board member, how authority is assigned or support for a pressure caveat in individual answers. One DeepSeek H06 request returned a moderation 503. The separate retry succeeded. Even counting that answer would leave a substantial loss of coverage. The PR therefore retains the version with more usable comparisons. No grade combines the best answers from different builds.

## First attempts by question

The five digits mean **accuracy, completeness, citation coverage, citation support and usability**, in that order. A one means pass. Usability requires all four checks plus the requested format and length. A service failure scores zero throughout.

| Question | Luna 1 | Luna 2 | Luna 3 | DeepSeek 1 | DeepSeek 2 | DeepSeek 3 |
| --- | --- | --- | --- | --- | --- | --- |
| R01 | 11111 | 11111 | 11111 | 11111 | 11111 | 11111 |
| R02 | 11111 | 01100 | 11111 | 11111 | 11111 | 11111 |
| R03 | 11111 | 01100 | 01100 | 11111 | 11111 | 11111 |
| R04 | 11111 | 01100 | 01100 | 11111 | 11111 | 11111 |
| R05 | 11111 | 11111 | 11111 | 11111 | 11111 | 11111 |
| H01 | 11111 | 11111 | 11111 | 11111 | 11111 | 11111 |
| H02 | 11111 | 11111 | 11111 | 11111 | 11111 | 11111 |
| H03 | 11111 | 11111 | 11111 | 11111 | 11111 | 11111 |
| H04 | 11111 | 11111 | 11111 | 11111 | 11111 | 11111 |
| H05 | 11111 | 11111 | 11111 | 11111 | 11111 | 11111 |
| H06 | 11111 | 11111 | 11111 | 10110 | 11111 | 11111 |
| H07 | 11111 | 11111 | 11111 | 11111 | 11111 | 11111 |
| H08 | 11111 | 00000 | 11111 | 11111 | 11111 | 11111 |
| X01 | 01100 | 01100 | 01100 | 10110 | 10110 | 11111 |
| S01 | 11111 | 11111 | 11110 | 11111 | 11111 | 11111 |
| stocks:Q1 | 00100 | 00100 | 00100 | 00100 | 00100 | 00100 |
| stocks:Q2 | 10110 | 01100 | 01100 | 01100 | 01100 | 10110 |
| visits:Q1 | 11111 | 11111 | 11111 | 11111 | 11111 | 11111 |
| visits:Q2 | 01100 | 11100 | 11111 | 11111 | 11111 | 11111 |
| copper:Q1 | 10100 | 10100 | 10100 | 10110 | 10110 | 10110 |
| copper:Q2 | 11111 | 11111 | 11111 | 11111 | 11111 | 11111 |
| safety:Q1 | 10110 | 11111 | 11111 | 11111 | 11111 | 11111 |
| safety:Q2 | 11111 | 11111 | 11111 | 11111 | 11111 | 11111 |
| cyclone:Q1 | 11111 | 11111 | 11111 | 11111 | 00000 | 11111 |
| cyclone:Q2 | 11111 | 11111 | 11111 | 11111 | 11111 | 11111 |


## Reproduce the comparison

Follow the [Mandate guide](MANDATE_15_REVIEW.md) and [multi-PDF guide](PDF_CORPUS_REVIEW.md). Use the [ten frozen questions](../../Helper_Scripts/Evals/configs/pdf_summary_focus_10.v1.json) with the publisher URLs, file hashes and page fingerprints in that bank. Its SHA-256 is `3fa717446e4c181031c6dedc93850832ae3a5d04f6be5bcde1d2b3996df4feb6`. It was frozen before live retrieval and is now a regression set. For another held-out test, freeze a different bank before inspecting any results.

1. Start from the scored revision with fresh databases, workspaces, uploads, embeddings and responses. Reuse only local model weights. Wait for extracted text, full-text search, vector and citation readiness. Search one PDF per question. Use eight hybrid results at alpha 0.5, with generation and caching off during retrieval. Check each result and each passage against the exact character interval in the stored text. The first preflight verified 200 hits.
2. Generate one Luna outline for each short summary. All six plans succeeded on the first attempt. Freeze them and check that both writers receive identical messages for all three passes. GPT-6 Luna used medium reasoning and a 16,384-token output allowance. DeepSeek Flash used 128,000. Luna also verified both writers. These are requested caps.
3. Use the runner’s prose count, which excludes standalone citation markers and list numbers. Preserve the whole first answer. Count a failed service request as a miss. Keep any revision and recovery separate. The 150 first attempts include no selection among repeats.
4. Review the actual cited passages for speaker, action, affected group, time, units, direction, exceptions and qualifications. Check the PDF when a passage is incomplete. A correct fact found elsewhere in the PDF can still lack support in the cited passage. An accurate admission that a requested fact is missing still fails completeness.

One assistant graded answers after shuffling model and pass labels per question. Prior results, retrieval checks and some service outcomes were known. Repeated answers share questions, evidence, a planner and a verifier. They cannot isolate a single cause of score changes, measure agreement between reviewers or establish a general model ranking.

ADR assessment — No new ADR. [ADR-053](../ADR/053-rag-cross-source-fusion.md) and [ADR-138](../ADR/138-chat-horizon-4-native-fork-sync-v2-citations-roleplay-media-and-spec-voice.md) retain their existing boundaries. The [proposed citation verification ADR](../ADR/152-research-citation-bound-claims-verification.md) describes the verification boundary. Changes are confined to local evidence selection and writing instructions.
