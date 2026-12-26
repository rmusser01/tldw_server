# Named table rows and comparison length

**20 December 2026 · TASK-15505.53 · [PR 3480](https://github.com/rmusser01/tldw_server/pull/3480)**

The cold storage question went from **0/6 to 6/6 usable** on a separate replay. The revised lookup found the header, dates, scale and the requested rows in the same table. For the three repeated Mandate comparisons, median prose length fell from **179.5 to 173 words** and the longest answer from **361 to 229** against the prior retained version. Usability held at 16/18. One more answer missed a completeness check. These small samples do not establish a lossless reduction.

## What changed

The locator distinguishes a longer title from its suffix when they end at the same position in the question. Duplicate titles and separate requests still prevent a unique match. The locator excludes caption words when choosing an explicitly requested group. For tables longer than the available context, it can keep the header and row group as separate source spans. It can also keep a unique scale or a matching estimate legend. The original character budget and citation offsets still apply.

The comparison instructions ask for a private map of requested facts before writing. A second instruction targets short claims for prose without table markup. It preserves joint conditions and scope and leaves explicit format and length requests alone. The writer can still exceed the suggested length. Regression fixtures use topics such as railway costs and purchase approvals.

## Follow-up checks

After the first trial I retired the five PDFs as a held-out set. Running retrieval again changed just the cold storage passage set. I repeated that question and the three affected Mandate comparisons three times per writer, with the original index. P11 now gives the cold storage headers and units. P14 gives the turkey and poultry values. All six answers cited both correctly. Automated verification flagged all six. The other nine panel answers per pass retain their original scores.

The comparison passages matched across runs and the [prior retained version](PDF_SUMMARY_FOCUS_REVIEW.md#follow-up-on-changed-inputs). Each cell gives usable answers and median words. The last row combines these three questions only.

| Comparison | Prior version | First trial | Retained follow-up | Additional experiment |
| --- | ---: | ---: | ---: | ---: |
| R03 · report arguments | 5/6 · 130.5 | 3/6 · 135 | 5/6 · 108.5 | 3/6 · 109 |
| H06 · worker representation | 6/6 · 197 | 6/6 · 214.5 | 6/6 · 181.5 | 5/6 · 168 |
| X01 · chief of staff and OMB | 5/6 · 230.5 | 5/6 · 287 | 5/6 · 186 | 5/6 · 206 |
| **Combined** | **16/18 · 179.5** | **14/18 · 211.5** | **16/18 · 173** | **13/18 · 161** |

The retained version shortened all three medians, but just four of 18 answers met the 150-word target. Luna and DeepSeek each passed eight of nine. One Luna answer lost the board quorum argument and weakened a joint condition in R03. One DeepSeek answer left out the assignment of authority in X01. That left 16/18 complete, down from 17/18 previously. The additional experiment explicitly asked for the premise of each argument and the division of responsibility. It reached 17/18 complete but widened some claims or lost qualifications, leaving only 13/18 usable. I excluded that experiment from the PR.

## First attempts

| Writer | Mandate, out of 15 | Total | New PDFs, out of 10 | Total |
| --- | --- | ---: | --- | ---: |
| GPT-6 Luna | 12, 12, 12 | 36/45 | 8, 8, 8 | 24/30 |
| DeepSeek Flash | 14, 15, 14 | 43/45 | 9, 7, 6 | 22/30 |

The [preceding full run](PDF_SUMMARY_FOCUS_REVIEW.md) scored 35 and 42 on Mandate. The frozen NotebookLM comparison is one pass at 8/15. NotebookLM passed R04, which Luna missed each time, and H01, which DeepSeek missed once. Different held-out panels cannot establish a gain or regression across trials.

On Mandate, Luna dropped one of two conditions in a warning in R03, applied a statement about foreign beneficiaries too broadly in R04 and wrote 188, 210 and 200 words for the 120–180 word brief. DeepSeek cited the breakup heading without the downsizing passage in H01 and omitted who assigns authority and responsibility in one X01 comparison. Ten Mandate questions passed all six times.

### New PDFs

| Source | Table | Summary | What failed |
| --- | ---: | ---: | --- |
| USDA cold storage | 0/6 | 6/6 | The numeric rows reached the writers without the header and units. Three answers supplied accurate numbers without sufficient cited support. Three left requested details unresolved. |
| USGS aluminum | 5/6 | 3/6 | One answer missed the scale citation. Three summaries described packaging as the entire remainder after transportation. It accounts for 23% of all uses. |
| NCHS mortality | 6/6 | 4/6 | One answer cited a passage without the added death count. One used 109 words with a lower bound of 110. |
| Census new home sales | 6/6 | 5/6 | One summary used 165 words, five over the limit. |
| NHC Idalia | 6/6 | 5/6 | The landfall passage said “that day”. The answer needed a citation for the calendar date it supplied. |

All 25 questions had the expected page coverage and all 66 panel anchors appeared. Those checks missed the absence of column metadata in the cold storage case. Identical writer inputs still produced different text on every question. Luna passed six of the ten new questions on every try and DeepSeek passed five.

### Verification

Every initial request returned a structured answer. Across both panels, 122 of 150 verifications evaluated every claim. The verifier approved 82 answers including six that missed a review criterion. The 19 optional revisions converted seven misses to passes and one pass to a miss. None replace first attempts.

On the older grain and copper controls the writers received all 14 anchors. Both reproduced the six grain values and both note definitions, the six copper figures, scale and estimate status. One answer needed a citation linking the off-farm label to the note and another read a report byline as proof of table authorship. All four drew numeric warnings even on accurate amounts. Check row identity, units and attached notes against the PDF.

## How the runs were scored

The [Mandate bank](../../Helper_Scripts/Evals/configs/mandate_15.v1.json) contains 15 questions. The [new bank](../../Helper_Scripts/Evals/configs/pdf_named_rows_10.v1.json) pairs a table lookup and a 110–160 word summary for each PDF. The table questions test grouped totals, units, estimate and revision markers, corrected rates and a time series. I checked the printed pages and froze the new bank before retrieval. Its SHA-256 is `51d767ef08954aff5791172990bb21e82ada945bb4cccf774d16b589cc0ce8e4`.

- Fresh databases, workspaces, media and embeddings isolated each source. Only local model weights and input materials were reused. A retrieval pass checked 200 hybrid results against exact offsets before generation. Two older table controls ran separately.
- Each writer answered all 25 questions three times. GPT-6 Luna used medium reasoning and a 16,384-token output budget. DeepSeek Flash used 128,000. The verifier used Luna for both. Each summary used one shared Luna outline across all six attempts. This measures variation after planning.
- I compared each answer with the cited passages under shuffled labels. A usable answer has to be accurate, complete, cited at the claims, supported by those citations and within any explicit length request. Default comparison length is a drafting target. I counted prose words without citation labels. The grades are one assistant’s judgments. Verifier approvals, anchor hits and page matches are separate diagnostics.
- I kept initial responses even when an optional revision was available. See the [single-source guide](MANDATE_15_REVIEW.md) and [panel guide](PDF_CORPUS_REVIEW.md) to repeat this process.

## ADR assessment

No new ADR is required. The changes affect source selection within a document and wording within the existing response format. They preserve [cross-source fusion](../ADR/053-rag-cross-source-fusion.md) and the [citation and media contract](../ADR/138-chat-horizon-4-native-fork-sync-v2-citations-roleplay-media-and-spec-voice.md). [The proposed citation verification ADR](../ADR/152-research-citation-bound-claims-verification.md) describes the verification boundary.

## Version boundaries

The local build identifiers recorded in the receipts are `684d5cfbe28` for the original trial, `9b684f0731a` for the retained follow-up and `e9464c28112` for the excluded client prompt experiment. The last check reused the follow-up server. The [first implementation](https://github.com/rmusser01/tldw_server/commit/76f21ddad5cbe4e9b2bd49f7b36ffaa6945e5578) and [retained changes](https://github.com/rmusser01/tldw_server/commit/2fc10128648332cb6a79e01c70f06433f07912c6) replay those changes over [concurrent verification work](https://github.com/rmusser01/tldw_server/commit/c8351eeccbf90036834e8e3f2eaf4fb68f345a29). I verified that both selected application files and their new regression tests match the tested follow-up byte for byte. The live verifier results predate the concurrent changes.
