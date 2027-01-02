# Three passes on Mandate and five new PDFs

**18 December 2026 · [pilot revision 7f50656dd05](https://github.com/rmusser01/tldw_server/commit/7f50656dd0506c3eb5a19d21b36825a7968b3a7e)**

Luna produced **35/45 usable first answers on Mandate** and **22/30 on the new panel**. DeepSeek Flash produced **39/45** and **24/30**. Short summaries accounted for 19 of 30 misses. The Mandate summary failed on all six first attempts. Two separately checked rewrites fixed it. Keep review in the loop.

## What changed before the trial

1. **Retrieval.** SQLite could report rows in an external-content FTS table while its index had no matches for later uploads. Reproduction on a copy of the previous corpus found no lexical matches even for a common term. The fix installs insert, update and delete triggers, rebuilds old unsynchronized indexes once and checks the actual index for emptiness. Numbered legal references remain natural-language search terms. Local expansion can include a relevant neighboring paragraph within page, section and size limits.
2. **Evidence selection.** Short, explicit summary requests opt into a separate outline. The runner retains only claims whose actor, action and condition fields occur in one passage, then sends the full selected passages to the writer. A substring check cannot establish that the relationship among those fields is correct. The workspace overview shares the writing rules, with its existing extraction step. This trial measured the focused QA path.
3. **Review.** The first answer is immutable. A complete verification with a support defect, placement issue or length failure can trigger one separate revision, with its own check. Every score below uses the original answer.

On the previous panel, the four missing spans returned at lexical ranks 1, 1, 3 and 1 in the Democratic platform, Republican platform, statute and supply-chain report respectively. This isolated replay used no new generated answers. The earlier [6/10 per generator](PDF_REPEAT_REVIEW.md#five-pdf-transfer-test) stands. The new panel uses other documents and questions.

## First answers

Each row counts questions. **Page** requires all reference pages on the first read. **Placed** requires an accepted answer without placement warnings. **Checked** requires complete automated evaluation. **Approved** requires a positive automated verdict. The last five columns come from reading the answer alongside its cited passages. Usability requires all four preceding review axes plus the explicit constraints.

### Mandate, 15 questions

| Run | Page | Placed | Checked | Approved | Correct | Complete | Claims cited | Citations support claims | Usable |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Luna 1 | 15 | 15 | 14 | 11 | 12 | 15 | 15 | 11 | 11 |
| Luna 2 | 15 | 15 | 14 | 11 | 12 | 15 | 15 | 12 | 12 |
| Luna 3 | 15 | 14 | 14 | 12 | 13 | 14 | 15 | 13 | 12 |
| DeepSeek 1 | 15 | 15 | 13 | 11 | 15 | 14 | 15 | 15 | 13 |
| DeepSeek 2 | 15 | 14 | 11 | 9 | 14 | 14 | 14 | 13 | 13 |
| DeepSeek 3 | 15 | 15 | 14 | 13 | 14 | 14 | 15 | 14 | 13 |

The [frozen NotebookLM baseline](MANDATE_15_SCORECARD.md) is 8/15. Luna kept seven of those eight on each pass, losing R04. DeepSeek kept all eight, adding R01, R03, H03, H04 and X01. No new NotebookLM run took place. The [previous two passes](PDF_REPEAT_REVIEW.md) scored 11 and 13 for Luna, 14 and 14 for DeepSeek. The new numbers give no evidence of a consistent Mandate improvement.

### Fresh panel, ten questions

| Run | Page | Placed | Checked | Approved | Correct | Complete | Claims cited | Citations support claims | Usable |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Luna 1 | 10 | 10 | 10 | 5 | 9 | 9 | 10 | 9 | 8 |
| Luna 2 | 10 | 10 | 10 | 4 | 8 | 10 | 10 | 7 | 7 |
| Luna 3 | 9 | 10 | 9 | 4 | 9 | 10 | 10 | 8 | 7 |
| DeepSeek 1 | 10 | 10 | 10 | 5 | 9 | 10 | 10 | 8 | 8 |
| DeepSeek 2 | 10 | 10 | 9 | 6 | 10 | 10 | 10 | 9 | 9 |
| DeepSeek 3 | 10 | 10 | 10 | 5 | 8 | 9 | 10 | 7 | 7 |

The [frozen bank](../../Helper_Scripts/Evals/configs/pdf_cross_domain_10.v1.json) has a focused question and a 110–160 word summary per PDF. It covers NIST risk management, postal legislation, NASA exploration objectives, a Federal Reserve household survey and a solar energy study. Its SHA-256 is `08393599cb873148ed78b852cd4062f9413c5a5f5001a83ac1a982a4927bd128`. Future trials on these questions count as regression checks.

The app restart interrupted Luna 3's solar summary search and DeepSeek 3's Mandate navigation read. Only those local reads were resumed. The first search stays missing in the page column. The resumed search recovered the reference page before generation. No paid answer was retried. All six passes ultimately retrieved all reference pages.

On every pass, 30 of 31 literal anchors appeared in the initial passages and 29 in the writer’s passages. Nine questions retained every anchor. For the space summary, the retrieved page had a table of tenets. The citation spans included rows 3 and 5 but skipped row 4 on crew time. That row appeared in attribution context, which cannot support a substantive claim. The selector also dropped the explicit US industry phrase. General collaboration with international and industry partners counted toward coverage. The crew-time omission or wrong citation failed every draft and every revision on that question.

## Where stability broke

The initial passages and application messages matched across all six runs for every question, after removing the model, provider, reasoning setting and output cap. For each generator the 19 ordinary writer requests were identical across repetitions. Each generator still changed its answer text on 24 of 25 questions. Seven Luna questions and two DeepSeek questions changed usability at least once.

| Generator | Panel | Usable three times | Mixed | Never usable |
|---|---|---:|---:|---:|
| Luna | Mandate | 10 | 3 | 2 |
| DeepSeek | Mandate | 13 | 0 | 2 |
| Luna | Fresh | 5 | 4 | 1 |
| DeepSeek | Fresh | 7 | 2 | 1 |

For the six short summaries, all six writer requests varied within each generator. The actual passage selection changed on five for Luna and three for DeepSeek. The outline could change even when the selected passages were the same. These runs cannot isolate the contribution of sampling from the contribution of the outline. For ordinary questions such as R03 and H03, Luna changed usability on identical requests.

Each digit is one passage-review decision in column order above, starting with correctness. A 1 means pass. An invalid answer receives `00000`. L and D identify the generators and the number identifies the pass.

| Case | L1 | L2 | L3 | D1 | D2 | D3 |
|---|---|---|---|---|---|---|
| R01 | 11111 | 11111 | 11111 | 11111 | 11111 | 11111 |
| R02 | 11111 | 11111 | 11111 | 11111 | 11111 | 11111 |
| R03 | 01100 | 01100 | 11111 | 11111 | 11111 | 11111 |
| R04 | 01100 | 01100 | 01100 | 11111 | 11111 | 11111 |
| R05 | 11111 | 11111 | 11111 | 11111 | 11111 | 11111 |
| H01 | 11111 | 11111 | 11111 | 11111 | 11111 | 11111 |
| H02 | 11111 | 11111 | 11111 | 11111 | 11111 | 11111 |
| H03 | 11111 | 11111 | 10110 | 11111 | 11111 | 11111 |
| H04 | 11111 | 11111 | 11111 | 11111 | 11111 | 11111 |
| H05 | 11111 | 11111 | 11111 | 11111 | 11111 | 11111 |
| H06 | 11100 | 11111 | 11111 | 10110 | 11100 | 10110 |
| H07 | 11111 | 11111 | 11111 | 11111 | 11111 | 11111 |
| H08 | 11111 | 11111 | 11111 | 11111 | 11111 | 11111 |
| X01 | 11111 | 11111 | 11111 | 11111 | 11111 | 11111 |
| S01 | 01100 | 01100 | 01100 | 11110 | 00000 | 01100 |
| risk:Q1 | 11111 | 11111 | 11111 | 11111 | 11111 | 11111 |
| risk:Q2 | 11111 | 11111 | 11111 | 11111 | 11111 | 11111 |
| postal:Q1 | 11111 | 11111 | 11111 | 11111 | 11111 | 11111 |
| postal:Q2 | 11111 | 11111 | 11110 | 01100 | 11111 | 01100 |
| space:Q1 | 11111 | 11111 | 11111 | 11111 | 11111 | 11111 |
| space:Q2 | 10110 | 11100 | 11100 | 11100 | 11100 | 10100 |
| households:Q1 | 11111 | 11111 | 11111 | 11111 | 11111 | 11111 |
| households:Q2 | 11111 | 01100 | 11111 | 11111 | 11111 | 11111 |
| solar:Q1 | 11111 | 01100 | 11111 | 11111 | 11111 | 11111 |
| solar:Q2 | 01100 | 11111 | 01100 | 11111 | 11111 | 01100 |

### Interpreting the failures

- **Mandate summary.** Every attempt started with the same fourteen passages. Luna broadened a duty assigned to senior advisers and assistants or gave councils a duty placed on a process. DeepSeek left the office in a key qualification unexplained, cited an unavailable ID, or made the chief the proposer of an approach the chapter says the chief tries to implement. Five accepted drafts met the word range.
- **Other Mandate cases.** Luna lost a condition in R03, generalized one of two alternative funding sources in R04 and once omitted the firewall in H03. In H06 both generators sometimes cited the wrong paragraph. DeepSeek also twice omitted the alternative remedy and its geographic limit.
- **New PDFs.** The postal briefs changed a deadline trigger, turned cumulative features into alternatives or exceeded the length limit. The household miss turned a possible reason into a fact. Solar misses grouped drivers incorrectly, described an observation as a second baseline or changed a concession into causation. The risk questions passed throughout.
- **Judgment calls.** The postal review accepted grouping the dashboard functions when all were required. It counted an either-or formulation as a change in meaning. For the household survey, equivalent written and numeric amounts counted as matches. For a revised Mandate brief, the reviewer confirmed the office acronym on physical PDF pages 58 and 67.

### Separate revisions and automated checks

Of 150 first answers, 149 passed structural validation. Eleven of 149 verification reports were incomplete because of provider failures, an invalid judge response or a deadline. Of 96 automated approvals, six still failed passage review. Thirty of the 120 usable answers lacked an automated approval. Checks sometimes flagged equivalent numbers written in words and digits. A positive support decision can miss an omitted requirement.

| Generator | Usable short drafts | Revisions | Recovered | Made worse | Revisions passing automated checks | Recoveries among those |
|---|---:|---:|---:|---:|---:|---:|
| Luna | 8/18 | 13 | 3 | 1 | 5 | 2 |
| DeepSeek | 9/18 | 12 | 4 | 0 | 3 | 1 |

Two revision checks were incomplete. Taking all eight automatically approved revisions would move 17/36 usable summaries to 20/36. Three of those eight still failed review, including two rewrites that correctly acknowledged a missing row but could not supply the requested fact. One other revision introduced an error in a previously usable household answer. The preserved first answers let reviewers inspect both versions.

## Reproduce and review

Start with the [Mandate instructions](MANDATE_15_REVIEW.md) and [multi-PDF procedure](PDF_CORPUS_REVIEW.md#three-passes-with-short-summaries). Use a fresh database, embeddings, media and workspaces. Index the six PDFs once and reuse the same enrolled sources for the repeats. Use hybrid retrieval with eight hits and alpha 0.5, local all-MiniLM-L6-v2 embeddings and the opt-in brief pipeline. Keep the verifier fixed at `gpt-6-luna`. Luna used medium reasoning and a 16,384 token cap. DeepSeek used `deepseek-flash` with a 32,768 token cap. The verifier and Luna generator share a model family. Each pass used a new run directory.

The journal contains 36 planning requests, 150 first answers, 149 verification requests, 25 revisions and 25 revision checks. Verification requests may each involve multiple provider calls. All first writers reported `stop`. DeepSeek’s largest first completion used 21,552 tokens. A higher cap did not prevent scope or citation errors.

| Generator | Median ordinary writer | Median short writer | Median plan plus short writer | Total generation input tokens | Total generation completion tokens |
|---|---:|---:|---:|---:|---:|
| Luna | 7.8 s | 19.7 s | 51.3 s | 299,859 | 182,611 |
| DeepSeek | 20.6 s | 36.1 s | 86.8 s | 306,907 | 919,223 |

Times use observed request durations and include variability in service load. Generation token sums include outlines, first answers and revisions. They exclude verification and are not billing totals.

One assistant reviewed shuffled answer labels per question and checked the passages, headings and reference facts. Content, timing and automated flags could reveal the generator. Identical prose with identical passages and headings shares a decision. The grades are provisional. The review has no independent human adjudication. The ten new questions and three repetitions are too few to rank the models generally. Never select the strongest answer across runs.

## After the freeze

In DeepSeek’s second Mandate summary, a byline cited P1 after selection had dropped that passage. The old example still used P1 and the heading list mentioned IDs outside the writer’s passages on all 36 briefs. The runner now resolves attribution for just the selected passages and uses a retained ID in each JSON example. The new lookup is local and journaled for resume. Synthetic tests cover dropped IDs, writing, correction and resume. A local replay of all 36 selections and 72 draft and correction templates found zero out-of-set labels. This follow-up has offline validation only. The pilot scores retain the original failure.

The next retrieval test should measure complete table-row coverage on unrelated documents. A separate generation test should hold the writer’s outline fixed across repetitions to measure what changes during prose generation alone.
