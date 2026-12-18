# PDF retrieval and three passes with fixed summary outlines

**18 December 2026 · [Pilot build 69739795c2d](https://github.com/rmusser01/tldw_server/commit/69739795c2dab0e08ea07ca58eab0e51309d7a6c) · TASK-15505.45**

**Luna scored 36/45 on Mandate and 19/30 on the fresh panel. DeepSeek scored 37/45 and 15/30.** Fixing the outline left substantial writing variability. The Mandate brief failed all six first attempts. Across both panels, 19 of 36 short summaries were usable. Missing evidence accounted for 18 of the 26 failures on the new panel. A later table lookup recovered the two missing sets of rows in replay. All reported answer scores precede that change.

## First answers

Each column counts questions. **Pages** requires every reference page in the first search. **Placed** requires a valid answer without a citation placement warning. **Checked** requires a complete automated review and **Approved** requires a positive verdict. The final five columns use passage review. A usable answer must also meet the requested audience, scope and word limit. An honest description of missing evidence can be supported and still incomplete.

### Mandate, 15 questions

| Run | Pages | Placed | Checked | Approved | Correct | Complete | Claims cited | Citations support claims | Usable |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Luna 1 | 15 | 15 | 13 | 8 | 14 | 15 | 15 | 13 | 13 |
| Luna 2 | 15 | 15 | 12 | 6 | 12 | 15 | 15 | 12 | 12 |
| Luna 3 | 15 | 15 | 13 | 10 | 11 | 15 | 15 | 11 | 11 |
| DeepSeek 1 | 15 | 15 | 11 | 8 | 14 | 14 | 15 | 13 | 12 |
| DeepSeek 2 | 15 | 15 | 14 | 10 | 14 | 14 | 15 | 13 | 12 |
| DeepSeek 3 | 15 | 15 | 15 | 13 | 14 | 14 | 15 | 14 | 13 |

The [frozen NotebookLM comparison](MANDATE_15_SCORECARD.md) remains 8/15. Luna retained 8, 7 and 7 of those eight answers, losing R04 twice. DeepSeek retained 7, 8 and 8, losing H05 once. NotebookLM was not rerun. The [previous three passes](PDF_THREE_PASS_REVIEW.md) scored 11, 12 and 12 for Luna and 13, 13 and 13 for DeepSeek. Neither generator shows a consistent gain here.

### Fresh PDFs, ten questions

| Run | Pages | Placed | Checked | Approved | Correct | Complete | Claims cited | Citations support claims | Usable |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Luna 1 | 8 | 10 | 9 | 8 | 10 | 7 | 10 | 10 | 7 |
| Luna 2 | 8 | 10 | 8 | 5 | 9 | 7 | 10 | 9 | 6 |
| Luna 3 | 8 | 10 | 9 | 7 | 9 | 7 | 10 | 9 | 6 |
| DeepSeek 1 | 8 | 10 | 10 | 8 | 8 | 6 | 10 | 8 | 4 |
| DeepSeek 2 | 8 | 10 | 10 | 8 | 9 | 6 | 10 | 9 | 5 |
| DeepSeek 3 | 8 | 9 | 9 | 6 | 10 | 6 | 10 | 10 | 6 |

Luna answered **9/15 table lookups** and **10/15 summaries** successfully. DeepSeek answered **6/15 lookups** and **9/15 summaries**. Both always answered the lithium and hurricane lookups. DeepSeek left 2025 unclassified on the electricity forecast each time. Both missed both housing and GDP lookups and the sanctions portion of the oil brief each time. The previous fresh panel used different documents, so its total is not a matched comparison.

## Identical evidence, different drafts

The table shows the initial passage count, retained claims, selected passages and first 12 hexadecimal characters of the SHA-256 digest of the writer messages. Each digest matched across both models and all three passes. Each writer produced three distinct texts per brief. Usable counts are out of three.

| Question | Initial | Claims | Selected | Messages | Luna usable | DeepSeek usable |
|---|---:|---:|---:|---|---:|---:|
| S01 | 14 | 6 | 5 | `f0995c1ebea1` | 0 | 0 |
| mineral:Q2 | 7 | 5 | 3 | `05d1e7d14fbb` | 1 | 2 |
| storm:Q2 | 12 | 8 | 5 | `d717e0bbe7c1` | 3 | 1 |
| homes:Q2 | 8 | 5 | 4 | `6455ebfdeb6a` | 3 | 3 |
| economy:Q2 | 6 | 4 | 3 | `3ca965875118` | 3 | 3 |
| energy:Q2 | 8 | 5 | 2 | `0357e2d9d816` | 0 | 0 |

- **Mandate.** All six first drafts met the word limit. The outline preserved who made the decisions, the trigger for escalation and what reached the President. Drafts broadened the group from assistants and senior advisers to appointees generally, assigned a presenter where the chapter described a process, or confused the reason for delegation with the reason for agenda alignment. One separate DeepSeek revision passed.
- **Lithium and hurricane.** The same evidence yielded different outcomes. Some drafts changed lithium consumption for batteries into consumption of batteries or treated figures withheld by one publication as unavailable everywhere. One hurricane draft narrowed a regional rescue count to central Florida. Another confused contributors to the impact with causes of the surge.
- **Housing and GDP.** All twelve briefs distinguished rates from annual figures. Their corresponding lookups asked for different evidence.
- **Oil.** The January 10 sanctions and risk to exports were missing from the initial eight passages. Freezing the plan also froze that omission. All six drafts disclosed the gap. One exceeded 160 words.
- **Other Mandate questions.** Luna dropped a condition on export financing, changed the scope of eligible beneficiaries, misplaced a labor citation and once reversed a statement about the appeal of unions. DeepSeek omitted the alternative labor remedy on every pass. Two other DeepSeek answers cited only one side of a page break for a claim needing the other side.

Across all 25 questions, the request body for each generator and question was identical on its three passes. Luna was usable on every pass on 17 questions and on some passes on four. DeepSeek was usable on every pass on 15 questions and on some passes on four. The text varied for all 25 questions for each writer. Stable wording and stable grades are separate measures.

## What was held constant

A new database, workspaces, media, text indexes and embeddings were prepared for the six PDFs. The pilot used source-scoped hybrid search with MiniLM, eight hits and alpha 0.5. The [new bank](../../Helper_Scripts/Evals/configs/pdf_tables_10.v1.json) was frozen before retrieval. Its SHA-256 is `9a8d9500a1ebaeffe7e8e9455764e4354955b109cc32130edac35fdd7145ccc2`. Each new document has one table lookup (Q1) and one 110–160 word summary (Q2). Mandate S01 requests 120–180 words. These five documents now belong to the regression set.

- [USGS lithium](https://pubs.usgs.gov/periodicals/mcs2024/mcs2024-lithium.pdf) and [Hurricane Ian](https://www.nhc.noaa.gov/data/tcr/AL092022_Ian.pdf) test units, forecast horizons and scope.
- [Census housing](https://www.census.gov/construction/nrc/pdf/newresconst_202412.pdf) and [BEA advance GDP](https://www.bea.gov/sites/default/files/2025-01/gdp4q24-adv.pdf) distinguish monthly or quarterly rates from annual totals.
- The [EIA January outlook](https://www.eia.gov/outlooks/steo/archives/jan25.pdf) tests forecast years and the timing of sanctions.

One Luna planning pass produced six outlines before either generator answered. The runner retained literal claim spans and used the same outline, passages, headings and instructions for all six drafts per question. It checked the source and rebuilt message hashes before dispatch. The expected facts and page references stayed out of generation. A single planner can bias both writers and can make an omission recur. This tests writing given a fixed plan. A comparison with the [previous pilot](PDF_THREE_PASS_REVIEW.md) cannot isolate the effect of freezing.

Luna used `gpt-6-luna` with medium reasoning and a 16,384-token cap. DeepSeek used `deepseek-flash` with a 32,768-token cap. Both used the Luna verifier. A revision, if requested by the workflow, received its own grade. One assistant reviewed the first answers against the passages, with model and pass labels shuffled within questions. This was neither independent human review nor fully blind. Three repeated answers on one question are correlated. Treat small differences as descriptive.

## How the tables failed

Before the pilots, an isolated replay of the earlier NASA miss recovered the missing crew-time row. The same search hits went from three of four literal matches to four of four. The change expands an exact table hit with nearby whole rows bounded by its page, section, column count and character budget. The check also recognizes line breaks inside extracted cells.

On the new bank, **page coverage hid a missing row**. For housing, one of eight hits reached page 3 but missed the relevant portion of Table 1a. For GDP the results missed page 7 altogether. There was no suitable row hit to expand. Both writers consistently withheld the requested values. The hurricane table was usable despite a missed text match because extraction split the header inside a word. Literal matches alone cannot grade an answer.

### Separate retrieval replay after scoring

The follow-up recognizes a unique explicit numbered caption and a well-formed pipe table in a verified, single-PDF search. It can reserve one existing result slot for the caption, nearby units and complete rows on that page. It shares the remaining 3,200-character neighbor budget and keeps the other results in order. Ambiguous numbering, stale page maps and mixed sources do not trigger insertion.

I replayed the saved Luna pass 1 search ranges, restoring their pre-expansion offsets, against the saved canonical versions and the same QA passage splitter. This tests context recovery on existing hits. It does not rerun search ranking or either model. The scores above and below use the original pilot build.

| Table | Literal matches before | After | Evidence recovered |
|---|---:|---:|---|
| Lithium | 5/5 | 5/5 | Original import and export rows |
| Hurricane | 4/5 | 4/5 | Original outlook rows, split header |
| Housing | 1/4 | 4/4 | Page 3, revised 53 and preliminary 54 in thousands |
| GDP | 0/5 | 5/5 | Page 7, durable goods 7.6 and 12.1, nondurable goods 4.6 and 3.8 |
| Electricity | 5/5 | 5/5 | Original coal and renewables rows |

The GDP header still has fragmented columns. A table longer than the budget can omit lower rows. Neither recovered row has a new live answer score. Unnumbered tables without a nearby hit and ordinary prose misses remain open.

## Verification and separate revisions

All 150 first responses passed structural validation. One exceeded the word limit and a different one triggered a placement warning. The verifier completed 133 first reviews. Incomplete checks included provider errors and unconfirmed completions. Of 97 automatic approvals, **21 failed passage review**. Twelve of those were responses that correctly described a gap in the supplied tables without answering the question. Of the 107 usable first responses, 31 lacked an automated approval. A support check by itself is a poor test of completeness.

| Writer | Usable briefs | Revisions | Newly usable | Became unusable | Automatic passes | New successes among those |
|---|---:|---:|---:|---:|---:|---:|
| Luna | 10/18 | 7 | 1 | 0 | 3 | 1 |
| DeepSeek | 9/18 | 6 | 2 | 0 | 3 | 0 |

Three revision checks were incomplete. The two lithium recoveries and one Mandate recovery do not change first-answer totals. None of the three recoveries required a change to source passages. Keep the original, the proposed correction and the support report visible together.

## First-attempt grades

Each digit is one pass (1) or failure (0), in order of accuracy, completeness, citation coverage, citation support and usability. L and D denote Luna and DeepSeek. The [Mandate cases](../../Helper_Scripts/Evals/configs/mandate_15.v1.json) and [fresh cases](../../Helper_Scripts/Evals/configs/pdf_tables_10.v1.json) give the full questions, expected facts and page fingerprints.

| Question | L1 | L2 | L3 | D1 | D2 | D3 |
|---|---|---|---|---|---|---|
| R01 | 11111 | 11111 | 11111 | 11111 | 11111 | 11111 |
| R02 | 11111 | 11111 | 11111 | 11111 | 11111 | 11111 |
| R03 | 11111 | 01100 | 01100 | 11111 | 11111 | 11111 |
| R04 | 11111 | 01100 | 01100 | 11111 | 11111 | 11111 |
| R05 | 11111 | 11111 | 11111 | 11111 | 11111 | 11111 |
| H01 | 11111 | 11111 | 11111 | 11111 | 11111 | 11111 |
| H02 | 11111 | 11111 | 11111 | 11111 | 11111 | 11111 |
| H03 | 11111 | 11111 | 11111 | 11111 | 11111 | 11111 |
| H04 | 11111 | 11111 | 11111 | 11111 | 11111 | 11111 |
| H05 | 11111 | 11111 | 11111 | 11100 | 11111 | 11111 |
| H06 | 11100 | 11111 | 01100 | 10110 | 10110 | 10110 |
| H07 | 11111 | 11111 | 11111 | 11111 | 11111 | 11111 |
| H08 | 11111 | 11111 | 11111 | 11111 | 11111 | 11111 |
| X01 | 11111 | 11111 | 11111 | 11111 | 11100 | 11111 |
| S01 | 01100 | 01100 | 01100 | 01100 | 01100 | 01100 |
| mineral:Q1 | 11111 | 11111 | 11111 | 11111 | 11111 | 11111 |
| mineral:Q2 | 11111 | 01100 | 01100 | 01100 | 11111 | 11111 |
| storm:Q1 | 11111 | 11111 | 11111 | 11111 | 11111 | 11111 |
| storm:Q2 | 11111 | 11111 | 11111 | 01100 | 01100 | 11111 |
| homes:Q1 | 10110 | 10110 | 10110 | 10110 | 10110 | 10110 |
| homes:Q2 | 11111 | 11111 | 11111 | 11111 | 11111 | 11111 |
| economy:Q1 | 10110 | 10110 | 10110 | 10110 | 10110 | 10110 |
| economy:Q2 | 11111 | 11111 | 11111 | 11111 | 11111 | 11111 |
| energy:Q1 | 11111 | 11111 | 11111 | 10110 | 10110 | 10110 |
| energy:Q2 | 10110 | 10110 | 10110 | 10110 | 10110 | 10110 |

## Reproduction and limits

Follow the [fixed-outline procedure](PDF_CORPUS_REVIEW.md#compare-writers-on-one-fixed-outline) and [Mandate setup](MANDATE_15_REVIEW.md). Use the pilot commit for this comparison. Keep the source files and journals private. The one-time planner used 14,114 prompt tokens and 16,447 completion tokens in total. There were 150 first writer requests, 150 verification requests, 13 separate revision requests and 13 revision checks. Every operation ran once. The six planning requests are counted only once. These are runner request counts, not the number of internal per-claim calls or a billing estimate.

Median short-answer writer times were 21.5 seconds for Luna and 27.2 for DeepSeek, excluding shared preparation and review. The median single planning call took 24.2 seconds. Concurrent local execution affects latency. The longest DeepSeek first completion used 19,771 tokens, within its increased budget.

The next independent check should use unseen wide tables and prose questions with required facts on separate pages. Inspect the recovered header and cells together. For briefs, check whether a rewrite preserves each subject, condition and causal link before accepting it. The available evidence supports keeping a reviewer in the loop.

**ADR assessment.** No new durable architecture decision. [ADR-053](../ADR/053-rag-cross-source-fusion.md) still governs fusion. [ADR-138](../ADR/138-chat-horizon-4-native-fork-sync-v2-citations-roleplay-media-and-spec-voice.md) and [proposed ADR-152](../ADR/152-research-citation-bound-claims-verification.md) inform source ownership and verification. The changes operate on verified single-source excerpts and evaluation inputs.
