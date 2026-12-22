# Paid trial of the completed passages

22 December 2026 · [PR #3480](https://github.com/rmusser01/tldw_server/pull/3480) · TASK-15505.59

**Mandate is back to 77 out of 90, and 82 after rewrites. The [last trial](PDF_SEARCH_POOL_REVIEW.md) scored 72 and 77.** The gain comes from the short summary, which was the question with a cut passage. The other 14 questions did not move. Five new PDFs scored 45 of 60, then 44.

**The main problem is now the outline step for short summaries.** It dropped every claim that began with "you" or "your", so two guides written to the reader lost most of their rules before the writer saw them. Both summaries failed all six times. This is [fixed](#the-outline-step-dropped-you), but only after the trial, so its effect on answers is not measured.

## Results

| Writer | Mandate first answers /15 | Mandate total | Last trial | After rewrites | Last trial | New PDFs /10 | New total | After rewrites |
| --- | --- | ---: | ---: | ---: | ---: | --- | ---: | ---: |
| GPT-6 Luna | 10, 12, 13 | 35/45 | 33/45 | 42/45 | 37/45 | 8, 7, 8 | 23/30 | 22/30 |
| DeepSeek Flash | 13, 15, 14 | 42/45 | 39/45 | 40/45 | 40/45 | 7, 8, 7 | 22/30 | 22/30 |
| **Both** | | **77/90** | **72/90** | **82/90** | **77/90** | | **45/60** | **44/60** |

"After rewrites" counts an adopted revision in place of its first answer. All 150 requests returned an answer. The new PDFs differ in every trial, so their totals do not show a trend.

| Mandate over three trials | First answers | After rewrites | Without S01 /84 | S01 /6 |
| --- | ---: | ---: | ---: | ---: |
| [Sentence rewrites](PDF_SENTENCE_REWRITE_REVIEW.md) | 77 | 83 | 73, then 79 | 4, then 4 |
| Wider search | 72 | 77 | 72, then 77 | 0, then 0 |
| Completed passages | 77 | 82 | 73, then 76 | 4, then 6 |

| Corpus and writer, first answers | Accurate | Complete | Citation coverage | Citation support | Usable |
| --- | ---: | ---: | ---: | ---: | ---: |
| Mandate · Luna /45 | 37 | 45 | 45 | 37 | 35 |
| Mandate · DeepSeek /45 | 44 | 43 | 45 | 44 | 42 |
| New · Luna /30 | 30 | 23 | 30 | 30 | 23 |
| New · DeepSeek /30 | 30 | 22 | 30 | 30 | 22 |

### Mandate

Each entry lists the failed first-answer passes. The other eight questions passed all six times.

| Question | Luna | DeepSeek | Why it failed |
| --- | --- | --- | --- |
| X01 · White House roles | 1 | 1, 3 | Two changed a role or duty. One left out clear lines of authority. |
| R03 · report arguments | 1, 2 | | Described programs aimed at embedding exporters as programs that embed them. Both were repaired. |
| R04 · access to financing | 1, 3 | | Dropped the limit to foreign beneficiaries. One was repaired. |
| H01 · forecasting | 1, 2 | | Attached a reason to the wrong proposal. One was repaired. |
| S01 · short summary | 2, 3 | | Nine and ten words too long. Both were shortened. All six now give the exception that was cut last time. |
| R02 · FTC enforcement | 1 | | Widened an objection to creating government bodies. Repaired. |
| H06 · worker voice | | 1 | Left out the non-voting board seat. |

### Five previously unseen PDFs

Each cell counts usable first attempts out of six. The only change after rewrites was the sinkhole summary, which fell to five.

| PDF | Comparison | Summary | Failures |
| --- | ---: | ---: | --- |
| USGS sinkhole fact sheet | 5 | 6 | One never said which kind forms in which way. |
| Labor Department guide to family leave | 4 | 0 | One left out the rule for shorter notice. One left out when shorter notice is due. For the summary, see below. |
| CFPB home loan toolkit | 6 | 0 | See below |
| NHLBI sleep guide | 6 | 6 | |
| Energy Department electric vehicle guide | 6 | 6 | |
| **Total** | **27/30** | **18/30** | |

## The outline step dropped "you"

For a short summary, a model first proposes claims. A check then keeps only claims that match the source, and the writer mostly receives the passages behind them. The check rejects claims that start with a word such as "they" or "its", because the reader cannot tell who is meant. "You" and "your" were on that list. In a guide they always mean the reader. Only the evaluation runner uses this step, so app answers were not affected.

| Summary | Claims proposed | Kept in the trial | Kept with the fix | Passages for the writer, before and after |
| --- | ---: | ---: | ---: | --- |
| Family leave | 8 | 2 | 8 | 4 of 26, then 7 |
| Home loan | 8 | 2 | 3 | 4 of 38, then 5 |

- Search had found the 1,250-hour rule and the 75-mile rule for family leave. The outline check removed them.
- The fix takes "you" and "your" off the list. A regression test covers it with invented sentences and failed before the fix.
- All 66 outlines saved from this trial and earlier ones were replayed without paid calls. The check now keeps 397 of 433 proposed claims instead of 385. Six outlines gained claims and none lost any.
- The home loan summary will probably still fail. Its other claims are lost to highlight tags and joined words in the text taken from the PDF. Search also missed two required facts.

## Vector search can miss passages without an error

Chroma keeps recent additions in a log and rebuilds its approximate index from that log when it reloads. The rebuilt index is not always the same. A search limited to one PDF can then return fewer passages than exist.

- Three searches in this trial were short. One belonged to a run that stopped, described below. In the other two, only the last one or two of 12 results changed, and every answer still had the evidence it needed.
- A copied index was reloaded 21 times. The sinkhole fact sheet, with 25 passages, came back short on three loads and lost up to four. Another PDF lost one passage on one load. Mandate was always complete.
- This is not fixed. One option is to rank all matching passages exactly whenever a filtered search returns fewer than requested. It would affect every vector search in the app.

## Rewrites

| Kind | Tried | Adopted | Repaired | Damaged |
| --- | ---: | ---: | ---: | ---: |
| Disputed sentences | 33 | 23 | 6 | 3 |
| Whole draft | 22 | 18 | 2 | 1 |

Five sentence rewrites were rejected before the second check. All eight repairs were on Mandate. Seven were Luna's.

All three damaged by sentence rewrites were usable DeepSeek answers that the checker had wrongly disputed. Two gained a Supreme Court condition the book attaches to something else. One lost its direct answer. DeepSeek fell from 42 to 40 on Mandate because of this.

## What citation verification caught

The checker completed 149 of 150 first answers and 49 of 50 revisions.

| Checker decision on first answers | Usable | Supported but unusable | Citation support failed |
| --- | ---: | ---: | ---: |
| Approved /112 | 103 | 8 | 1 |
| Flagged /37 | 19 | 10 | 8 |

- It caught eight of nine unsupported answers. The last trial caught 10 of 15.
- About half of its flags still fell on usable answers.
- The "U.S. Geological Survey" false alarm from the last trial happened again and is not fixed.

## How far to trust these numbers

| Choice | Effect if decided the other way |
| --- | --- |
| Answers fail for a fact the writer never received | New PDFs 55/60, then 54/60 |
| Leaving out "the same or next work day" fails a family leave answer | New PDFs 46/60, then 45/60 |
| "Programs embedding" exporters fails R03, as in earlier reviews | Mandate 79/90 first answers, no change after rewrites |
| Nine or ten words over the limit fails S01 | Mandate 79/90 first answers, no change after rewrites |
| The misplaced Supreme Court condition fails two H05 rewrites | Mandate 84/90 after rewrites |

- **Marking.** Writer and pass labels were hidden. After unmasking, one family leave answer and its rewrite were downgraded to match how earlier trials treated missing details. The masked total was 123/150 and the final total is 122/150. This was one reviewer, who also wrote the code and the questions.
- **A run that stopped.** The first pass over the new PDFs stopped when a search returned different passages from the ones already frozen. It was set aside and started again, so one answer was paid for twice. The set-aside answer was not graded. The answer order was shuffled again before any answer on the new PDFs was graded. For one sinkhole question, the odd passages could have revealed which two answers came from the affected runs.
- **Range.** The 15 previous Mandate trials ranged from 72 to 86 first answers. The old passages were not rerun beside the new ones, so ordinary variation cannot be ruled out. The short summary is the one place where the cause can be traced in the text.

## What to try next

- Run a paid trial of the outline fix, with new held-out documents.
- Decide whether to make filtered vector search exact when it comes back short.
- Clean highlight tags and joined words out of PDF text.
- Do not use sentence rewriting in the app yet. Over three trials it has repaired 20 Mandate answers and damaged six. It has repaired none on new PDFs.

## Reproduction

- Use the [Mandate guide](MANDATE_15_REVIEW.md) and the [multi-PDF guide](PDF_CORPUS_REVIEW.md). The [ten-question bank](../../Helper_Scripts/Evals/configs/pdf_completed_passages_10.v1.json) has SHA-256 `66d51002c4ea688c5209e23136616bdfc628318d07728b8c523f39d601809052`. It is now a regression set. Use different documents for a new held-out trial.
- Generation used `8b9265e648992d00210004176658da53561357e1`, tree `5ee1b76172c879b6be70c9bfb4c28d446eff58de`, which is published on the PR unchanged. The outline fix is a later commit.
- Both corpora used the [multi-PDF search settings](../../Helper_Scripts/Evals/configs/pdf_corpus_local.v1.json), as in the last trial. Search supplied 44 of 47 required phrases on the new PDFs.
- GPT-6 Luna made one shared outline for each of six summaries and checked claims for both writers.

ADR assessment — No new decision is needed. This adds an evaluation record, a question bank and a one-line rule correction.
