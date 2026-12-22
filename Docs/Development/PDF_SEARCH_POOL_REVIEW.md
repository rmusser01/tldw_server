# Paid trial of the wider search

22 December 2026 · [PR #3480](https://github.com/rmusser01/tldw_server/pull/3480) · TASK-15505.59

**The wider search did not raise Mandate scores. First answers scored 72 out of 90, and 77 after rewrites. The last trial scored 77 and 83.** Five new PDFs scored 44 of 60, then 45. Eight of the ten new questions worked at least four times out of six. Both questions on the cybersecurity guide failed all six times.

The [next trial](PDF_COMPLETED_PASSAGES_REVIEW.md) tested completed passages. Mandate returned to 77, then 82.

**The main problem was incomplete passages.** Eighteen of the 28 answers that stayed unusable came from three questions where the writer received part of a sentence or part of a list.

## Results

| Writer | Mandate first answers /15 | Mandate total | [Last trial](PDF_SENTENCE_REWRITE_REVIEW.md) | After rewrites | Last trial | New PDFs /10 | New total | After rewrites |
| --- | --- | ---: | ---: | ---: | ---: | --- | ---: | ---: |
| GPT-6 Luna | 11, 12, 10 | 33/45 | 35/45 | 37/45 | 40/45 | 6, 7, 7 | 20/30 | 21/30 |
| DeepSeek Flash | 13, 14, 12 | 39/45 | 42/45 | 40/45 | 43/45 | 8, 8, 8 | 24/30 | 24/30 |
| **Both** | | **72/90** | **77/90** | **77/90** | **83/90** | | **44/60** | **45/60** |

"After rewrites" counts an adopted revision in place of its first answer. All 150 requests returned an answer. The frozen NotebookLM result is 8/15 for one historical Mandate pass, and it was not rerun. The last panel of new PDFs scored 30/60 on different documents, so the two panel totals do not show a trend.

| Corpus and writer, first answers | Accurate | Complete | Citation coverage | Citation support | Usable |
| --- | ---: | ---: | ---: | ---: | ---: |
| Mandate · Luna /45 | 34 | 43 | 45 | 37 | 33 |
| Mandate · DeepSeek /45 | 41 | 42 | 45 | 42 | 39 |
| New · Luna /30 | 29 | 22 | 30 | 27 | 20 |
| New · DeepSeek /30 | 29 | 24 | 30 | 29 | 24 |

### Mandate

One question explains most of the drop. Without the short summary, S01, first answers went from 73/84 to 72/84, and rewritten ones from 79/84 to 77/84.

Each entry lists the failed first-answer passes. The other nine questions passed all six times.

| Question | Luna | DeepSeek | Why it failed |
| --- | --- | --- | --- |
| S01 · short summary | 1, 2, 3 | 1, 2, 3 | Five said that all senior staff report to the Chief of Staff. The book adds an exception the President can make. The supplied passage stopped before it. Two left out the chapter's author. |
| R03 · report arguments | 1, 2 | 3 | Described programs aimed at embedding exporters as programs that embed them. All three were repaired. |
| X01 · White House roles | 2, 3 | 1, 3 | Small changes of role or purpose. One left out OMB's unified position. |
| H06 · worker voice | 1, 3 | | One never named the Worker's Choice Act. One said the proposed groups are run jointly with management. |
| R02 · FTC enforcement | 3 | | Narrowed an objection to government job creation. |
| R04 · access to financing | 1 | | "This financing" pointed to the wrong lender. |
| H01 · forecasting | 3 | | Attached a reason to the wrong proposal and gave a disputed claim as fact. |

### Five previously unseen PDFs

Each cell counts usable first attempts out of six. The only change after rewrites was the copyright summary, which rose to six.

| PDF | Comparison | Summary | Failures |
| --- | ---: | ---: | --- |
| EPA radon guide | 4 | 6 | One left out the rule for very high first results. One cited the wrong passage for it. |
| NWS thunderstorm guide | 6 | 6 | |
| Copyright Office term circular | 6 | 5 | One draft was three words too long. |
| USGS Yellowstone fact sheet | 5 | 6 | One left out the date of the last large eruption. |
| NIST small business cybersecurity guide | 0 | 0 | See below |
| **Total** | **21/30** | **23/30** | |

## Why complete answers were out of reach

| Question | What the writer received | What was missing |
| --- | --- | --- |
| NIST summary | A list of warning signs that ends at "Loss of usual access to data," | The other signs, and the advice to hire a provider when a business cannot monitor its own networks |
| NIST comparison | Questions to consider, and one containment step | The purpose of Respond and the two things it says to assess |
| Mandate S01 | "All senior staff report to the Chief of Staff," | "unless the President determines" that an assistant reports to him directly |

- The missing NIST list items are in the index. The PDF import stored each bullet as its own short piece, and search did not return them.
- Every NIST summary said openly that the information was not in the passages. None invented it.
- S01 received a different set of passages in the last trial, without this cut sentence. The new search changed the set.
- Preflight found 33 of 37 anchors before any answer was paid for. Three of the four misses were in the NIST guide.

## Rewrites

| Kind | Tried | Adopted | Repaired | Damaged |
| --- | ---: | ---: | ---: | ---: |
| Disputed sentences | 30 | 24 | 5 | 0 |
| Whole draft | 25 | 21 | 1 | 0 |

Three sentence rewrites were rejected before the second check. All five sentence repairs were on Mandate. The last trial repaired nine and damaged three. No adopted rewrite damaged a usable answer this time.

## What citation verification caught

The checker completed 148 of 150 first answers and all 52 revisions.

| Checker decision on first answers | Usable | Supported but unusable | Citation support failed |
| --- | ---: | ---: | ---: |
| Approved /115 | 98 | 12 | 5 |
| Flagged /33 | 17 | 6 | 10 |

- It missed five of 15 unsupported answers. It missed none in the last trial.
- About half of its flags fell on usable answers, as before.
- One false alarm comes from a code check. It splits "the U.S. Geological Survey" after "U.S." and treats "Geological Survey" as a speaker. This is not fixed yet.

## How far to trust these numbers

| Choice | Effect if decided the other way |
| --- | --- |
| The unqualified Chief of Staff sentence fails S01, although the supplied passage contains only that part | Mandate 75/90, then 82/90 after rewrites |
| Answers fail for a fact that search never supplied | New PDFs 53/60, then 54/60 |
| "Programs embedding" exporters fails R03, as in earlier reviews | Mandate 75/90 first answers, no change after rewrites |
| A Yellowstone summary passes without naming the pressure drop behind explosions | New PDFs 40/60, then 42/60 |
| The ambiguous "this financing" fails R04 | Mandate 73/90, then 78/90 |

Answers were marked with writer and pass labels hidden. After unmasking, a comparison with the checker's reasons downgraded one answer, Luna's third H06. The masked total was 117/150 and the final total is 116/150. This was one reviewer, with no independent adjudication. The same reviewer changed the search and wrote the new questions. The questions were frozen before any search was run on these PDFs.

The 14 previous Mandate trials ranged from 73 to 86 first answers, so 72 is the lowest yet, by one. Accepting the Chief of Staff sentence would make it 75. This trial cannot separate the new search from ordinary variation between runs, because the old search was not rerun beside it. It gives no sign that the new search helps on Mandate.

## What to try next

- Supply list items and sections that search did not select. Completing cut text does not find them.
- Fix the "U.S. Geological Survey" false alarm.
- Do not use sentence rewriting in the app yet. It has now repaired 14 Mandate answers and none on new PDFs.

## Follow-up: completing cut passages

Vector search returns pieces of a fixed length, so a passage can start or stop anywhere. The code that finished a cut sentence only worked when the cut followed a letter and the next word was lowercase. It missed the Chief of Staff sentence because that was cut after a comma. Nothing repaired the start of a passage unless it matched the question.

Each selected passage is now finished to the nearest sentence, list item or table row at both ends, within its page and section and at most 320 characters each way. If it stops inside a list, or at a lead-in ending with a colon, the rest of the list is added when that takes at most 640 characters. Longer lists are left alone rather than cut again.

This was tested without paid calls, on the saved search results for 115 questions from the last ten trials:

| Passages after joining neighbours | Before | After |
| --- | ---: | ---: |
| Start in the middle of a sentence | 163 | 2 |
| End in the middle of a sentence | 117 | 10 |
| Required phrases supplied, of 434 | 419 | 420 |
| Text sent to the writer | 819,000 characters | 844,000 characters (+3%) |

Most of the remaining cuts are chart labels and page footers. No text that was supplied before is missing.

The 25 questions from this trial were also run through the live search, with the old and the new code on copies of the same data and no provider keys. The old code returned exactly what the trial used. The new code returned the same passages in the same order for all 25 questions, with 4.5% more text and nothing lost. It supplied one more required phrase, "sluggish network". Three are still missing.

An earlier version completed passages before the final ranking. The ranker then scored different text and swapped one or two passages in 19 of 25 questions, with no evidence that the new ones were better. Ranking now scores the original text and the completed passage is put back afterwards. The content filters still see the completed text.

This check wrote no answers. The [next trial](PDF_COMPLETED_PASSAGES_REVIEW.md) measured the effect on scores. The Mandate summary now receives the exception, and the cybersecurity summary now receives the whole list of warning signs. That summary still lacks the advice to engage a service provider, and the comparison question still lacks the Respond section's list of things to assess. Search did not select either.

## Reproduction

- Use the [Mandate guide](MANDATE_15_REVIEW.md) and the [multi-PDF guide](PDF_CORPUS_REVIEW.md). The [ten-question bank](../../Helper_Scripts/Evals/configs/pdf_search_pool_10.v1.json) has SHA-256 `706ecb5743cc4730fe805015620d7cc4de7ce2e3e20e7517bc08420ae381e1e9`. It is now a regression set. Use different documents for a new held-out trial.
- Preflight and generation used `e14d6e81eaa5e97ae10035f34217c7f27e120caf`, tree `a803f3b225d44d9ce091b96d3f4834881952b365`, which is published on the PR unchanged. All 300 search hits matched the source text exactly.
- Both corpora used the [multi-PDF search settings](../../Helper_Scripts/Evals/configs/pdf_corpus_local.v1.json): 80 candidates, 12 results, best eight kept. The last trial used eight results on both.
- GPT-6 Luna used medium reasoning. Luna made one shared outline for each of six summaries and checked claims for both writers. Both writers received identical evidence for each question.

ADR assessment — No new decision is needed. This adds an evaluation record and two question banks.
