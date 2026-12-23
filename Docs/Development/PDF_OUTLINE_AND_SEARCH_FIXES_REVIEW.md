# Paid trial of the outline and search fixes

22 December 2026 · [PR #3480](https://github.com/rmusser01/tldw_server/pull/3480) · TASK-15505.59

**Mandate scored 71 out of 90, and 78 after rewrites. The [last trial](PDF_COMPLETED_PASSAGES_REVIEW.md) scored 77 and 82.** Four of the 19 misses are answers the app refused because this computer was overloaded. The writers received the same passages as last time for 14 of the 15 questions, so neither fix could have changed those answers. The drop shows how much the score moves between runs.

**The outline fix worked.** The Medicare hospice guide addresses its reader as "you" throughout. Its summary passed five times out of six, and the sixth was only too long. Under the old rule the writer would have received two of its six required facts. In the last trial, two guides like this failed all 12 times.

**The five new PDFs scored 49 of 60, then 48.** Search missed one fact about water damage, which failed one question all six times.

## Results

| Writer | Mandate first answers /15 | Mandate total | Last trial | After rewrites | Last trial | New PDFs /10 | New total | After rewrites |
| --- | --- | ---: | ---: | ---: | ---: | --- | ---: | ---: |
| GPT-6 Luna | 9, 11, 12 | 32/45 | 35/45 | 37/45 | 42/45 | 6, 9, 8 | 23/30 | 24/30 |
| DeepSeek Flash | 14, 12, 13 | 39/45 | 42/45 | 41/45 | 40/45 | 9, 8, 9 | 26/30 | 24/30 |
| **Both** | | **71/90** | **77/90** | **78/90** | **82/90** | | **49/60** | **48/60** |

"After rewrites" counts an adopted revision in place of its first answer. The new PDFs differ in every trial, so their totals do not show a trend.

| Counting only the 145 requests that returned an answer | First answers | After rewrites |
| --- | ---: | ---: |
| Mandate | 71/86 | 78/86 |
| New PDFs | 49/59 | 48/59 |

| Mandate over four trials | First answers | After rewrites | Without S01 /84 | S01 /6 |
| --- | ---: | ---: | ---: | ---: |
| [Sentence rewrites](PDF_SENTENCE_REWRITE_REVIEW.md) | 77 | 83 | 73, then 79 | 4, then 4 |
| [Wider search](PDF_SEARCH_POOL_REVIEW.md) | 72 | 77 | 72, then 77 | 0, then 0 |
| [Completed passages](PDF_COMPLETED_PASSAGES_REVIEW.md) | 77 | 82 | 73, then 76 | 4, then 6 |
| Outline and search fixes | 71 | 78 | 67, then 73 | 4, then 5 |

| Corpus and writer, first answers | Accurate | Complete | Citation coverage | Citation support | Usable |
| --- | ---: | ---: | ---: | ---: | ---: |
| Mandate · Luna /45 | 36 | 41 | 44 | 36 | 32 |
| Mandate · DeepSeek /45 | 40 | 41 | 42 | 40 | 39 |
| New · Luna /30 | 29 | 26 | 30 | 29 | 23 |
| New · DeepSeek /30 | 29 | 26 | 29 | 29 | 26 |

A refused request scores zero in every column.

### Mandate

Each entry lists the failed first-answer passes. The other six questions passed all six times.

| Question | Luna | DeepSeek | Why it failed |
| --- | --- | --- | --- |
| R03 · report arguments | 1, 2, 3 | 3 | Described programs aimed at embedding exporters as programs that embed them. All four were repaired. |
| R04 · access to financing | 1, 2 | | Dropped the limit to foreign beneficiaries. One was repaired. The other lost its direct answer. |
| H01 · forecasting | 1, 2 | | Attached a reason to the wrong proposal. One was repaired. |
| H06 · worker voice | 1, 3 | 2 | Two never named one of the two Acts. One was refused. |
| X01 · White House roles | 1, 2 | 2 | One changed a duty, one left out clear lines of authority, and one was refused. |
| S01 · short summary | 3 | 2 | One was a word too long. One never named the contributor, and was repaired. |
| H05 · consumer bureau | | 3 | Widened a limit on penalty funds. Repaired. |
| H02 · survey functions | 1 | | Refused. |
| H07 · budget figures | | 1 | Refused. |

### Five previously unseen PDFs

Each cell counts usable answers out of six, first answers and then after rewrites.

| PDF | Comparison | Summary | Failures |
| --- | ---: | ---: | --- |
| USGS volcanic ash fact sheet | 6, 6 | 5, 6 | One said ash clouds travel thousands of miles. The source says they can. Repaired. |
| Copyright Office Circular 1 | 6, 4 | 5, 5 | One summary was five words too long, and was shortened. Three rewrites did damage. See [below](#rewrites). |
| EPA mold guide | 0, 0 | 4, 4 | Search missed the water damage fact. One summary left out the key to mold control. One was refused. |
| Medicare hospice guide | 6, 6 | 5, 5 | One was 10 words too long. Its rewrite was refused. |
| Reclamation hydropower booklet | 6, 6 | 6, 6 | |
| **Total** | **24, 22** | **25, 26** | |

## The outline fix

For a short summary, a model first proposes claims. A check then keeps only claims that match the source, and the writer mostly receives the passages behind them. The check used to reject every claim that began with "you" or "your".

| Hospice summary | Old rule | With the fix |
| --- | ---: | ---: |
| Claims kept, of 8 proposed | 1 | 8 |
| Passages for the writer, of 29 | 3 | 6 |
| Required phrases in those passages, of 6 | 2 | 6 |

The old-rule column comes from replaying the saved outline without paid calls. The other five outlines come out the same under both rules. So the direct evidence is one document, answered six times.

## Search

- Every pass received the same passages for every question. No run stopped because a search result changed, which happened last time.
- Search supplied 50 of 52 required phrases on the new PDFs.
- **Mold.** It missed the sentence that says damage from sewage or other contaminated water calls for a professional. All six answers left the point out, and none invented one.
- **Volcanic ash.** The health advice was found, but its text is mixed with labels from a map. The outline check dropped the claim. The writers still received the passage and all six summaries gave the advice.

## Refused answers

Five first answers and one rewrite came back as "Moderation is currently unavailable". The app gives each moderation check two seconds, and there is no setting for it. This computer was running many other test suites, with a load of about 80 to 140 on 18 cores. None of the 150 requests in the last trial was refused, at a load of 45 to 70.

- In four of the five, DeepSeek had accepted the request, and the refusal came 20 to 188 seconds later. That points to the check on the finished text. A user would pay for an answer and never see it.
- They count as misses here. That rule was fixed before any answer was read.
- After grading, each of the five was asked once more with the same passages. All five answers were usable. With them in place of the refusals, first answers would score 75/90 on Mandate and 50/60 on the new PDFs. They are not in the scores above, and they were not graded blind.

## Rewrites

| Kind | Tried | Adopted | Repaired | Damaged |
| --- | ---: | ---: | ---: | ---: |
| Disputed sentences | 30 | 28 | 7 | 3 |
| Whole draft | 27 | 24 | 3 | 1 |

Eight of the 10 repairs were on Mandate. All four damaged answers had been usable. The checker had wrongly disputed three of them. It had approved the fourth, but a separate check for missing details asked for a rewrite.

- Two copyright comparisons gained a rule about registering twice. The source says that rule ended in 1992, and the rewrites do not.
- One copyright summary changed "U.S. works" to "works in the United States", which is a different group.
- One Mandate answer gained a Supreme Court condition that the book attaches to something else. The same thing happened twice in the last trial.

## What citation verification caught

The checker completed 143 of the 145 first answers it received. The other two stopped when a call to the checking model failed.

| Checker decision on first answers | Usable | Supported but unusable | Citation support failed |
| --- | ---: | ---: | ---: |
| Approved /109 | 95 | 13 | 1 |
| Flagged /34 | 23 | 1 | 10 |

- It caught 10 of 11 unsupported answers. The last trial caught eight of nine.
- **Two thirds of its flags fell on usable answers.** Last time it was about half.
- The clearest pattern is a limit stated once. The copyright question asks about works created since 1978, and each answer says so at the start. The checker reads one sentence at a time, so it disputed later sentences for not repeating the date. It flagged all six answers, and all six were right. Two of them were then damaged by the rewrite.

## How far to trust these numbers

| Choice | Effect if decided the other way |
| --- | --- |
| Refused requests count as misses | Mandate 71/86, then 78/86. New PDFs 49/59, then 48/59 |
| Answers fail for a fact the writer never received | New PDFs 55/60, then 54/60 |
| "Programs embedding" exporters fails R03, as in earlier reviews | Mandate 75/90 first answers, no change after rewrites |
| Leaving out the name of an Act fails H06, as in an earlier review | Mandate 73/90, then 80/90 |
| Two S01 summaries pass without the proposed staff chart | Mandate 70/90, then 76/90 |
| Adding the ended registration rule fails two copyright rewrites | New PDFs 50/60 after rewrites |

- **Range.** The 16 previous Mandate trials ranged from 72 to 86 first answers. This one is just below that range, with four refusals. Without them it scored 83%, against 86% last time.
- **Marking.** Writer and pass labels were hidden until every answer was graded. No grade changed afterwards. This was one reviewer, who also wrote the code and the questions.
- **A run that was stopped.** The first attempt ran four passes at once. That overloaded the server, and 34 claim checks failed because a lookup of provider settings ran out of time. The attempt was set aside before grading, and 22 answers were paid for twice. The trial then ran two passes at a time, as before, with that lookup allowed 60 seconds instead of 10. Questions, outlines, prompts, models and search did not change.

## What to try next

- Stop the checker disputing a limit already stated. This explains about nine of the 23 false alarms. The question part is [done](#follow-up-showing-the-checker-the-question).
- Stop a busy server from discarding finished answers. The moderation limit and the provider lookup both fail this way.
- Clean labels, tags and joined words out of PDF text.
- Do not use sentence rewriting in the app yet. Over four trials it has repaired 27 Mandate answers and damaged seven. On new PDFs it has repaired none, and it damaged two in this trial.

## Follow-up: showing the checker the question

The checker judged each sentence with only its cited passages. It now also sees the question, marked as untrusted and not evidence. A limit set by the question no longer has to be repeated in every sentence. A fact found only in the question is still unsupported. Requests without a question, such as section reports, use the same prompt as before.

Saved first answers were checked again with GPT-6 Luna, with and without the change. The passages had to match the saved ones exactly. Grades were not changed. The rules for keeping the change were written before each run.

| Saved first answers | Without | With |
| --- | ---: | ---: |
| **Fresh: 125 answers from trials 22 to 27** | | |
| Usable but flagged at the time, now approved | 12/69 | 15/69 |
| Unsupported, caught | 29/36 | 30/36 |
| Usable and approved at the time, still approved | 20/20 | 20/20 |
| **Seen: 145 answers from trials 28 to 31** | | |
| Usable but flagged at the time, now approved | 14/78 | 33/78 |
| Unsupported, caught | 39/47 | 43/47 |
| Usable and approved at the time, still approved | 20/20 | 20/20 |

- **It did no harm in either set.** No answer caught without the question was approved with it, and no approved answer in the samples was newly flagged.
- **The gain on fresh answers could be chance.** Four more were approved and one fewer. All but seven of the 69 are Mandate answers, whose questions seldom set a limit. Mandate moved little in the seen set too, from 12 to 17 of 50.
- **The clear gain is on the new PDFs in the seen set**, from 2 to 16 of 28. All six copyright answers are now approved. The design was chosen after reading results on these same answers, so a new trial should confirm it.
- **Most false alarms remain.** The checker still flagged 99 of the 147 usable answers it had flagged before. Simply asking again cleared 26 of them without the change.

A first version also showed the earlier sentences of the answer. It approved as many usable answers in the seen set, 33 of 78, but was rejected. It approved an answer that drops the limit "not used to recompense wronged consumers", and gave the earlier sentence as its reason. The version kept here flags that answer. It follows that a limit stated only in an earlier sentence is still disputed.

Each version was run once. The replay made 2,429 checker calls. Seventeen answers from trials 22 and 23 were left out because the app now builds their author and heading note differently. Trials 22 to 26 supplied only Mandate answers, because their databases were not kept.

## Reproduction

- Use the [Mandate guide](MANDATE_15_REVIEW.md) and the [multi-PDF guide](PDF_CORPUS_REVIEW.md). The [ten-question bank](../../Helper_Scripts/Evals/configs/pdf_outline_search_fixes_10.v1.json) has SHA-256 `0f3fb2fb31a95c65e7b9072547c9cb5687f2f9a1d61904dd7970cf3ad010d114`, the same file the trial used. It is now a regression set. Use different documents for a new held-out trial.
- Generation used `28345296a6776b899a29d44a7f0d96d6d6993837`, tree `09b072bf0d9bf6ac201f5163a0541d6fc73b9d11`, which is published on the PR unchanged.
- Both corpora used the [multi-PDF search settings](../../Helper_Scripts/Evals/configs/pdf_corpus_local.v1.json), as in the last two trials.
- The server ran with `TLDW_LLM_PROVIDER_OVERRIDE_REFRESH_TIMEOUT_SECONDS=60` and `TLDW_LLM_PROVIDER_OVERRIDE_MAX_STALE_SECONDS=300`.
- GPT-6 Luna made one shared outline for each of six summaries and checked claims for both writers.

ADR assessment — No new decision is needed. This adds an evaluation record and a question bank. The follow-up adds an optional `question` field to an existing request. Response formats and saved results are unchanged.
