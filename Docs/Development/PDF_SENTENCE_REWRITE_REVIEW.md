# One rewrite for each disputed sentence

21 December 2026 · [PR #3480](https://github.com/rmusser01/tldw_server/pull/3480) · TASK-15505.58, search update TASK-15505.59

**First answers did not improve. Mandate stayed at 77 usable out of 90. Rewriting the sentences the citation check disputed raised it to 83.** On five fresh PDFs, 30 of 60 answers were usable before and after rewriting. Five of those ten questions lacked a required fact that search had missed, and a rewrite cannot supply it. [Search has since been changed](#search-fix-after-the-trial). The [next trial](PDF_SEARCH_POOL_REVIEW.md) tested it and found no gain on Mandate.

## Results

| Writer | Mandate first answers /15 | Mandate total | [Previous Mandate](PDF_CLAIM_COVERAGE_REVIEW.md) | After rewrites | Fresh panel /10 | Fresh total | After rewrites |
| --- | --- | ---: | ---: | ---: | --- | ---: | ---: |
| GPT-6 Luna | 11, 12, 12 | 35/45 | 32/45 | 40/45 | 5, 5, 5 | 15/30 | 15/30 |
| DeepSeek Flash | 13, 15, 14 | 42/45 | 45/45 | 43/45 | 5, 5, 5 | 15/30 | 15/30 |
| **Both** | | **77/90** | **77/90** | **83/90** | | **30/60** | **30/60** |

"After rewrites" counts an adopted revision in place of its first answer. First answers are never replaced in the record. The frozen NotebookLM result is 8/15 for a single historical Mandate pass. No new NotebookLM run was made. The previous fresh panel scored 46/60 on different PDFs, so the two panel totals do not establish a trend.

| Corpus and writer, first answers | Accurate | Complete | Citation coverage | Citation support | Usable |
| --- | ---: | ---: | ---: | ---: | ---: |
| Mandate · Luna /45 | 35 | 42 | 43 | 35 | 35 |
| Mandate · DeepSeek /45 | 42 | 45 | 45 | 42 | 42 |
| Fresh · Luna /30 | 30 | 15 | 30 | 30 | 15 |
| Fresh · DeepSeek /30 | 30 | 16 | 30 | 29 | 15 |

## What the rewrites did

The checker disputed sentences in 30 answers that were eligible for a sentence rewrite. One rewrite was rejected at once because it dropped a direct Yes or No. The other 29 were checked again and 25 were adopted.

| First answer | Rewrites | Usable afterwards | Adopted |
| --- | ---: | ---: | --- |
| Unusable | 14 | 10 | 9 of the 10 repairs, 4 that stayed unusable |
| Usable | 15 | 10 | 9 that stayed usable, 3 that were damaged |

- **Nine Mandate answers were repaired.** Three were R03, three R04 and three X01. Each had a small change of meaning, such as describing programs aimed at embedding exporters as programs that embed them.
- **Three Mandate answers were damaged.** Two H05 rewrites attached a Supreme Court condition to interim steps that do not depend on it. One H06 rewrite dropped the direct answer. The second check approved all three.
- **The second check stopped two damaging rewrites and one good one.** The good one was a correct R03 repair.
- **No fresh answer was repaired or damaged by an adopted sentence rewrite.** The gain is shown on Mandate only.

Another 22 revisions replaced a whole draft for a length, coverage or citation placement defect. Fourteen were adopted. None changed whether an answer was usable.

### What went wrong on Mandate

Each entry lists the failed first-answer passes. The other ten questions passed all six times.

| Question | Luna | DeepSeek | Why it failed |
| --- | --- | --- | --- |
| R03 · report arguments | 1, 2, 3 | 1 | Described programs aimed at embedding exporters as programs that embed them. |
| R04 · access to financing | 1, 2, 3 | | Dropped the foreign scope of P3's two alternatives. |
| H01 · forecasting | 3 | | Attached the reason for commercialization to a different recommendation. |
| X01 · White House roles | 1 | 1, 3 | Two turned procurement policy into procurement. One had OMB review the regulatory agenda instead of new regulatory actions. |
| S01 · short summary | 1, 2 | | No answer. The server returned HTTP 502 after about 77 seconds. |

The two empty S01 answers count as failures. OpenAI accepted the requests, but the server log does not say why the replies were unusable, so the cause is unknown. The third attempt worked in 15 seconds.

### Five previously unseen PDFs

Both writers had the same result on every question. Each cell counts usable first attempts out of six.

| PDF | Comparison | Summary | Required fact that search did not return |
| --- | ---: | ---: | --- |
| ADA service animal FAQ | 6 | 0 | Animals must be harnessed, leashed or tethered, with two exceptions |
| NIDDK kidney stone diet guide | 0 | 6 | The list telling calcium oxalate stone formers to reduce sodium and animal protein |
| Copyright Office works made for hire | 6 | 6 | |
| IRS charitable contribution guide | 0 | 0 | Comparison: the $10 and $5,000 disclosure penalty. Summary: an example of a bank record |
| FDIC deposit insurance brochure | 6 | 0 | The list of uninsured products |
| **Total** | **18/30** | **12/30** | |

**Missing evidence, not writing, limited this panel.** The IRS summary also lacked what a record must show. Search did return that passage, but the summary outline left it out, so the writer never received it. Each missing sentence is in the indexed text of its PDF. None appears in any request sent to a writer. Preflight found 26 of 30 anchors in the search hits, and three of the four misses predicted failures. One DeepSeek animal summary stated the leash rule anyway and cited a passage that does not contain it, so it failed on support.

## What citation verification caught

The checker completed 148 of 148 available first answers and all 51 revisions.

| Checker decision on first answers | Usable | Unusable, citations supported | Citation support failed |
| --- | ---: | ---: | ---: |
| Approved /110 | 88 | 22 | 0 |
| Flagged /38 | 19 | 7 | 12 |

- It flagged all 12 unsupported answers. The previous run approved four.
- Nineteen usable answers were also flagged, so half of all flags fell on good answers. This is why a rewrite needs its own check.
- The 22 supported but unusable approvals lacked a frozen fact. The checker tests support, not completeness.

## How far to trust these numbers

| Choice | Effect if decided the other way |
| --- | --- |
| Answers fail for a fact that search never supplied | Fresh panel 59/60 |
| The kidney stone comparison needs the sodium and animal protein advice, which the question does not name | Fresh panel 36/60 |
| "Programs embedding" exporters fails R03, as in the last two reviews | Mandate 81/90, then 84/90 after rewrites |
| Two R04 rewrites pass although they name example foreign companies in place of the general term | Mandate 81/90 after rewrites |
| Two H05 rewrites fail for the added Supreme Court condition | Mandate 85/90 after rewrites |
| The two empty provider replies count as failures | Mandate 77/88 |

Answers were marked with writer and pass labels shuffled per question. After unmasking, a comparison with the checker's reasons downgraded one answer, Luna's first X01. The masked total was 108/150 and the final total is 107/150. A check of the exact requests also corrected the citation support mark on one first answer and two revisions for the IRS summary, because a supplied heading states the rule they used. That did not change any usable total. This was one reviewer, with no independent adjudication.

The adoption rule was fixed before the paid run. Six net repairs out of 90 on one familiar document is modest evidence, and Mandate has guided development for many rounds.

## What changed

**Rewrite only what was disputed.** When the checker rejects specific sentences, the writer gets those sentences, the checker's reasons and the supplied passages. It returns replacements only. Every other sentence, its evidence and the first answer stay as they were.

**Check before adopting.** A rewrite is rejected if it loses an opening Yes or No, drops a number or newly claims that a passage does not state something. The rest are checked again and adopted only when the new wording passes.

The evaluation runner uses this. The app's section summary review still revises the whole draft.

## Problems found outside the trial

CI skips most backend suites on this PR. Running them locally found four problems that earlier commits on this branch had caused. All are fixed here.

- A search with claim checks on returned a server error when the answer was strict extractive. The trial did not use that path.
- The pipeline structure checks had been inspecting a small wrapper instead of the pipeline, and the recorded pipeline outputs were out of date. Each recorded difference was reviewed and matches an intended change. One log test also expected a step this branch had removed.
- Older embedding tests tried to download a tokenizer.
- GPT-6 Luna's token limit was converted later than two existing tests expect. Requests sent to OpenAI were already correct.

## Search fix after the trial

**Cause.** The missing passages were usually found but ranked too low. Keyword and vector search cut a document differently, so the same text often filled several of the eight result slots.

**Change.** The multi-PDF settings now collect up to 80 candidates across both searches. The best eight stay. A small local model picks four more and skips text that is already at least 80% covered. The model previously read only the first 1,000 characters of a passage. It now reads the whole passage. Keeping the best search hits is a new option, `rerank_keep_top`, which is off by default. The other two improvements, reading whole passages and putting repeats last, apply to every search that uses local reranking.

Each number counts required facts found by real search requests. No answers were written.

| Questions | Before, 8 results | 16 results, no other change | New, 8 kept and 4 added |
| --- | ---: | ---: | ---: |
| The five facts missed in this trial | 0/5 | 2/5 | 4/5 |
| Mandate, required pages | 21/21 | 21/21 | 21/21 |
| This panel and the one before, 20 questions | 58/62 | 60/62 | 61/62 |
| Earlier panels, 44 questions | 197/197 | 197/197 | 197/197 |
| New questions, first set of 18 | 83/93 | 86/93 | 89/93 |
| New questions, second set of 24 | 107/120 | 112/120 | 115/120 |

- No fact that the old search found was lost. The writer receives about 60% more text than before, roughly the same as with 16 results.
- The $5,000 penalty in the IRS comparison is still missed.
- The new questions were written by separate agents from the source text alone, and they cover PDFs from earlier panels. Their first use rejected one design. They also helped choose the final one, so they are no longer unseen.

**Two designs were rejected.** Splitting a question into parts found three of the five missed facts, but on the first new set it found 72 facts where plain search found 83. Letting the local model choose all 12 results lost six facts from earlier panels and four Mandate pages that plain search had found.

**A regression was fixed.** An earlier commit on this branch made evaluation jobs lose document results, because those jobs run without a signed-in user. They now search with the job owner's own access.

## What to try next

- Repeat the paid Luna and DeepSeek trial with the new search on PDFs that neither trial has used.
- Stop the summary outline from dropping a passage that answers part of the question, as it did for the IRS summary.
- Do not use sentence rewriting in the app yet. It should first repair answers on unseen documents where the evidence is complete.
- Reject a rewrite that adds a condition the first answer did not have. That would have stopped both H05 errors.
- Log why a provider reply was rejected, without its content.

## Reproduction

- Use the [Mandate guide](MANDATE_15_REVIEW.md) and the [multi-PDF guide](PDF_CORPUS_REVIEW.md). The [ten-question bank](../../Helper_Scripts/Evals/configs/pdf_sentence_rewrite_10.v1.json) was frozen before retrieval. Its SHA-256 is `954f82d1519caa144f8fcca928931d08e164129abd9fb79233d0f00b61b9af42`. It is now a regression set. Use different documents for a new held-out trial.
- Indexing, preflight and generation all used `e7da4aa19273f08744fd4b6c39cd12874591bd57`, tree `ae120388e105686e957c1f117c47e2e306875d7e`. That commit is published on the PR unchanged. Later commits fix the problems listed above and add this report. All 200 search hits matched the source text exactly.
- GPT-6 Luna used medium reasoning with a 16,384-token limit. DeepSeek Flash used 128,000. Luna made one shared outline for each of six summaries and checked claims for both writers. Both writers received identical evidence and messages for each question. Repeats measure variation given the same evidence and outline. They do not measure variation in planning.

ADR assessment — No new decision is needed. Source identity and the claim-verification interface follow [ADR-138](../ADR/138-chat-horizon-4-native-fork-sync-v2-citations-roleplay-media-and-spec-voice.md) and [proposed ADR-152](../ADR/152-research-citation-bound-claims-verification.md). No storage, API or provider contract changed.
