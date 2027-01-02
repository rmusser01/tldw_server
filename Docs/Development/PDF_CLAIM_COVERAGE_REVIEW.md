# Overlooked details, writer scope notes and shared verification limits

21 December 2026 · [PR #3480](https://github.com/rmusser01/tldw_server/pull/3480) · TASK-15505.57

**Mandate did not recover. It stayed at 77 usable first answers out of 90. On five fresh PDFs, 46 of 60 were usable.** DeepSeek passed all 45 Mandate answers. Luna fell from 34 to 32. Incomplete first-answer checks dropped from nine to one.

## First attempts

| Writer | Mandate passes /15 | Mandate total | [Previous Mandate](PDF_FOLLOWUP_EVIDENCE_REVIEW.md) | Fresh panel passes /10 | Fresh panel total |
| --- | --- | ---: | ---: | --- | ---: |
| GPT-6 Luna | 11, 10, 11 | 32/45 | 34/45 | 8, 9, 6 | 23/30 |
| DeepSeek Flash | 15, 15, 15 | 45/45 | 43/45 | 8, 8, 7 | 23/30 |

The frozen NotebookLM result is 8/15 for a single historical Mandate pass. No new NotebookLM run was made. The previous fresh panel scored 42/60 on different PDFs, so the two panel totals do not establish a trend. All 150 first responses were parseable. No draft was replaced or dropped.

| Corpus and writer | Accurate | Complete | Citation coverage | Citation support | Usable |
| --- | ---: | ---: | ---: | ---: | ---: |
| Mandate · Luna /45 | 37 | 42 | 45 | 37 | 32 |
| Mandate · DeepSeek /45 | 45 | 45 | 45 | 45 | 45 |
| Fresh · Luna /30 | 27 | 27 | 30 | 26 | 23 |
| Fresh · DeepSeek /30 | 28 | 25 | 30 | 28 | 23 |

### What went wrong on Mandate

Every failure was Luna's. Each entry lists the failed pass numbers. The other eight questions passed all six times.

| Question | Luna | Why it failed |
| --- | --- | --- |
| R02 · regional offices | 2 | Widened an objection to calling government a premier job creator into opposition to federal job creation. |
| R03 · report arguments | 1, 2, 3 | Described programs aimed at embedding exporters as programs that embed them. |
| R04 · access to financing | 1 | Dropped the foreign scope of P3's two alternatives. |
| H01 · forecasting | 1, 3 | One stated a contested cost and quality claim without attribution. One attached the reason for commercialization to a different recommendation. |
| H06 · representation | 2 | Named neither bill. |
| X01 · White House roles | 2, 3 | One omitted clear lines of authority. One turned procurement policy into procurement. |
| S01 · short summary | 1, 2, 3 | Two ran to 189 and 184 words against a 180-word ceiling. One turned contacts for each part of government outside the White House into "outside-government contacts". |

**The new writer notes did not stop the errors they describe.** This build tells the writer to keep a stated goal as a goal and to keep a reason with the action it explains. Those notes were in the R03 and H01 prompts and named the right passages. Luna still made the first error in all three R03 answers and the second in one H01 answer. DeepSeek made neither. The verifier flagged all four.

### Five previously unseen PDFs

Each cell counts usable first attempts out of three.

| PDF | Luna comparison | DeepSeek comparison | Luna summary | DeepSeek summary |
| --- | ---: | ---: | ---: | ---: |
| Passive solar design | 2 | 3 | 0 | 0 |
| USGS well guide | 3 | 3 | 3 | 3 |
| NASA eclipse poster | 3 | 3 | 2 | 3 |
| Klamath strawberry guide | 3 | 3 | 2 | 1 |
| Bat lesson plan | 3 | 3 | 2 | 1 |
| **Total** | **14/15** | **15/15** | **9/15** | **8/15** |

- All six solar summaries omitted keeping the southern exposure clear of obstacles. Search did not return that sentence for the question, so no writer saw it. The three anchors for the question all matched, which shows that anchors can miss a gap in the frozen facts.
- One solar comparison dropped "usually" from a threshold.
- Three strawberry summaries credited the guide with the coverage of a separate Oregon State manual that it recommends.
- Two bat summaries never said that the bat is blindfolded. One put the two volunteers in the circle that the trees form around them.
- One eclipse summary cited the wrong passage for a detail and reached 163 words against a 160-word limit.
- Preflight found 32 of 33 anchors in the search hits. The missing "20 minutes" is in the heading above P6. Writers received that heading, and all six answers gave the time.

## What citation verification caught

The verifier completed 149 of 150 first answers. The remaining check hit a moderation execution error and stayed unresolved. The previous run had nine incomplete first-answer checks and two incomplete revision checks. All 21 revision checks completed this time. Verification requests now share a limit of four judge calls per event loop. The drop is consistent with that limit. One run without a control does not prove the cause.

| Verifier decision | Usable | Unusable, citations supported | Citation support failed |
| --- | ---: | ---: | ---: |
| Approved /123 | 106 | 13 | 4 |
| Flagged /26 | 16 | 0 | 10 |
| Incomplete /1 | 1 | 0 | 0 |

- The four unsupported approvals were a Luna S01 summary, a solar threshold and two strawberry summaries. The previous run had none.
- Six of the 16 flags on usable answers share one cause. The verifier does not accept a source heading as evidence for a claim, so it rejected the 20-minute stage time in all six bat comparisons.
- The 13 supported but unusable approvals lacked a frozen fact, an attribution or room within the word limit. The verifier checks support, not completeness.

Twenty-one separate revisions were generated. Four recovered an unusable first draft and two made a usable draft unusable. Eighteen cleared the automated checks, including both of the damaged ones. No revision is included in the scores above.

## How far to trust these numbers

Three marking choices move the totals. Each follows the frozen facts or the previous review.

| Choice | Effect if decided the other way |
| --- | --- |
| Solar summaries fail for a fact that search never supplied | Fresh panel 52/60 |
| "Programs embedding" exporters fails R03, as in the previous review. Two reviews before that accepted it | Mandate 80/90 |
| A source heading supports the 20-minute stage time | Fresh panel 40/60 if headings do not count |

Answers were marked with writer and pass labels shuffled per question. After unmasking, a comparison with the verifier's decisions downgraded one answer, Luna's third bat summary. The masked total was 124/150 and the final total is 123/150. This was one reviewer, with no independent adjudication. The reviewer was a different assistant from the one behind the previous scorecards and followed its recorded marks as precedent.

## What changed

**Look beside the outline.** The summary writer now receives up to four overlooked sentences per selected passage, 1,600 characters in total, copied verbatim from its own evidence. They come from beside an outlined claim or after a requested topic. The planner is also asked to check for intervening steps and for exceptions in the next sentence.

**Name the scope risk before writing.** For general and comparison answers the writer sees which passage IDs contain a stated goal, a reason, a group limit or a duty limited to policy. The notes use general patterns and never quote the passage.

**Share the judge.** Simultaneous reports draw on one pool of four judge calls. Waiting counts against each report's deadline. Moderation still runs on every call and a failed check still counts as incomplete.

## What to try next

- Luna's Mandate errors are mostly small changes of meaning that the verifier already flags. Feeding a flagged claim back for one rewrite of that sentence may help more than further writer guidance. Only the six summaries were eligible for a revision in this trial.
- Let the verifier cite a verified source heading for facts stated in that heading.
- Reject a revision that loses a requested detail the first draft had. Both damaged summaries passed the current checks.

## Reproduction

- Use the [Mandate guide](MANDATE_15_REVIEW.md) and the [multi-PDF guide](PDF_CORPUS_REVIEW.md). The [ten-question bank](../../Helper_Scripts/Evals/configs/pdf_claim_coverage_10.v1.json) was frozen before retrieval. Its SHA-256 is `a749459fed776f6d5061624105f4f3a397c29010962c13f285ccc1da6b5c9c0e`. It is now a regression set. Use different documents for a new held-out trial.
- Indexing, preflight and generation all used `0163a0902022582c822712850c2c613a65387337`, tree `17284217908fdadb739c1f2f855be492ff814ae8`. That commit is published on the PR unchanged, so the tested code and the published code are the same. All 200 search hits matched the source text exactly.
- GPT-6 Luna used medium reasoning with a 16,384-token limit. DeepSeek Flash used 128,000. Luna made one shared outline for each of six summaries and verified claims for both writers. Both writers received identical evidence and messages for each question. Repeats measure variation given the same evidence and outline. They do not measure variation in planning.
- Each answer must pass accuracy, completeness against frozen facts, citation coverage, citation support and usability. Keep later revisions separate from first answers.

ADR assessment — No new decision is needed. Source identity and the claim-verification interface follow [ADR-138](../ADR/138-chat-horizon-4-native-fork-sync-v2-citations-roleplay-media-and-spec-voice.md) and [proposed ADR-152](../ADR/152-research-citation-bound-claims-verification.md). The shared limit sits before the existing fail-closed gateway and leaves the moderation isolation in [ADR-097](../ADR/097-moderation-killable-stdlib-regex-execution.md) unchanged. No storage, API or provider contract changed.

## Engineering checks

The full focused suite passed 1,214 tests on this code before it was committed. On the commit, 545 tests in the three changed test files and 117 static checks passed, with the compile check, Ruff and mypy change checks, repository guards and Bandit.
