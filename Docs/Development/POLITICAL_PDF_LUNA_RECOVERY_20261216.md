# Luna verification recovery on the political PDF

**Follow-up.** [All 323 draft checks and 64 controls have since completed](POLITICAL_PDF_LUNA_RESUME_20261216.md). The results below describe the interrupted run.

December 16, 2026 · [Draft PR 3480](https://github.com/rmusser01/tldw_server/pull/3480) · TASK-15505.6 · [Run guide](POLITICAL_PDF_MODEL_EVALS.md) · [Previous measurements](POLITICAL_PDF_LUNA_CONSISTENCY_20261216.md)

**Keep the draft in review.** The original 13 unfinished checks all completed. The new draft has 323 provider errors. On the difficult historical panel, decisions changed less often but the verifier still approved unsupported statements. The source assessments in this report are provisional agent judgments. Human calibration remains open.

## What changed

The verifier tests conditional proposals in their stated frame, distinguishes a chapter number from a quantity, checks initials and speaker attribution, and requires an exact source for a named fund. It anchors permission clauses in the original prose. Complex summaries receive a second assessment without seeing the first decision. A split over approval triggers a third assessment. A missing assessment stays incomplete.

The original 12 over-budget checks kept their full passages and citation IDs. Contiguous extraction spans can share one attribution table within the existing 32,000-character limit. A separate fallback factors repeated reference records while retaining the exact notes, citation IDs and offsets for each passage. The remaining invalid response concerned repeated permission language. Each of these 13 checks returned supported on its first isolated Luna call with the original claim and citations. These are replay results, separate from the fresh draft.

Five of six previous likely false rejections now pass, including a two-writer answer, chapter locators, a conditional screening proposal and an acronym. The FCC disclaimer still confuses the chapter author's responsibility with the summary writer's decision to attribute proposals at chapter level. The earlier unsupported claim naming a fund is now rejected.

## Repeatability and source review

The same 52 historically unstable statements ran twice with the same initial prompt hashes, original evidence and no stored verdicts. Luna used 241 calls across 104 decisions including clause checks and tie breaks. The 11 ambiguous statements count only toward agreement. The remaining 31 negative and 10 positive statements each yielded two observations. This panel was selected for instability and informed development.

| Measurement | Earlier comparison | Recovery run, v25 |
| --- | ---: | ---: |
| Approval changed between runs | 18 / 52 | 13 / 52 |
| Likely false approvals | 24 / 62 | 25 / 62 |
| Likely false rejections | 4 / 20 | 4 / 20 |

The 170 controls comprise 154 previous cases and [16 new cases](../../Helper_Scripts/Evals/configs/political_pdf_recovery.v1.json). One incomplete control needed a technical retry. The final results matched 164 labels. The verifier rejected all 83 distorted statements, identified the uncited statement and accepted 80 of 86 provisional positives. The 16 recovery cases and 12 prior consistency cases agreed across both runs. The separate held-out suite matched 14 of 16 labels with no negative approvals.

Two of the six positive misses merit particular attention. The verifier inverted Lassman's rebuttal about export financing and rejected an annual reporting duty because the excerpt described requiring the agencies to publish it. The other four involve federal scope, nonreciprocal tariffs, congressional consideration of a review and similar versus identical proof. Keep the frozen expectations until a reviewer adjudicates them.

## Fresh walkthrough

The primary run used OpenAI `gpt-6-luna` and protocol v25 in a new local workspace with a fresh upload, indexing, retrieval, generation and verification. The [original PDF](https://static.heritage.org/project2025/2025_MandateForLeadership_FULL.pdf) matched 4,721,064 bytes and SHA-256 `7f2e97507370bbadb109034ecda0085c5a2e5f3837cfb843da272c3a41523c4c`. The source had 922 pages and 2,434,384 characters. The first job stopped with six chapters complete and two failed. Resuming that same new job recovered all 110 portions, all 30 briefs and the overview. The briefs cited 98 portions directly and the overview cited all 30 chapters.

| Surface after retries | Supported | Unsupported | Contradicted | Uncited | Incomplete |
| --- | ---: | ---: | ---: | ---: | ---: |
| Extracted points | 2,657 | 425 | 46 | 0 | 100 |
| Chapter summaries | 831 | 112 | 5 | 11 | 207 |
| Overview | 27 | 4 | 0 | 0 | 16 |
| QA, both contexts | 109 | 10 | 0 | 0 | 0 |

Text and hybrid retrieval covered every expected page for all 13 questions. Vector retrieval covered all pages for 11, missing R03 and partially covering R04. Of 26 answers, 12 cleared verification initially and 18 cleared after retrying 12 technical failures against the same evidence. Nine passed per context. A second Luna pass screened all 119 QA findings. Source review of 22 selected findings found nine justified approvals, nine justified rejections and four ambiguous cases. The remaining 97 had no separate source adjudication.

The four rejected overview claims warrant review. Page 57 distinguishes the White House Office from the broader staff. Pages 583–584 distinguish FBI restrictions from DOJ monitoring. Page 400 contrasts fundamental research with government selection of technologies without expressly prescribing that research. Page 729 assigns an actor to individual tax reform but states the corporate rate proposal separately.

All 6,218 citation links matched source hashes and page bounds. The structural check passed and strict support failed. Markdown, HTML and JSON export correctly returned HTTP 409 for the unaccepted draft. The offline research ZIP built from the saved artifact and original-media Chatbook passed all 41 file hashes, 30 chapter links and the original PDF hash. Browser restore and publication approval were outside this check.

## What remains after the provider stopped

Before the last recovery work, 292 statements had reached the verification deadline, one had an invalid response and two exceeded the evidence budget. The two new long groups now fit at 22,837 and 27,459 characters. Neither has a completed model decision. OpenAI reported HTTP 429 with `credit_balance_exhausted`. All 323 errors in the final saved draft are provider failures.

The first reference fallback also changed the evidence encoding for eight previously complete extraction reports containing 157 decisions. On replay, 72 became provider errors, including 59 earlier approvals and 13 earlier rejections. Nine other decisions crossed the approval boundary. The fix preserves the existing contiguous projection before applying the fallback. Offline reconstruction matched the earlier text, evidence and parsed units for all 141 reports. The original observations remain unchanged. Of those 72 earlier decisions, 59 also meet v26 compatibility rules. The remaining 13 need a fresh check under the updated protocol. Of the 323 failures, 251 had no earlier terminal decision. A confirmed spent balance now stops new calls in that summary job. A new attempt starts with a fresh quota check on its first provider call.

The shared branch advanced to v26 during this run. A separate fresh upload and QA pass produced 112 supported, eight unsupported and two contradicted findings, with 18 of 26 answers fully supported. The held-out suite matched 15 of 16. The expanded controls matched 119 of 122 completed decisions, including all 16 added cases, with 64 of 186 incomplete. Just one historical pair completed both runs. This cannot establish v26 repeatability. The newer controls, overview and chapter review, and a new independent sample require funded calls. No technical error counted as a rejection or approval.

## Engineering evidence

The isolated local `python Helper_Scripts/ci/run_local_ci.py --fast` passed with 3,521 tests passed, 12 skipped and one unexpected pass before the final receipt and quota corrections. The final focused run passed 764 tests across Claims, citation APIs, section verification, attribution, evaluation workflow, reports, footnotes and adapter sanitization. Ruff passed and Bandit found no issues in changed production Python. Raw drafts, billing information and per-claim source excerpts stay local.

ADR required: no. [ADR-152](../ADR/152-research-citation-bound-claims-verification.md) already covers citation-bound verification and separate reviewer acceptance.
