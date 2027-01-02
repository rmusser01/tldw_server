# Citation consistency on a full political PDF

December 16, 2026 · [Draft PR 3480](https://github.com/rmusser01/tldw_server/pull/3480) · TASK-15505.6 · [Run guide](POLITICAL_PDF_MODEL_EVALS.md) · [Previous walkthrough](POLITICAL_PDF_LUNA_READINESS_20261216.md)

**Keep review before publication.** The verifier rejected all 75 distorted controls. On the 52 historically unstable examples it approved fewer unsupported statements, but fresh calls disagreed more often. Recovery preserved every completed decision. A saved decision and an independently reproduced decision answer different questions.

## Why 52 decisions changed

The earlier run refreshed 18 complete chapter reports when a single statement matched the priority or prohibition rules. Of 1,239 findings, 505 were reused and 734 were refreshed. In those 734, 31 moved to approval and 21 moved to rejection. Three more switched between negative labels.

I reconstructed the 734 findings from the two saved reports and the owned PDF text. I checked text, offsets, citation IDs, evidence hashes, attribution, parsed clauses and model identity. Running the conditional checks from `2a6794ac663` and `9d9ceb47883` produced zero differences. Only 53 findings even contained a trigger word. This rules out the changed guards as the direct cause of the 52 flips. The historical records cannot distinguish all sources of model and serving variability.

Agent review classified the 52 as 31 needing revision, 10 supported and 11 ambiguous. The main issues were scope (20), actor (8), prerequisites (8), object (4), strength (4), timing (3), identity (2), attribution (2) and relationship (1). The judgments are provisional. The source reviewers in this exercise were automated. There are no new human labels.

## Independent decisions

Each run used OpenAI `gpt-6-luna` with medium reasoning. I submitted each disputed statement twice per configuration with its original citations and attribution context, bypassing saved verdicts. The two request hashes for each pair matched. No case needed a technical retry. An approval flip means a change across the supported boundary.

| Panel | Approval flips | Likely false approvals, first / second | Likely false rejections, first / second |
| --- | ---: | ---: | ---: |
| Original verifier, v21 | 14 / 52 | 24 / 31 and 21 / 31 | 3 / 10 and 2 / 10 |
| Revised verifier, v22 | 18 / 52 | 10 / 31 and 14 / 31 | 1 / 10 and 3 / 10 |

Ambiguous statements count toward agreement only. These cases were selected for previous disagreement and informed development. They cannot estimate general accuracy. A prompt-only experiment also had 18 flips. The subsequent v23 check handles explicitly ordered counts. None of the 52 statements matched its predicate. The repeat figures above come from the actual v21 and v22 calls.

The new version checks each statement's scope, avoids splitting a joint subject after an attribution, and distinguishes a recommendation from an opportunity, requesting a study from conducting it, and near-identical organization names. Compatible statements in a partially outdated report are retained only after checking the complete input identity, parsed units, settings and receipts. A broad rubric change still requires broad rechecking. For example, just 17 of the 734 historical findings were compatible with all intervening changes.

### Fresh sample

I sampled five evaluated, cited findings per completed chapter with seed 15505, without selecting for approval. Their original status was 135 supported and 15 unsupported. A separate call against each exact finding and bound evidence changed 10 of 150 approval decisions. Six became approved and four became rejected. One more changed negative label. No technical retries were needed. This is an equal-chapter sample, not a population-weighted accuracy estimate.

I reviewed all 11 changes. Two original approvals likely needed revision. One omitted a fallback condition for a securities proposal and the other broadened the parental-empowerment argument. One original rejection appeared too strict about an agency mission. Four new approvals were questionable, including a reference that started after the work's title and a claim naming an entity from an unspecified subset. Three flips were ambiguous. The remaining case needed revision under both negative labels.

## Clean walkthrough on v23

An earlier local process stopped during chapter 5. I used a new database and workspace and no earlier generations, retrieval results, embeddings or verification receipts for the final run. The [source PDF](https://static.heritage.org/project2025/2025_MandateForLeadership_FULL.pdf) matched the original 4,721,064 bytes, SHA-256 `7f2e97507370bbadb109034ecda0085c5a2e5f3837cfb843da272c3a41523c4c`. Ingestion took 4 minutes 1 second. Text, vector and citation readiness passed for 922 pages and 2,434,384 characters.

The full summary job ran for about 3 hours 55 minutes before recovery. It produced 110 portions, 30 briefs and an overview citing every chapter. The briefs directly cite 96 of 110 portions. Inspect the other 14 for omissions. A portion can consist of references or other supporting material.

| Final surface | Supported | Unsupported | Contradicted | Uncited | Incomplete |
| --- | ---: | ---: | ---: | ---: | ---: |
| Extracted points | 2,879 | 426 | 36 | 0 | 13 |
| Chapter briefs | 1,046 | 144 | 9 | 11 | 0 |
| Overview | 36 | 6 | 0 | 0 | 0 |
| Reference-page answers | 52 | 7 | 0 | 0 | 0 |
| Retrieved answers | 56 | 3 | 1 | 0 | 0 |

The first recovery retained 4,453 terminal findings byte for byte and retried 153 incomplete checks. It recovered 151. The second kept 4,604 unchanged and recovered one of the last two. One chapter 30 extraction still had an invalid judge response after three attempts. Twelve extraction findings exceeded the evidence limit. All stayed unverified.

Text and hybrid retrieval found the expected pages for 13 of 13 questions each. Vector-only search missed R03 and R04. On the 26 answers, 17 passed on the first attempt. Three technical retries on the original inputs yielded 19 passing answers, 9 reference and 10 retrieved. All 6,330 citation links matched source hashes and page bounds.

The structural summary check passed. The strict support check failed. Direct Markdown, HTML and JSON exports correctly returned HTTP 409 on the unaccepted artifact. The application pack builder used the saved artifact and the server's original-media Chatbook. The offline research ZIP verified all 41 manifest files, all 30 chapter links and the original PDF. This check did not exercise browser restore, notes or a publication approval.

## Controls and source review

The original 142 controls and [12 new paired controls](../../Helper_Scripts/Evals/configs/political_pdf_consistency.v1.json) yielded 148 of 154 expected outcomes. The original run exposed a swap of two agencies' backlog counts. The v23 verifier checks both reversed bindings for the same metric and unit. Both orders passed their expected checks on the final run.

* All 75 distorted controls were rejected and the uncited control was identified.
* Six of 78 provisional positives were rejected. One clear false rejection reversed the author's argument about substituting export financing. Two were ambiguous about federal scope and which conservatives held a position. Three labels warrant review for omitted conditions or the difference between similar and identical proof. Frozen expectations remain unchanged.
* All 12 new cases passed the first run. On independent repetition 11 pairs completed and agreed. One failed technically. Its exact retry returned the expected rejection.
* The separate historical set matched 13 of 16 labels. Two positives lacked the organization or section name in their excerpts. One insufficient-evidence case was marked contradicted. No historical negative was approved.

A second pass with the same model screened 119 QA findings, all 42 overview findings and 60 chapter findings. I checked disputes and recovery cases against the source. Counts below cover only the directly reviewed subset. The samples overlap with the fresh replay and must not be added together.

| Agent source review | Reviewed | Likely false approvals | Likely false rejections | Ambiguous |
| --- | ---: | ---: | ---: | ---: |
| Answers | 28 | 1 | 1 | 7 |
| Overview | 7 | 0 | 1 | 2 |
| Chapter sample | 32 | 0 | 4 | 9 |

The answer on PDF page 872 named a fund absent from its cited fragment. Another answer correctly compared two authors on pages 752 and 759, but the verifier expected both names on each passage. The overview rejection on page 767 lost the noun following the abbreviation U.S. in the judge's extract. Two chapter rejections involved figures present on pages 563 and 779. These are the next regression candidates. Keep the review gate in place.

## Engineering checks

The focused Claims, Workspace and evaluation tests passed (459). Workflow contract tests passed (102). Python 3.12 local fast CI ran serially with offline model loading and passed compile, lint, typing, guards, Bandit, static analysis and pytest (3,247 passed, 267 skipped, one unexpected pass). CI repair included an explicit test UUID for parallel collection, accurate fallback and timeout mocks, removal of duplicate shard assignments and registration of the PDF readiness test.

ADR required: no. [ADR 152](../ADR/152-research-citation-bound-claims-verification.md) already covers owned evidence and separate review. No new persistence or trust boundary was introduced.
