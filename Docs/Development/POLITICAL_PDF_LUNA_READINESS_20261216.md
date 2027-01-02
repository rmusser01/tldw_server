# Large PDF indexing and Claims review, December 16, 2026

[PR #3480](https://github.com/rmusser01/tldw_server/pull/3480) · TASK-15505.6 · [Run guide](POLITICAL_PDF_MODEL_EVALS.md) · [Previous walkthrough](POLITICAL_PDF_LUNA_GENERATION_20261215.md)

**Keep a reviewer in the publication path.** The fresh upload was ready for search when the job completed. All 30 chapter briefs opened offline, and 19 of 26 answers passed every automated check after retry. Source review still found overstatements. In a repeat check of 734 chapter findings on unchanged text and evidence, 52 crossed the approval boundary.

## What was measured

The local app processed the [same PDF](https://static.heritage.org/project2025/2025_MandateForLeadership_FULL.pdf) with a new database, workspace and CPU index on December 15–16 Pacific time. The original download matched all 4,721,064 bytes and SHA-256 `7f2e97507370bbadb109034ecda0085c5a2e5f3837cfb843da272c3a41523c4c`. The app extracted 2,434,384 characters from 922 pages and indexed 2,595 embeddings. The job remained at 95% during embedding and completed after about eight minutes. Two reads returned the same navigation version. A source-specific readiness check passed before vector or hybrid retrieval.

The app now waits for requested PDF embeddings before reporting completion. A failed vector step leaves a warning and a text-only path. The runner checks that the selected source has a current index and leaves text-only evaluations available. The writer and verifier also preserve preconditions, actor assignments and the distinction between a priority and a way of pursuing it. The packaged QA prompt and focused runner ask for locally supported subject names and contributor positions and limit absence claims to the excerpts.

OpenAI `gpt-6-luna` generated the analysis from scratch. No answers, summaries, index or verdicts from previous walkthroughs were loaded. A development run using the earlier verifier was stopped after 15 portions. A new job wrote all 110 portions and 30 chapter briefs from the fresh upload. Subsequent checks deliberately held those drafts fixed to test verifier changes. The API regenerated the overview when the extraction groups changed. The last two rule changes also received ten targeted live checks. They did not trigger a new run of every QA question or control. All statuses below are model judgments or agent source review. Human calibration remains pending.

## Outcomes

| Check | Previous walkthrough | Latest measurement |
| --- | ---: | ---: |
| Expected pages found, text / hybrid | 13 / 13 each | 13 / 13 each |
| Expected pages found, vector alone | 11 / 13 | 11 / 13 |
| Whole answers supported after incomplete checks | 16 / 26 | 19 / 26 |
| Chapter findings supported | 953 / 1,095 | 1,079 / 1,239 |
| Overview findings supported | 37 / 47 | 33 / 40 |
| Chapters cited by overview | 30 / 30 | 30 / 30 |
| Source portions cited in the chapter briefs | 95 / 110 | 96 / 110 |
| Distorted controls approved on the full run | 0 / 61 | 1 / 69 |
| Provisional positives rejected on the full run | 6 / 64 | 7 / 72 |
| Historical held-out labels matched exactly | 13 / 16 | 13 / 16 |

Different drafts and a larger control set limit direct comparisons. The latest briefs contain 39,827 whitespace-separated words including citations. The 14 portions without direct links are coverage prompts for review. Some contain notes or references. A missing link alone does not establish a missing policy point. Vector-only retrieval missed R03 and R04, both involving comparisons of contributor positions.

### Verification and retries

| Stage | Supported | Unsupported | Contradicted | Uncited | Unchecked or error |
| --- | ---: | ---: | ---: | ---: | ---: |
| Extracted points | 2,903 | 428 | 33 | 0 | 15 |
| Chapters | 1,079 | 143 | 5 | 12 | 0 |
| Overview | 33 | 6 | 1 | 0 | 0 |
| QA with reference pages | 52 | 3 | 0 | 0 | 0 |
| QA with retrieval | 52 | 5 | 0 | 0 | 0 |

Each of 13 questions ran against reference pages and independently retrieved passages. The first pass supported 18 complete answers and 102 of 112 findings. Two incomplete checks were retried against identical statements and evidence. Both returned supported, yielding 10 of 13 reference and 9 of 13 retrieved answers. The earlier full QA pass on the same upload yielded 16 of 26 after retries. The difference across runs cannot be attributed to the prompt alone.

The last report retry preserved 4,645 terminal decisions byte for byte. Of 13 incomplete findings, ten returned supported, one contradicted and two returned invalid judge responses. A further 13 extraction findings exceeded the evidence limit and stayed unverified. Of the 12 uncited chapter items, eight introduce bylines and four are bold topic labels. Keep the byline checks. The four labels are review noise.

All **6,378 evidence links** matched the registered text hashes and physical page bounds, including 162 QA links. Structural summary checks passed. The strict support gate failed. A matching page and text hash establishes where to look. A reviewer still needs to check whether the passage supports the wording.

### False decisions and reproducibility

The full 142-case suite includes 69 distorted statements, 72 provisional positive examples and one correctly identified uncited example. The 12 [scope and readiness cases](../../Helper_Scripts/Evals/configs/political_pdf_scope_readiness.v1.json) and both [priority controls](../../Helper_Scripts/Evals/configs/political_pdf_priority_objects.v1.json) passed. Earlier misses involving the actor of a coordinated instruction, the scope of bilateral aid and a quotation spanning two adjacent passages also passed. The remaining negative assigned a prohibition to a successor agency based on a capacity limitation concerning its predecessor. A targeted recheck rejected it and retained the matching positive. **The full-suite result remains one false approval.**

The seven rejected positives require label review. The examples include platform scope, who directs DOJ, tariff reciprocity, attribution of a privacy warning, timing of a program review, when to broaden a policy standard, and the difference between similar and identical proof. The last example in particular asserts a stronger standard than the citation. Existing labels were left unchanged.

On the separate historical 16 cases, two expected approvals were rejected for missing organization or section identity. One insufficient-evidence case was classified as contradicted. No negative was approved. These labels are provisional and have been inspected in earlier runs.

A second Luna pass screened 112 QA findings, 40 overview findings and a 77-item chapter sample. The chapter sample is the union of two seeded selections of one approval and one rejection per chapter where available. It deliberately overrepresents disagreements. The source audit covered all rejected items in that sample, disputed approvals and additional targeted approvals. The table counts only the 73 items directly assessed. Unreviewed agreements are excluded. The second pass used the same model and is not independent ground truth.

| Source-reviewed items | Reviewed | Likely false approvals | Likely false rejections | Ambiguous |
| --- | ---: | ---: | ---: | ---: |
| QA | 23 | 2 | 1 | 0 |
| Overview | 8 | 0 | 1 | 2 |
| Chapter sample | 42 | 3 | 5 | 8 |

One QA approval changed the priority from commercialization to partnerships. Its subsequent exact recheck correctly rejected it. The other introduced a task force using a passage that only reported a speaker's response. Both answers already had at least one other rejected finding. In the chapter sample, the suspect approvals lost a grade restriction, a conflict-of-interest qualification and the scope of a workforce rule. A correctly attributed two-author comparison was rejected because the verifier expected each passage to identify both contributors. An overview sentence was split between two agencies before their shared verb.

The strongest signal for further work is **decision stability**. The 30 chapter texts and their evidence hashes matched across the last two passes. Of 734 findings in 18 refreshed chapter reports, 31 went from rejected to approved and 21 went the other way. The remaining 505 chapter findings were retained. Rechecking was targeted at reports affected by rule changes. The verifier version changed between passes, so model variability cannot be isolated. Preserve evidence and the original decisions when testing future changes. Prioritize speaker-specific evidence, shared subjects and a human review of disputed positive labels before lowering any threshold.

## Offline reading and UX

The first ZIP retained the PDF and report data but withheld the offline chapters. A single extraction batch repeated 27 temporary passage markers across 39 evidence rows. The repair removes a redundant suffix only when the saved passage identity matches exactly, including the case of two declared adjacent IDs. It does not infer missing passage IDs or expand arbitrary ranges. Resumed reports now carry that correction into the evidence displayed to readers.

The rebuilt ZIP passed CRC and all 41 manifest checks. The original PDF matched byte for byte. Reopening the package recovered the exact report and section data, 30 linked chapter pages, and 14,840 page links within the PDF. Direct Markdown, HTML and JSON publication returned HTTP 409 while the artifact remained unaccepted. The pack is a review copy. This run used the local API and production frontend pack builder. It did not repeat the VIP browser exercise, cross-server restore or a saved-notes migration.

| Nielsen Norman Group heuristic | Observation | Status |
| --- | --- | --- |
| Visibility of system status | Analysis could start while indexing was still changing the source version. | Fixed in the PDF job and runner. |
| Error prevention | Temporary extraction labels could block the entire offline reader. | Fixed and verified by reopening the pack. |
| Match between system and real world | A valid link can accompany an overstated recommendation or an incorrect speaker. | Keep source review before publication. |
| Recognition rather than recall | Four topic labels appear as uncited findings. | Open. Distinguish plain topic labels from bylines and substantive headings. |
| Help users recognize and recover from errors | Two judge failures and 13 evidence-limit items remain. | Preserve incomplete status. Show the affected passage and a targeted recovery action. |

## Verification and decision record

The final focused backend run passed 472 tests. Earlier checks included 355 QA and runner tests, 542 backend tests and 46 frontend tests. Suites overlap. Ruff, diff checks and the combined OpenAPI drift check passed. Bandit reported test assertions and two existing test literals only. The PR remains a draft for the requester's change summary and human calibration.

[ADR 152](../ADR/152-research-citation-bound-claims-verification.md) governs source-bound verification. No new ADR is required. The existing evidence ownership, approval threshold and review gate remain in place.
