# Luna walkthrough on December 14, 2026

[Draft PR #3480](https://github.com/rmusser01/tldw_server/pull/3480) · TASK-15505.6 · [Evaluation guide](POLITICAL_PDF_MODEL_EVALS.md) · [Previous run](POLITICAL_PDF_LUNA_STABILITY_20261213.md)

**Keep publication review enabled.** The second fresh run covered all 30 chapters and verified the locations of all 6,057 citation links. Only 44 of 54 overview findings and 15 of 26 whole answers passed strict support. A link can resolve to the right passage while the statement still changes its meaning.

## Changes under test

- Split independent assertions while keeping compound names, speakers and governing conditions together. Check each part against the cited evidence and retain one portable finding at the original offsets.
- Apply an explicit dollar scale to values in the same Markdown table row using decimal arithmetic. Preserve the original evidence. The model still has to map numbers to the right scenario and distinguish projections from observations.
- Check publication deadlines against their trigger, direction and exceptions. Look for authority limits or optional language on the relevant action. An unrelated mandatory action cannot make a proposal binding.
- Invalidate prior support decisions when the verification protocol changes. [ADR 152](../ADR/152-research-citation-bound-claims-verification.md) continues to govern evidence ownership and verification. No new ADR is needed because these changes refine the checks within that contract.

The local Claims, Claims Extraction, Research Workspace and political PDF evaluation suites finished with 2,867 passed and 32 skipped. Ruff passed. Bandit reported only low-severity test assertions and no production findings in the touched Python files.

## Two fresh runs

Both used OpenAI `gpt-6-luna`, separate local storage and fresh ingestion of the [same PDF](https://static.heritage.org/project2025/2025_MandateForLeadership_FULL.pdf) without prior job IDs, saved summaries or answer reuse. The file contained 4,721,064 bytes with SHA-256 `7f2e97507370bbadb109034ecda0085c5a2e5f3837cfb843da272c3a41523c4c`. The app mapped 922 pages and indexed 2,595 passages. The walkthrough exercised the local API, the production verification path and frontend export code. It did not repeat the VIP browser study.

| Measure | First run, v13 | Second run, v14 |
| --- | ---: | ---: |
| Chapters generated on first pass | 30/30 | 30/30 |
| Open checks resolved by selective retry | 333/333 | 39/39 |
| Terminal verdicts changed on retry | 0 | 0 |
| Overview findings supported | 27/34 | 44/54 |
| Whole answers passing strict checks | 11/26 | 15/26 |
| Answer verification errors | 4 | 0 |
| Historical cases matching provisional labels | 13/16 | 15/16 |

The first run exposed four rejections across two patterns. The verifier read a prohibition such as “no institution may require” as an option and carried a legal limit across a superscript footnote into a new sentence. Replaying those findings cleared all four flags after the fix. New generations differ in wording and finding count, so the two runs do not isolate the effect of a single change.

### Second run in detail

The initial job generated 110 portions, 30 chapters and an overview citing all 30 chapters. A selective retry submitted explicitly within this run resolved 2 errors and 37 expired checks. It returned 29 supported, 8 unsupported and 2 contradicted. All 3,870 previously terminal findings in the 141 reports were unchanged. The run took about 2 hours 56 minutes from summary submission through export validation.

| Output | Supported | Unsupported | Contradicted | Over evidence limit | Uncited | Links checked |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Portions | 1,970 | 412 | 45 | 11 | 0 | 3,817 |
| Chapters | 959 | 428 | 16 | 5 | 9 | 2,008 |
| Overview | 44 | 10 | 0 | 0 | 0 | 69 |
| Answers with reference pages | 48 | 9 | 1 | 0 | 0 | 80 |
| Answers with retrieved passages | 52 | 8 | 1 | 0 | 0 | 83 |

All citation locations and hashes checked out. Sixteen findings exceeded the evidence limit and nine lacked citations. Eleven answers still needed revision. Retrieval found all required pages for 10/13 text searches, 11/13 vector searches and 9/13 hybrid searches. R02 missed the intended FTC passage and supplied EPA and HUD excerpts. A correct description of what is missing from those excerpts can still leave the research question unanswered.

The draft research ZIP passed the export, reparse and integrity checks. It includes a byte-identical PDF, 30 offline chapters and all 141 summary reports. The evaluation runner stores Q&A separately. The public Markdown, HTML and JSON exports correctly returned HTTP 409 for the unaccepted artifact. Bun emitted a directory mismatch diagnostic after the successful parse. Independent ZIP and contents checks also passed.

## Review of errors

### Fixed controls

Use the [paired fixture](../../Helper_Scripts/Evals/configs/political_pdf_conditions_units.v1.json) with the evaluation guide's `source,verification_regressions` stages. Use fresh storage for a full walkthrough. For selective retries compare snapshots only within the run. The development labels and the earlier 16-case historical set still await human calibration.

| Controls | Approved negatives | Rejected provisional positives | Uncited correctly flagged |
| --- | ---: | ---: | ---: |
| December 13, common 80 | 1/38 | 6/41 | 1/1 |
| December 14 v14, common 80 | 1/38 | 5/41 | 1/1 |
| December 14 v14, including 18 development cases | 1/47 | 5/50 | 1/1 |

The prior advocacy case passed. The remaining false approval, `priority-negative`, changed a priority to commercialize weather technologies into a priority to establish partnerships. Among the five positive disagreements, `scope-package-repair` looks like a false rejection because the cited list names the procurement restrictions, investment prohibitions and app ban. The other four involve unclear attribution, a population shift, omitted steps or stronger wording about proof. The historical disagreement involved attributing an unpaid lunch break to CDC without a clear name in the cited text.

The first 12 new controls passed on v13. On v14 one of the first 18 labels overstated the scope from education employees to employees generally. The verifier correctly objected. After narrowing both statements of that pair to the cited population, a fresh run passed 18/18. Both versions of the results are retained in the local review packet.

### Generated statements

A second Luna pass without the original verdict screened all 119 answer findings, 54 overview findings and a sample of 60 chapter findings, one approval and one rejection per chapter. I examined the cited passages for 54 selected findings, including every rejected answer and overview finding, disputed approvals and 12 chapter disagreements. This is targeted agent review. Selection favored disagreements, so the counts cannot estimate population error rates.

| Reviewed | Likely false approvals | Likely false rejections | Ambiguous | Other reviewed decisions |
| --- | ---: | ---: | ---: | ---: |
| Answers (29) | 1 | 2 | 3 | 23 |
| Overview (13) | 0 | 2 | 3 | 8 |
| Chapters (12) | 0 | 2 | 3 | 7 |

- H03 on PDF page 486 appears to turn CDC's capacity to assess costs into a health-only restriction on a proposed successor agency.
- The two likely answer overrejections concern an absence scoped to the supplied excerpts (R02) and a general description of representation mechanisms (H06).
- The overview disagreements concern attribution in chapter 8 and the scope of an FCC proposal about moderation.
- One chapter describes rounded counts as estimates. Another lost the court name in chapter 27. By contrast, chapter 25's changed 60-day deadline was correctly rejected because it substituted publication for submission for publication.

### Final targeted check, v15

The chapter 27 review revealed a split at the abbreviation in *Seila Law LLC v. CFPB*. The parser now keeps `v.` and `vs.` within a case name. Comparing the splits on every v14 finding changed **1 of 4,028**. A fresh production Luna verification of that finding with its original evidence and byline returned supported. The expanded live fixture passed **20/20** with ten supported readings and ten rejected distortions. These were targeted checks after the second full run. The table, verdicts and export above still reflect v14. No third full generation was performed.
