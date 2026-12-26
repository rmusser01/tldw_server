# Luna walkthrough and Claims retry stability

December 13, 2026 · [Draft PR 3480](https://github.com/rmusser01/tldw_server/pull/3480) · TASK-15505.6

**Retries preserved the original decisions. Keep human review before publication.** Rechecking a partial report in the [previous run](POLITICAL_PDF_LUNA_RECOVERY_20261213.md) reversed 56 decisions. Here, 99 interrupted checks finished through chapter recovery and one more finished on the final overview retry. No prior decision changed on matching inputs. A fixed negative was still approved, and a targeted review found two likely false approvals in the overview.

## Setup and recovery

I uploaded the [same PDF](https://static.heritage.org/project2025/2025_MandateForLeadership_FULL.pdf) to a fresh local server data directory. The downloaded copy matched all 4,721,064 bytes, SHA-256 `7f2e97507370bbadb109034ecda0085c5a2e5f3837cfb843da272c3a41523c4c`. The app mapped 922 pages, indexed 2,595 passages and selected 30 chapters. The first job used OpenAI `gpt-6-luna` without previous job IDs, artifact IDs or generated output. The subsequent retries intentionally used only this run's checkpoints. These were local API and export library checks, without a new browser usability study.

| Job | Saved result | What happened |
| --- | --- | --- |
| 3 | Failed artifact | 109/110 portions. Chapter 7 portion 3 lacked structured evidence. The job marked itself completed despite the failed artifact. |
| 4 | Failed artifact | Recovered the missing portion and chapter. The new overview attempt omitted seven chapters. The retained 29-chapter overview was stale and excluded from the final score. |
| 5 | Complete artifact | The regenerated overview cited 30/30 chapters. One overview finding had a technical error. |
| 6 | Complete artifact | Only that open finding received a new decision. It passed. |

I submitted each retry explicitly. From the first summary submission to the final result took about 3 hours 15 minutes on this machine. Automatic end-to-end recovery and background progress messaging still need work.

## Reproducible stability checks

Use [the offline comparison command](POLITICAL_PDF_MODEL_EVALS.md#check-retry-stability-offline) on saved job snapshots. Save the original response before resuming the artifact. The unit tests also count provider calls, since comparing identical findings alone cannot prove an absence of calls.

| Comparison | Reports compared | Unchanged terminal findings | Incomplete checks repaired | Changed terminal findings |
| --- | ---: | ---: | ---: | ---: |
| Job 3 to 5 with `--prior-sections-only` | 138 | 3,835 | 99 | 0 |
| Job 5 to 6 with default strict comparison | 141 | 4,035 | 1 | 0 |

The first comparison excludes chapter 7's new portion, its new chapter summary and the regenerated overview. Of 99 repaired checks, 75 were supported, 22 unsupported and two contradicted. The default comparison requires two complete artifacts. It rejected jobs 3 and 4. The two rows overlap and must not be added together.

The worker keeps completed decisions and reasons, uncited findings and fixed input limits. For a partial report it validates the text, parsed units, evidence identity, limits, provider, model and support protocol before scheduling gaps. The unchanged verifier still uses `propositions-v12`. Stateless Q&A has no server-owned resume checkpoint. Its six technical failures below remain unverified.

## Final citation review

| Output | Supported | Unsupported | Contradicted | Evidence limit | Uncited | Technical error | Citation links |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Extracted portions | 1,913 | 438 | 37 | 12 | 0 | 0 | 3,825 |
| Chapters | 1,024 | 535 | 13 | 8 | 17 | 0 | 2,150 |
| Overview | 31 | 8 | 0 | 0 | 0 | 0 | 62 |
| Answers with reference pages | 49 | 6 | 0 | 0 | 0 | 3 | 78 |
| Answers with retrieved passages | 48 | 8 | 0 | 0 | 0 | 3 | 74 |

All 6,189 citation links matched saved passage hashes and page intersections. All 141 summary reports were present. The summary passed structural checks and failed strict support. Twenty findings exceed the evidence budget and 17 lack citations. Retrying unchanged inputs cannot repair them.

Of 26 answers, 15 passed all support checks, nine needed revision and two were unverified. Input moderation failures coincided with the six failed Q&A findings. The reference pages were all retrieved in 10/13 text searches, 11/13 vector searches and 9/13 hybrid searches. In R02, the retrieved answer accurately described EPA material but missed the question about FTC regional offices. A supported answer can still be irrelevant.

## Error review

The fixed controls produced one false approval among 38 negatives, six rejections among 41 provisional positives and one correctly uncited example. The approved negative (`scope-advocacy-error`) turned an option and a critique of a process into advocacy for both measures. Of the rejected positives, the trade package clearly lists the disputed restrictions and bans. Other labels need review, including a mismatched pronoun and changing a similar proof standard to an identical one. The separate historical split matched 15/16 provisional labels. The mismatch involved attributing an unlabeled lunch policy to CDC.

A second Luna pass without the initial verdict reviewed all 117 answer findings, 39 overview findings and one approval and one negative from each chapter. I checked the cited passages for all 14 answer and eight overview rejections, the 17 disputed or uncertain approvals in those outputs, and 18 chapter disagreements. These 57 targeted reviews are agent judgments. They cannot estimate the error rate for the full document.

* **Two likely false approvals** in the overview moved a 60-day deadline from submission to publication (PDF page 785) and promoted a possible FCC requirement to a firm proposal (pages 881–882).
* **Four likely false rejections** involved splitting the Office of Management and Budget at “and”, the EPA authorization condition, two trade estimates sharing a table unit, and attribution of the EXIM report's account of export credit agencies.
* The other targeted reviews included six ambiguous cases. Keep these out of calibration labels until reviewed by a person.

The draft research pack passed integrity checks, retained the original PDF, matched the saved report and contained 30 offline chapter pages. Publication exports returned HTTP 409 for the unaccepted draft. The CLI answers were reviewed separately and are not saved Notes or chats in the pack.

ADR assessment — [ADR 152](../ADR/152-research-citation-bound-claims-verification.md) governs evidence ownership and verification. Reusing server-owned decisions for identical inputs keeps that boundary intact. No new ADR is needed.
