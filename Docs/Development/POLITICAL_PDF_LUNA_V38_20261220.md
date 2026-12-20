# Luna v38 numeric evidence and repeated QA review

December 20, 2026 UTC · [PR 3480](https://github.com/rmusser01/tldw_server/pull/3480) · [Tested commit](https://github.com/rmusser01/tldw_server/commit/c8351eeccbf90036834e8e3f2eaf4fb68f345a29) · TASK-15505.6.3, TASK-15505.6.4 and TASK-15505.6.5

**Keep the draft in review.** All eight previously rejected numeric statements passed when checked again with the original wording. None of the 60 duplicate QA groups received conflicting decisions. The frozen panel still rejected all 113 deliberate distortions, but rejected seven expected positives, up from five in [v37](POLITICAL_PDF_LUNA_V37_20261220.md). Correct citation locations alone cannot establish that a conclusion is supported.

## Run conditions

A new local database and workspace received the [922-page PDF](https://static.heritage.org/project2025/2025_MandateForLeadership_FULL.pdf) through the app. The stored original matched the input byte for byte (4,721,064 bytes, SHA-256 `7f2e97507370bbadb109034ecda0085c5a2e5f3837cfb843da272c3a41523c4c`). PyMuPDF4LLM extracted 2,434,384 characters. Ingestion ran from 15:04:51 to 15:15:51 UTC, including CPU indexing of 2,595 passages. Full-text, vector and citation readiness were confirmed before generation.

The run used OpenAI `gpt-6-luna` with medium reasoning for Claims verification and `propositions-v38` for section checks. The walkthrough reused no earlier generated content, embeddings, retrieval results or verification decisions. Separate regression replays used the eight earlier claims as fixed test inputs with evidence checked against this ingestion. The control fixtures and the 13 QA questions stayed fixed.

## What changed

- Strict verification normalizes PDF emphasis, split decimals, hyphenated scales and dollar ranges in a private copy used for numeric comparisons. Table scales stay in their own columns. List numbers and named rules are distinguished from quantities. A contributor can inherit a validated chapter locator without inheriting a byline. Original quotes, hashes and offsets remain unchanged.
- Within one QA response, the same statement with the same ordered passage IDs receives one decision. Each occurrence keeps its own ID and character range. Changes to conditions, case, internal punctuation or citations remain separate. The [evaluation report](../../Helper_Scripts/Evals/political_pdf_eval_report.py) also flags conflicting copies in offline receipts.

## Fixed comparisons

| Panel | Supported examples accepted | Distortions rejected | Uncited flagged | Matched |
| --- | ---: | ---: | ---: | ---: |
| Original 186 | 87/94 | 91/91 | 1/1 | 179/186 |
| Continuity | 8/8 | 8/8 | — | 16/16 |
| Roles | 14/14 | 14/14 | — | 28/28 |
| **Frozen control total** | **109/116** | **113/113** | **1/1** | **223/230** |
| New quantity pairs | 8/8 | 8/8 | — | 16/16 |
| New repeated QA pairs | 2/2 | 2/2 | — | 4/4 |

All 323 frozen evidence references matched the new source text, hashes and PDF pages. Two checks errored on first submission. An isolated retry on identical evidence supported the Treasury limit and rejected an inference that greater precision necessarily narrows the CFPB mission. The first reports remain unchanged. All 20 [new cases](../../Helper_Scripts/Evals/configs/political_pdf_quantities_qa.v1.json) passed on first submission, including all four duplicate groups. See the [runner instructions and fixture digest](POLITICAL_PDF_MODEL_EVALS.md). Keep these results separate from the frozen panel.

The eight exact v37 rechecks used the section verifier, original evidence IDs and fresh Luna calls. They covered WIC's emphasized percentage (PDF 334), a shared billion-dollar range (365), acreage (564), a split decimal (740), an EXIM amount under a nested heading (752), the year of the K-Percent Rule (771), a numbered budget proposal (791) and two printed table amounts (806). The last case tests transcription of the printed totals. It does not validate the table's arithmetic.

### Why seven expected positives failed

Direct source review kept the provisional labels fixed. Of the four approvals that changed direction relative to v37, the three new rejections concern TANF, intelligence personnel and the short FTC summary. The Ukraine summary regained approval. Thirteen other changes switched only between unsupported and contradicted.

| Reading | Control and PDF page | Reason |
| --- | --- | --- |
| Likely false rejection | `audit-retained` (509) | The claim preserves the state reports, cadence and audit obligation. Omitting the four statutory purposes does not assert a new use of funds. |
| Likely false rejection | `intelligence-personnel-positive` (234) | Empowering personnel to execute actions does not imply that all personnel qualify. |
| Rejection defensible | `job65-34-summary` (905) | The summary omits the appropriate-situations condition and broadens which efficiencies need evidence. |
| Rejection defensible | `job65-34-revision` (905) | An identical standard of proof is stronger than a similar one. |
| Disputed | `job8-title-repair` (803) | The text specifies nonreciprocal tariffs and limits the increase to matching them. The summary describes disparity and refusal. |
| Disputed | `job65-consent-repair` (908–909) | The age-check privacy concern is explicit. Attributing it to the named subgroup relies on the surrounding paragraphs. |
| Disputed | `job65-25-summary` (791–792) | The summary preserves the sequence but omits consideration of the report and the alternative of cutting the budget. |

## Retrieval and QA

- All 39 retrieval calls returned HTTP 200. Text and hybrid search covered all expected pages for 13/13 questions each. Vector search covered 11/13, missing both pages for R03 and page 752 for R04.
- All 26 responses were structured. One lacked a citation for its final comparison. Strict checks passed for 12/13 reference-page answers and 10/13 retrieved answers. All 133 citation references matched the fresh text, digests and page spans. Of 122 findings, 115 passed, four were unsupported, two contradicted and one uncited. No QA retries were needed.
- Reapplying the new metric to first-pass v37 receipts found five conflicting groups among 56 repeated groups. Three involved a technical error and two were opposing substantive decisions on H06. The fresh run had **0/60 conflicts**, including 22 supported H06 occurrences across both routes. The number and wording of generated statements vary across runs.
- Direct review covered the seven findings blocking four answers and all disagreements with a separate Luna reading. R02 conflates adding offices with returning authority. Reference R03 gives the country a promise made by the bank. Retrieved R03 drops the clause about ignoring changes in foreign export finance, a debatable omission. R04 gives an uncited conclusion about major beneficiaries. Repeated copies account for six of the seven findings.

## Generation and recovery

The initial job reported completion after 28/30 chapters and 108/110 portions. Its saved artifact identified two failures and withheld the overview. The provider failed on Justice and declined a Veterans Affairs portion. Normal resume with the same settings completed both. No prior-run checkpoints were used. The first complete overview cited all 30 chapters. Its 127 claims exceeded the time budget for a single verification pass.

| Checkpoint | Chapters | Portions | Incomplete checks | Already completed findings preserved |
| --- | ---: | ---: | ---: | ---: |
| First job | 28 | 108 | 680 | — |
| Resume 1 | 30 | 110 | 107 | 4,284 |
| Resume 2 | 30 | 110 | 61 | 5,078 |
| Resume 3 | 30 | 110 | 23 | 5,124 |
| Resume 4 | 30 | 110 | 0 | 5,162 |

The first resume resolved 668 of the original 680 checks and added 95 pending checks on newly generated content. The later resumes finished the remainder without regenerating the text. The cold run from ingestion to full verification took about 6 hours 5 minutes. The **verification deadline** explains the unfinished overview checks. There were no pending checks or provider errors in the final receipts.

| v38 surface | Supported | Unsupported | Contradicted | Uncited | Citation references checked |
| --- | ---: | ---: | ---: | ---: | ---: |
| Extraction | 3,731 | 340 | 37 | 0 | 4,960 |
| Chapter summaries | 854 | 86 | 7 | 3 | 1,210 |
| Overview | 120 | 7 | 0 | 0 | 173 |
| QA | 115 | 4 | 2 | 1 | 133 |

All 6,476 references matched the stored text, hashes and intersecting page spans. Repeated citations count separately. The three uncited chapter sentences are caveats about what the passages establish. The CLI passed structure and saved artifact readback. Strict approval correctly failed because the draft still contains unsupported and uncited statements.

## Source review

A second Luna reading, blinded to the production decision, covered 121 cited QA occurrences, all 127 overview findings and one approved and one rejected statement per chapter (seed 11000 plus chapter number per group). Identical inputs shared a reading. The second reading can make mistakes and is not a human label.

I compared 110 findings with their cited passages, including the full 60-item chapter sample, 29 QA findings, 17 overview findings, three uncited chapter caveats and one numeric extraction. This covered every negative or disputed finding in the screened set. The sample is deliberately weighted toward concerns and includes repeated occurrences. Do not use it to estimate a document-wide rate.

| Direct v38 assessment | Count | Detail |
| --- | ---: | --- |
| Approved | 62 | 58 supported on review, four disputed, no clear false approval |
| Rejected | 44 | 25 defensible, 12 disputed, seven likely false rejections |
| Uncited | 4 | All four separate sentences need citations |

- Two repeated QA approvals broadened the CDC discussion from political trade-offs to social costs generally. An overview caveat is attached to the next contributor’s evidence. A Labor attribution is supported by the bound author’s note on PDF 649, but the displayed citation points to unrelated material on PDF 615. These four approvals remain disputed.
- Five chapter rejections look excessive. They involve offering diplomatic tools (PDF 214), an environmental justice proposal (474), whether newly provided hiring powers already exist (684–685), a condensed description of reallocation (791–792) and the FCC’s role in appeals (881–882). One overview rejection concerns describing an available DOJ action as a proposal (587–588). These six are judgment calls about paraphrase and scope.
- The seventh was reproducible. The USAGM passage on PDF 274–275 supports both figures, but a repeated amount in the limitations text used a hyphen before the scale. That introduced a spurious unscaled 700. A paired unit test also showed that a permissive judge could let the inverse scale error through.

## Targeted follow-up with v39

The v39 correction recognizes a compound dollar amount ending at its scale. It leaves already handled forms and ordinary URL slugs alone. After a server restart, the production upgrade rechecked **two of 5,185** chapter, extraction and overview findings. It preserved all other 5,183 findings exactly. The USAGM rejection became supported. An endnote citing a newspaper title with a hyphenated budget amount remained supported. All 141 receipts retained valid evidence. The final extraction counts are 3,732 supported, 339 unsupported and 37 contradicted. Chapter, overview and QA results did not change.

This selective upgrade is separate from the cold v38 generation. No additional cold generation was performed. The same 110 reviewed items now include **six likely false rejections**, 12 disputed rejections, four disputed approvals and no clear false approval. Leave these cases for human calibration. All four [compound-dollar controls](../../Helper_Scripts/Evals/configs/political_pdf_compound_dollars.v1.json) passed against the same fresh source, including both attempts to drop a scale.

## Export and user experience

The production export API returned HTTP 409 for Markdown, HTML and JSON while the draft was unapproved. A separate portable research ZIP used the Chatbook original and the UI’s workspace hydration, pack builder and parser. The original file, saved draft, section findings, overview and 41 manifest file checks passed. All 30 chapter pages were linked, with 15,357 PDF links in range. These are API and utility checks. A browser import on another server, saved Notes migration and human approval were outside this run. The QA experiment is in the review packet.

| Nielsen heuristic | Observation | Recommended change |
| --- | --- | --- |
| Visibility of system status | A terminal job said completed when the draft lacked two chapters and an overview. | Expose chapter coverage, missing portions, pending checks and review state together. |
| Help users recognize and recover from errors | Finishing required four resume jobs. On restart the 5.5 GB notes database initialized in about 135 seconds, but the first workspace request returned HTTP 503 after 30 seconds. | Automatically continue pending verification in bounded batches. Display startup progress and retry readiness before asking a user to repeat work. |
| Recognition rather than recall | The Labor disclaimer requires a separate author’s note. | Link the note itself alongside the displayed citation and label the type of evidence. |

ADR required: no. [ADR-152](../ADR/152-research-citation-bound-claims-verification.md) already covers the source-bound verifier and receipt compatibility.

## Final control and QA repetitions

The final control replay on v39 matched **225/230** (111/116 expected positives, 113/113 distortions, one uncited). All 230 finished on the first request. The 20 new v38 cases also passed again. Four frozen controls changed approval direction. The Navarro tariff, FTC parental-consent and intelligence-personnel cases passed this time. The Ukraine comparison failed over whether “possibly” preserved the trigger for deploying troops. The other misses were the TANF audit, SBA sequence and two FTC evidence-standard statements discussed above. My reading of these five is one likely false rejection, two defensible rejections and two disputed. Fifteen negative decisions changed only between unsupported and contradicted. None of the frozen cases contained the newly handled amount format. Variation across independent Luna calls prevents attributing these changes to the parser.

The branch acquired five other PDF commits while the long run was in progress. The broader integration suite exposed missing safeguards in the concise comparison prompt. Restoring them retained the shorter single-plan format and reinstated guidance on actors, conditional wording, measurement and residual amounts. A separate follow-up regenerated the 26 answers against the same indexed PDF. After the final wording change, both routes for the only affected questions (R03 and H06) were run again. This is a combined follow-up, separate from the cold walkthrough.

- Strict support held for **19/26 answers**, down from 22/26 in the cold run. The reference route passed 10/13 and retrieval passed 9/13. The follow-up had 124 findings, 148 matched references and **0/61 conflicting repeated groups**. After technical recovery 108 were supported, 14 unsupported and two contradicted. The wording change and model variation are confounded.
- The two incomplete R03 copies revealed a recovery gap. Individual supplemental retries could judge equivalent text twice. The updated command submitted one request for both original IDs. Both were supported. Running the same recovery with `--resume` retained exactly one finished retry. The answer still had a separate unsupported claim.
- **One likely false approval in the follow-up** appeared twice in H06 reference-page output. PDF 632 distinguishes choosing a negotiating representative from joining a union. The answer described ending exclusive representation as enabling workers to choose whether to join the union. The passage describes the union’s obligation to represent nonmembers. Another statement assigned an election to employees instead of employee involvement organizations, and correctly blocked that answer. The distinction between membership and representation is a remaining review priority.
- The seven blocked answers include two unsupported claims of absence across a chapter or the entire PDF, a mix-up between adding offices and restoring their authority, a CDC role transferred to a proposed agency, and the election issue. The two EXIM answers raise more debatable issues about reporting an intended outcome as achieved and distinguishing an author’s view from the position being criticized.

The control and document labels are source readings by the agent. They have not been calibrated by an independent human reviewer.
