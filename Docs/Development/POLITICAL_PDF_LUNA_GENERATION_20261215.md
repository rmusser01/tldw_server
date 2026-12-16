# Luna walkthrough and citation audit, December 15, 2026

[PR #3480](https://github.com/rmusser01/tldw_server/pull/3480) · TASK-15505.6 · [Evaluation guide](POLITICAL_PDF_MODEL_EVALS.md) · [Previous run](POLITICAL_PDF_LUNA_SEMANTIC_SCOPE_20261214.md)

**Keep review before publication.** The recovered report covers 30 chapters, and the portable reader opens all 30. More chapter and overview claims passed strict verification. Ten complete answers still had at least one problem after retry. A source check also found a likely timing overstatement that both the fixed negative controls and the headline support rate would miss.

## What the run measured

The local app ingested [the original PDF](https://static.heritage.org/project2025/2025_MandateForLeadership_FULL.pdf) with a new database, workspace, index and OpenAI `gpt-6-luna` outputs. The 4,721,064 bytes matched SHA-256 `7f2e97507370bbadb109034ecda0085c5a2e5f3837cfb843da272c3a41523c4c`. Extraction produced 922 pages and 2,434,384 characters. Indexing created 2,595 embeddings. No previous walkthrough outputs seeded this run.

The chapter writer now receives the actual cited passages alongside its selected notes. It keeps linked passages and contributor limits together, compresses repeated footnote metadata and can make one bounded additional edit when necessary. It favors substantive recommendations over bibliographic lists. [ADR 152](../ADR/152-research-citation-bound-claims-verification.md) still governs citation ownership, strict checking and acceptance. These changes require no new ADR.

| Measurement | December 14 | December 15 |
| --- | ---: | ---: |
| Chapter claims supported | 1,082/1,613 (67.1%) | 953/1,095 (87.0%) |
| Overview claims supported | 30/44 (68.2%) | 37/47 (78.7%) |
| Chapters cited in the overview | 30/30 | 30/30 |
| Portions cited by chapter briefs | 104/110 | 95/110 |
| Expected pages found by text and hybrid, each | 13/13 | 13/13 |
| Expected pages found by vector only | 11/13 | 11/13 |
| Whole answers supported after incomplete checks | 16/26 | 16/26 |
| Distorted controls approved | 0/54 | 0/61 |
| Provisional positive controls rejected | 5/57 | 6/64 |
| Historical held-out labels matched exactly | 15/16 | 13/16 |

These are different generated statements. The briefs had fewer whitespace-separated words including citations (36,464 vs 38,117), fewer claims and 129 fewer supported claims in absolute terms. All 15 portions omitted from chapter citations were final portions. Most were reference lists, but some included substantive material such as the Treasury survey note and the closing book text. Neither citation frequency nor support rate establishes completeness. The 39 retrieval tests used the same questions and cutoff. Vector search still missed EXIM evidence on R03 and R04.

## Recovery and review

An early submission raced indexing. The media version changed and the initial work was set aside. A fresh submission on the stable version began at 12:38 Pacific. Its job ended with only two finished chapters, four failed portions and 24 unread chapters. A local read also returned a 503. Reattaching and resuming reached 110 portions and 23 chapters. Seven edits exceeded the synthesis budget (4, 7, 8, 10, 13, 14 and 26). Some edits spent over half of 24,000 characters on footnote context.

The first recovery preserved 456 terminal decisions. After the completed worker run, the updated server resumed the same source and artifact with compact footnote context. This preserved 4,019 terminal decisions, resolved 38 incomplete checks and added the seven missing chapters and overview by about 17:22. This was a fresh start followed by checkpoint recovery across builds, not an uninterrupted final-build benchmark. No decisions below were overwritten by the later diagnostic probes.

| Layer | Supported | Unsupported | Contradicted | Uncited | Limit or error | Citation links |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Extracted points | 2,812 | 388 | 31 | 0 | 16 | 4,484 |
| Chapter briefs | 953 | 128 | 6 | 8 | 0 | 1,438 |
| Overview | 37 | 9 | 1 | 0 | 0 | 69 |
| Reference-page answers | 44 | 5 | 1 | 0 | 8 | 75 |
| Retrieved answers | 46 | 7 | 0 | 0 | 3 | 85 |

All 6,151 citation links matched their evidence hashes and page bounds. This checks traceability. The semantic findings above remain separate. The 16 extraction checks exceeded the cited-evidence limit. The evaluation runner passed the structural summary checks and failed strict support as intended.

Initially 7/13 reference-page and 5/13 retrieved answers passed in full. Only the 11 technical QA errors were retried with matched text and evidence receipts. Nine came back supported and two contradicted, giving 9/13 and 7/13 respectively. The latter two rejections are defensible. R02 overlooked supplied heading context and H03 transferred an assessment to a proposed successor. This retry analysis is separate from the saved first pass.

## Source review

A second Luna pass screened 114 QA claims, 47 overview claims and a seeded sample of 60 chapter claims, one approval and one rejection per chapter. It saw the source evidence without the original verdicts. I compared the original rejections and disputed approvals in that set against the cited text, plus nine additional approvals. The resulting 79 decisions are agent judgments, with human calibration pending. The targeted sample overrepresents disputes and cannot estimate population error rates.

| Original verdicts selected | Approvals defensible | Rejections defensible | Likely false approvals | Likely false rejections | Ambiguous |
| --- | ---: | ---: | ---: | ---: | ---: |
| QA (27) | 14 | 8 | 0 | 2 | 3 |
| Overview (17) | 5 | 7 | 1 | 2 | 2 |
| Chapters (35) | 4 | 21 | 0 | 3 | 7 |

- The Media Agencies overview turned approval for **a** President ending the funding arrangement into a recommendation about **the next** President. The timing is absent from the cited excerpt. Other flags were appropriate, including an attribution to the State Department for a Media Agencies passage, a changed priority direction and an omitted restriction on appeals.
- Likely false rejections included two H06 descriptions of worker choice, ICE detention capacity and the intelligence personnel paraphrase. In chapters, the review missed preceding enforcement context, continuity of a quoted EXIM account and a joint SEC/CFTC reporting duty. A separate USDA/HHS finding also split the actors incorrectly but has other scope questions.
- Of 126 fixed cases, the first pass rejected 57 distorted claims, approved 56 positive cases, rejected six positives, flagged one uncited case and returned six errors. Only those six errors were rerun. All 61 negatives were then rejected and 58/64 provisional positives approved. All 14 new [generation cases](../../Helper_Scripts/Evals/configs/political_pdf_generation_fidelity.v1.json) passed on first attempt. Two positive disagreements look like over-rejection (Lassman's explanation and Hazelton's pronoun). One tariff condition is ambiguous. Three provisional positives merit another look for omitted SBA conditions or a change from similar to identical proof standards.
- On the 16 historical cases, binary approval matched 14/16, with zero false approvals against provisional labels. The two positive misses rely on context outside the cited excerpts (a lunch requirement and a policy-history heading). One additional rejection differed in severity on the supervisor's role. These previously exercised cases are useful regressions and no longer an untouched test set.

## Follow-up on joint agency names

I compared the old and new sentence splits across all 4,503 original findings. Three changed. Two initial requests hit database initialization timeouts on the busy local machine. Once the server was ready I submitted those unfinished requests again. All rechecks used matching source, heading and evidence receipts.

| Finding | Original decision | Targeted Luna check |
| --- | --- | --- |
| Chapter 10, claim 20 | Unsupported | Still unsupported. Both USDA and HHS are present now, but the nutrition focus is attached to the process instead of the guidelines. |
| Chapter 27, claim 19 | Unsupported | Supported. The SEC and CFTC stayed together and all three actions passed. Replacing the CFTC with the FTC produced a contradiction. |
| Chapter 28, claim 22 | Supported | Both the new Administration's and the FCC's actions passed separately. |

The two [joint actor controls](../../Helper_Scripts/Evals/configs/political_pdf_joint_actors.v1.json) passed before and after the fix. The old judge happened to accept a fragmented positive in the shorter fixture. The new deterministic tests check the exact boundaries, and the longer real example shows the change in decision. These probes are separate from the 126 controls above.

## Export and usability

The app correctly returned HTTP 409 for unaccepted Markdown, HTML and JSON publication requests. The local review pack included the original PDF, the report, its verification data and a nested Chatbook. The initial ZIP passed integrity checks but exposed zero chapters. One saved explanation quoted a truncated citation from chapter 21. The exporter now distinguishes an exact saved explanation from authored citations. Stale or edited explanations and genuinely invalid citations still block the offline report.

The strengthened pack check failed the original archive, then passed the rebuilt one. It verified all 41 entries, the original PDF and links to 30 nonempty chapter pages. Reopening the ZIP confirmed identical report text and section data, a clean CRC check and 14,432 PDF page links in range. This run exercised the local API and production pack builder. It did not repeat browser usability, cross-server restore or a notes migration.

| Nielsen heuristic | Observed impact | Status |
| --- | --- | --- |
| Visibility of system status | A finished job can still have unread chapters. | Show artifact coverage and incomplete counts before indicating success. Recovery was needed here. |
| Error prevention | Starting while the source version changed wasted work. | The clean run waited for stable indexing. A product guard is still warranted. |
| Recognition and recovery | A short verifier excerpt could hide every offline chapter. | Fixed and regression-tested with an actual reopened package. |
| Match with the real world | An incomplete agency name led to an unhelpful revision request. | Recheck the full joint subject and retain the original finding for audit. |

## Verification

Local runs included 1,400 backend passes with one skip, 343 section tests, 119 embedding and structure tests, 254 evaluation tests, 296 Claims and workspace tests, 1,017 chat tests, 658 UI tests and 129 export-related tests. These suites overlap. A separate document run passed 14 with eight PostgreSQL-dependent skips. The branch also passed API drift and strict TypeScript checks. Bandit reported test assertions only in the latest touched scope. The remaining calibration decision requires a human reviewer.

After the chat-hook merge, two runs each exceeded the five-second default on a different test under high local load. Each of those tests passed with the default on the other run. All 577 affected tests passed together with a 30-second local timeout. No repository timeout changed. The merged hook passed ESLint with zero warnings.
