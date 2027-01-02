# Political PDF walkthrough with contributor headings

December 12–13, 2026 · [Draft PR 3480](https://github.com/rmusser01/tldw_server/pull/3480) · TASK-15505.6 and TASK-15505.27

**Decision — keep the review requirement.** All 30 chapters were recoverable. Only 12 of 26 answers passed every strict check on the first attempt. A source heading helps the model distinguish contributors but cannot force it to attribute a proposal correctly. The same model also disagreed with itself when reviewing the same evidence.

## What ran

The input was the [full Mandate PDF](https://static.heritage.org/project2025/2025_MandateForLeadership_FULL.pdf), 4,721,064 bytes and 922 pages, SHA-256 `7f2e97507370bbadb109034ecda0085c5a2e5f3837cfb843da272c3a41523c4c`. Retained input bytes and local MiniLM weights were used with empty application, job and vector stores. No generated text or judgments were carried over from a previous run. The generation server ran revision `87e05bcd69` with OpenAI `gpt-6-luna`. Integration with dev continued while that server ran. Browser restore used the integrated workspace. The live model results do not certify another full generation on the later merge commits.

The [model runner](POLITICAL_PDF_MODEL_EVALS.md) exercised the application APIs. The browser portion tested restore, reload, inspection and review download. An initial ingestion attempt stored vectors but stalled at job finalization. TASK-15505.27 fixed propagation of the lease flag and ingestion restarted with fresh stores. The upload job completed in 123 seconds. The document had 2,434,384 extracted characters and 2,595 vectors with 384 dimensions. Indexing changed navigation from v1 to v2. I cancelled an early summary started during indexing and launched a clean generation against v2.

The first full job finished 110 portions but only 29 chapters. Chapter 10 cited an unknown evidence ID. The job reported completion while the artifact reported failure. Its partial overview had 28 of 32 findings supported. One resume using this run's checkpoints recovered Agriculture, retried incomplete verification and rebuilt the overview. Final coverage was 30/30 chapters in about 2 hours 11 minutes from the post-index start, including recovery. The first partial overview is excluded from final counts.

## Mechanical integrity and semantic support

All 141 saved reports were valid. The final overview cited 30/30 chapters. All 5,253 references, including repeats, matched stored source hashes and page spans. These checks are relative to the extraction. They do not establish semantic accuracy or verify the PDF's political claims against the outside world.

| Final summaries and first Q&A attempts | Supported | Unsupported | Contradicted | Uncited | Over limit | Error |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Portions | 923 | 273 | 29 | 0 | 10 | 1 |
| Chapters | 363 | 193 | 16 | 10 | 7 | 1 |
| Overview | 24 | 6 | 0 | 0 | 0 | 0 |
| Reference pages | 39 | 6 | 0 | 0 | 0 | 1 |
| Retrieved | 37 | 12 | 2 | 0 | 0 | 3 |

The summary runner passed structural checks and returned a failing strict result. The incomplete coverage includes 17 size-limit cases, one invalid judge response and one provider error. [The previous full run](POLITICAL_PDF_LUNA_CPU_20261212.md) had 41 over-limit findings and 20/31 supported overview findings. Generated texts differ. A controlled replay of the unchanged R02 and R05 answers produced verdicts for all three previously unchecked findings. Raw evidence is still capped at 16,000 characters. The combined allowance for text and attribution context is 32,000. Two of the remaining 17 already exceed the raw limit. Prefer splitting compound assertions and deduplicating repeated heading text over clipping source material.

All 26 Q&A responses parsed. Eight of 13 reference-page answers and four of 13 retrieved answers passed every check, down from nine and five in the previous Q&A run. Expected-page coverage across 13 queries was 10 for text, 11 for vector and nine for hybrid search. Four first-pass Q&A checks failed technically. Rechecking their three unchanged answers returned support on all three, including two other verdicts that flipped. The first attempts remain the comparison baseline.

## Error review

A second Luna pass saw excerpts and available headings without the first verdict. It covered all 100 answer findings, 30 overview findings and 60 chapter findings sampled with one positive and one negative per chapter. I reviewed the disagreements, all six overview flags, all 20 negative Q&A findings and selected positives. This is agent review with correlated model errors and a deliberately enriched sample. These counts are unsuitable for estimating population error rates.

- **Answers.** Of 20 negatives, 13 need revision, four are ambiguous and three look like false rejections. Two missed a verified Roger Severino byline in chapter 14. One conflated general conservative HUD reforms with a competing position on regional authority. Of 17 inspected approvals, 14 looked supported, two were ambiguous and one likely broadened a priority from commercializing weather technology to prioritizing partnerships. A parallel statement with the same issue was rejected. The other 59 approvals were not manually adjudicated.
- **Attribution.** R04 supplied the heading identifying Kent Lassman for P3 and Veronique de Rugy for P4. The generator still assigned P3's argument to de Rugy twice. The production verifier caught both. The second model pass missed both. Require contributor-specific answer drafting and a separate check for speaker conflicts before combining passages.
- **Overview.** All six flags merit edits. They concern a management prerequisite, the conditions on resource development, a policy inferred from an order title, limits on regulatory changes, endorsement inferred from a bill description and the speaker of a privacy warning. Of four disputed approvals, three retained the proposal's meaning and one blurred consultation versus joint responsibility. No confirmed false approval in this subset is insufficient to clear the overview.
- **Chapters.** Among 26 disagreements, 15 rejections were justified, one appeared to miss Brendan Carr's heading, five approvals looked supported and five were ambiguous. Examples needing revision included extending a rule beyond new contracts and applying a merger condition to unrelated recommendations.

## Repeatable controls

| Frozen set | Approvals on negatives | Rejections on positives | Additional observation |
| --- | ---: | ---: | --- |
| Prior development controls | 1/23 | 5/26 | One additional uncited case correctly detected |
| Scope and qualification controls | 0/11 | 0/11 | All 22 matched |
| Historical CDC and Utah cases | 0/9 | 2/7 | 13/16 exact labels, including one negative subtype disagreement |

The false approval dropped “bilateral” from aid. The positive disagreements included changing “similar” to “same,” losing a reporting condition and broadening a subsidy comparison. Some provisional positives may themselves need edits. The historical positive misses concerned attribution missing from the excerpts. Keep labels frozen for comparison and seek independent human adjudication before using them as a release gate.

## Portability and usability

The draft pack passed 41 file checks and contained 30 offline chapter pages and the original PDF. It was assembled through the app's pack builder from the live artifact and Chatbook. This fixture had no saved Notes or chat session. CLI answers are separate review evidence. On a second empty server I imported the pack in a clean browser, reloaded, opened the imported summary, confirmed the same 24/30 overview verdicts, downloaded a draft with saved review and retrieved the byte-identical PDF. The draft retained all 30 overview statements. The publication API returned 409 for Markdown, HTML and JSON until reviewer acceptance. No reviewer acceptance was fabricated.

| Priority | Nielsen usability heuristic | Observation and next change |
| --- | --- | --- |
| High | Visibility of system status | The summary could start before indexing invalidated its navigation. Keep navigation stable across index-only changes, or explain when to wait and refresh the selection. |
| High | Error recovery | The job said completed despite a failed chapter. Show “29 of 30 complete” and give one recovery action with a clear explanation of retained work. |
| High | Error prevention | Verified bylines were visible to generation but misattribution persisted. Keep attribution flags beside the relevant sentence and show each contributor's heading. |
| Medium | Recognition rather than recall | The imported summary was titled “Imported output.” Preserve the document title and output type in the list. |
| Medium | Match to the user's language | A fresh browser showed a legacy migration notice. Distinguish routine local state from a recovery problem. |

ADR assessment — no new decision. The changes follow proposed [ADR-152](../ADR/152-research-citation-bound-claims-verification.md) and preserve independent resolution of owned, versioned passages. The integrated workspace uses ADR-145 controls and the API contract follows ADR-069.
