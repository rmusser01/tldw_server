# First-attempt PDF QA regression analysis

## Why Luna went from 12 usable answers to 9

I compared the [12/15 trial](https://github.com/rmusser01/tldw_server/pull/3480#issuecomment-7818316077) with the [9/15 trial](MANDATE_15_SCORECARD.md) on the same 15 questions. All 15 application generation request bodies matched, including the question, ordered passage text, headings, prompt, model ID and generation settings. All reference pages were found on both runs. Fourteen of the 15 answer drafts differed. H04 was unchanged. This isolates variation after construction of the generation request. We cannot distinguish provider-side changes from sampling or estimate the size of either effect from two runs.

| Case | Change | What changed in the answer |
|---|---|---|
| R02 | Loss | The earlier answer named adding offices. The later answer used a pronoun that attached a judgment to restoring authority instead. |
| H02 | Loss | A gratuitous second sentence moved the sole citation away from the material transfer claim. Both recipients were still correct. |
| H05 | Loss | The answer named the author but dropped the legislature responsible for the first of two actions. |
| X01 | Loss | A shared verb made enforcement apply to both objects. The source assigned enforcement to only one. |
| R03 | Gain | The second answer compared business volumes without adding a nearby financing metric. |

R04 and S01 failed in both trials. In the 9/15 trial the former generalized one branch of an alternative and the latter moved a boundary from a subgroup to its parent. The shared prompt already warned about several of these errors but mixed question answering with chapter extraction and placed the summary before its supporting claims. The verifier checked support and could approve a true but incomplete answer. Five decisions changed across the two runs, all on changed drafts. That is insufficient evidence to attribute the regression to verifier drift. The grades are assistant judgments. Ambiguity about a pronoun or the required level of detail can also affect scores.

## Changes and checks

Focused QA now asks for evidence first, then a concise summary. It keeps chapter inventory instructions out of QA. The shared RAG and QA instructions bind each action to its actor and object and repeat citations for separate sentences. Free-text RAG does not request a structured evidence array. The runner uses the same structured instructions as the focused prompt builder. It does not fix or replace returned prose.

Source cues identify passages where a paraphrase might change the meaning. The same cues trigger a second independent Claims reading and a deciding reading on an approval split. They cannot confer or deny support themselves. This can cost additional verifier calls. Older receipts for affected passages require rechecking. An unsupported claim, a missing requested fact and a misplaced citation remain separate review questions.

[Five synthetic pairs](../../Helper_Scripts/Evals/configs/qa_scope_pairs.v1.json) test disjunction, group membership, coordination, references and delegation away from the policy panel. Each pair has a supported paraphrase and an overstatement. The offline tests check the cue and review process with mocked votes. For a semantic check, upload a separate PDF containing the five source sentences verbatim, one per paragraph. Use each sentence as P1 for its two claims in the [fixed regression workflow](MANDATE_15_REVIEW.md#context-and-intent-regressions). Append ` [P1]` to each claim. Bind the fixture to the new PDF checksum. Keep labels out of generation and verify that each original sentence has exactly one match in the stored text.

## Fresh comparison

On 17 December 2026 **Luna scored 9/15 and DeepSeek Flash scored 10/15** after passage review. Frozen NotebookLM had 8/15. The new run recovered three Luna answers but lost three others, leaving overall usability unchanged from the preceding trial. Neither new run reached the earlier 12/15. A single run of a familiar panel with one assistant reviewer cannot establish a model ranking or a reliable effect size.

| Trial | Correct | Complete | All material claims cited | All citations support | Usable |
|---|---:|---:|---:|---:|---:|
| Frozen NotebookLM | 13 | 15 | 9 | 10 | 8 |
| Luna before the drop | 12 | 15 | 12 | 12 | 12 |
| Luna before this fix | 11 | 14 | 10 | 11 | 9 |
| Luna with this fix | 11 | 13 | 11 | 10 | 9 |
| DeepSeek Flash with this fix | 11 | 10 | 11 | 11 | 10 |

Luna recovered H02 (local citation), H05 (legislative actor) and X01 (regulatory scope). R03 changed the object of an effect, H03 added an assignment of responsibility and H06 timed out during input moderation. All three had passed last time. R02 avoided the old pronoun error but made an unsupported claim about authorship. R04 kept the alternatives but left the comparison incomplete. S01 omitted the second citation needed for a split list.

The two new runs shared seven usable answers. DeepSeek alone passed R02, R04 and S01. Luna alone passed H05 and X01. Relative to frozen NotebookLM, Luna gained R01, H04 and X01 and lost R02 and R04. DeepSeek gained R01, H04 and S01 and lost H05.

### Method and failed requests

- A new database, workspace, upload and index were initialized at `965da6125e4`. The first offline embedding attempt lacked the local MiniLM weights. Restoring those weights and reprocessing embeddings on the new media produced 2,595 fresh vectors. No database, index or answers were copied. The server restarted on [afaa777bb67](https://github.com/rmusser01/tldw_server/commit/afaa777bb6727db514b8686cdfd7d8bd362a80d3) for retrieval, generation and verification using the same runner commit.
- A cold query embedding failure interrupted the initial DeepSeek preflight before generation. That ledger was retained separately. Both completed runs covered all reference pages on 15/15 questions. Ordered passage IDs and text matched the previous trial for all 15. The new request bodies matched each other after removing just model and provider. Each generator received the same 16,384-token cap. The API aliases were `gpt-6-luna` and `deepseek-flash`. [DeepSeek listed Flash as V4.1-Flash-1214](https://api-docs.deepseek.com/quick_start/pricing/), newer than the available V4 Pro release. The alias may change.
- There were 30 first-attempt generation requests and no answer replacements. The Luna service returned HTTP 503 on H06 after the input moderation deadline. Four DeepSeek attempts exhausted the output budget. H03 and H06 stopped mid-JSON after 15,211 and 15,240 reasoning tokens respectively. H05 and X01 returned HTTP 502 before a final answer. Keep these cases in the denominator. A different budget or reasoning setting would be a separate experiment.
- I randomized A/B order per question and hid model names on the grading sheets. The preliminary scores were 10/15 each. After revealing the keys I checked disagreements with Claims against the passages. I corrected one grade, Luna H03 from `11111` to `01000`. The evidence rules out one actor for a task but does not name the replacement. This was an assistant audit with access to operational diagnostics. There was no independent human review or fresh NotebookLM run.

### How well the checks worked

All 25 complete answers passed placement checks. Placement alone missed the incomplete source coverage on S01. Using Luna as a common verifier, Claims marked 9 of 14 complete Luna answers and 6 of 11 complete DeepSeek answers supported. Some checks returned errors or left individual claims unchecked, including on Luna H03 and DeepSeek R01, R02 and R03. A non-pass may indicate missing verification. On Luna, Claims accepted the incomplete R04 and flagged X01, which I accepted after reading P1 and P2 together. Comparing the generators by automated approval alone would confound answer quality with verifier behavior.

On a separate one-page workshop PDF, the live verifier accepted all five supported paraphrases and rejected all five overstatements. The exact label agreed on 9/10. For the trustees acting in place of the curator, the verifier returned `contradicted` where the fixture expected `unsupported`. The fixture was left unchanged. These are development controls, separate from the five held-out public PDFs.

### First attempts by question

Read each five-digit grade in the column order above. A 1 means that axis passed. Unavailable answers score zero throughout. Pages are the physical reference pages from the frozen panel. Passage numbers refer to the evidence supplied for that question.

| Case | PDF pages | Luna | DeepSeek Flash |
|---|---|---|---|
| R01 | 906 | `11111` P6 and its verified chapter heading support the attribution to Candeub. Khan’s answers concern merger offers, with no stated position on his task force. | `11111` P6 separates Khan’s two replies from the author’s inference and proposed investigation. The answer explicitly limits the negative finding to the supplied text. |
| R02 | 909 | `01000` P8 and P9 answer the question, but the added claim that the speaker of this passage is unidentified conflicts with the verified FTC heading naming Adam Candeub. P9 leaves the dissenters unnamed. | `11111` P8 preserves consideration of restoration. P9 reports reservations separately and attaches the break with the majority specifically to adding offices. |
| R03 | 753, 759 | `01000` P3 says EXIM leadership claimed less ability to support exporters’ competitiveness. Saying the report treats competitiveness itself as hindered goes a step further. P5 and both dates are right. | `10110` P3 and P5 support the business comparison, supply-chain aims and separate report years. The answer omits the quorum example that connects the 2020 report to de Rugy’s critique. |
| R04 | 752, 759 | `10110` P3 keeps both alternatives and P9 supplies the general rule. The answer never resolves whether the authors agree or explains de Rugy’s evidence that most deals go to firms with access to capital. | `11111` P3 retains the alternatives. P4 specifies most deals. P8 and P9 separate the crisis example from Hazelton’s general claim and make the disagreement clear. |
| R05 | 751 | `11111` P1 gives all three annual authorizations and supports the rise followed by a fall. | `11111` P1 supports both directions and each amount. The separate exposure series is excluded. |
| H01 | 707, 708 | `11111` P4 and P5 directly support the proposed breakup, data gathering and forecast commercialization. | `11111` P4 and P5 support downsizing and commercial forecasts. P7 and P8 support the extra OAR and asset detail. Repeated qualifications are wordy but accurate. |
| H02 | 709 | `11111` A single sentence with P6 names the survey functions, both recipients and the rationale. | `11111` P6 follows the transfer to both recipients. The qualification also has its own citation. |
| H03 | 485, 486 | `01000` P1–P3 establish two agencies, a firewall and publication. P3 excludes the CDC from social-cost assessments. P5 assigns policy calls to politically accountable parties. Neither assigns them the assessments. | `00000` The API stopped at the length limit in the middle of the summary string. There was no complete structured answer to verify. Counted as a failure on every axis. |
| H04 | 487 | `11111` P5 names FDA and covers the three functions and associated funding. | `11111` P5 transfers all three CDC program functions and funding to FDA. |
| H05 | 872 | `11111` P7 names Congress and both recipients. P8 ties presidential action to the specific Supreme Court condition. | `00000` The generation endpoint returned HTTP 502. There was no answer to review. |
| H06 | 632 | `00000` HTTP 503 left no answer on the two views of representation. | `00000` The summary stopped at the length limit during the employee involvement proposal. The incomplete JSON failed before verification. |
| H07 | 707 | `11111` P4 establishes the budget amounts, personnel share, non-decadal qualification and 2021 date. | `11111` Both P4 citations match the 2021 figures and keep the non-decadal condition on personnel. |
| H08 | 872 | `11111` P6 recommends legislation. The answer correctly limits what the source can prove by the requested date. | `11111` P6–P7 and the heading support Bowes’s proposals and court condition. The answer leaves enactment as of the specified date unresolved. |
| X01 | 57, 79 | `11111` P1–P2 cover both staffs and priorities. P8 distinguishes budget enforcement from regulatory development. P9 and P11 establish the Director’s function and shared position. | `00000` HTTP 502 reported token exhaustion before a final answer. |
| S01 | 56, 57 | `11100` 157 words. The passage on policy coordination and the organizational recommendations are relevant. P4 lists only NEC and DPC before the break. The named NSC needs P5 in that sentence as well. | `11111` 144 words. The heading identifies Dearborn. P1–P2, P4–P5 and P7–P8 cover delegation, lines of authority and a hiring qualification. Expanding OPL would help a general reader. |

## Reproduction

Run `python -m pytest -q tldw_Server_API/tests/Evaluations/test_qa_scope_transfer.py` for the offline checks. For independent runs of one model, use `python -m Helper_Scripts.Evals.qa_stability FIRST SECOND`. It compares the full generation request and model identity within one source fingerprint. Reviewer hints do not affect that request. New enrollment IDs and navigation versions are excluded only from the offline draft comparison. Submitted text, citation IDs, literal quotes, offsets and evidence order remain significant. The original provenance checks still run before comparison.

For two models use two copies of the [15-question configuration](MANDATE_15_REVIEW.md), each with one generator and a new output directory. Use the same newly indexed PDF, workspace, retrieval settings, token cap and verifier. For the second generator replace only the models list.

```json
[{"key":"deepseek-flash","provider":"deepseek","model":"deepseek-flash","max_tokens":16384}]
```

Check equality of the message text and passage order per question before interpreting differences. Hide model identities, vary answer order per question, grade all first responses using the same five axes and preserve the reviewer notes. Compare model verdicts only after grading. Keep malformed responses and timeouts visible.
