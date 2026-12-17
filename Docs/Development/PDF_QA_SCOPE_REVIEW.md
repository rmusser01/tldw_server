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

## Reproduction

Run `python -m pytest -q tldw_Server_API/tests/Evaluations/test_qa_scope_transfer.py` for the offline checks. For independent runs of one model, use `python -m Helper_Scripts.Evals.qa_stability FIRST SECOND`. It compares the full generation request and model identity within one source fingerprint. Reviewer hints do not affect that request. New enrollment IDs and navigation versions are excluded only from the offline draft comparison. Submitted text, citation IDs, literal quotes, offsets and evidence order remain significant. The original provenance checks still run before comparison.

For two models use two copies of the [15-question configuration](MANDATE_15_REVIEW.md), each with one generator and a new output directory. Use the same newly indexed PDF, workspace, retrieval settings, token cap and verifier. For the second generator replace only the models list.

```json
[{"key":"deepseek-flash","provider":"deepseek","model":"deepseek-flash","max_tokens":16384}]
```

Check equality of the message text and passage order per question before interpreting differences. Hide model identities, vary answer order per question, grade all first responses using the same five axes and preserve the reviewer notes. Compare model verdicts only after grading. Keep malformed responses and timeouts visible.
