# PDF answer reliability and generation budgets

## Why repeat the trial

The [preceding run](PDF_QA_SCOPE_REVIEW.md) recovered three cases but lost three others. I classified the remaining six Luna failures before collecting the next answers.

| Failure | Evidence from the previous run | Change under test |
|---|---|---|
| R02 | An unrequested limitation contradicted a contributor heading. | Group compact heading and byline pairs by exact text. Distinguish the writer from the people discussed and omit unnecessary attribution commentary. |
| R03 | The answer shortened a change in ability to support an outcome into a change in the outcome itself. | Preserve the full object and point out source passages describing capacity. |
| R04 | Two positions were present without a conclusion about their relationship. | Ask for a cited conclusion and the basis for comparison. |
| H03 | The answer transferred work from an excluded actor to a different actor named for another task. | Preserve each assignment separately. A restriction establishes no replacement. |
| H06 | Input moderation missed its deadline and the API returned 503. | Run serially and warm local retrieval with an unrelated query. Keep the moderation policy, deadline and failure handling unchanged. |
| S01 | The 1,000-character split detached the last list item. The sentence cited only the preceding span. | Move the list introduction and items together where they fit. If a list is split, point to a neighbor only at exactly adjacent offsets on the same verified source version. |

The focused JSON example now asks for the claim and its passage IDs without inviting extra interpretations. The response is still model-written. No generated answer is corrected, spliced together or selected from multiple candidates. The verifier sees both the answer and the evidence rows. Tests use unrelated lending, optics, weather, water sampling and museum examples. No question IDs, panel answers or expected labels are used to decide which generation rules apply.

## Measuring variability

The application defaults the bundled Luna endpoint to no reasoning. All 14 returned answers from the preceding Luna run reported zero reasoning tokens. In the older six-question repeat that accompanied the 12/15 run, six summaries changed and four changed their inline citation sequence under identical inputs. Five verifier pairs were complete and two decisions changed. This establishes variation in the output. It cannot identify a particular source of provider randomness.

The offline comparison now separates changes to the exact summary (including citations), the sequence of inline references and the full draft submitted for verification. Different wording or citation order alone does not establish a change in usability. Compare these observations only with matching requests, source digest, returned model and verifier configuration. An unfinished verification can still have a complete answer. A truncated or malformed answer cannot count as a complete generation pair.

Follow the [pilot guide](MANDATE_15_REVIEW.md) with one fresh output directory per generator and a common verifier. Use the same question set, owned index, retrieval settings and prompt. For these runs each configuration has exactly one entry in `models`.

```json
[{"key":"openai-gpt-6-luna","provider":"openai","model":"gpt-6-luna","max_tokens":16384,"reasoning_effort":"medium"}]
```

```json
[{"key":"deepseek-flash","provider":"deepseek","model":"deepseek-flash","max_tokens":32768}]
```

For the separate Luna repeat, copy its configuration and set `case_ids` to `["R02","R03","H01","H06","X01","S01"]`. Leave generation and verifier settings intact. This subset predates the fixes. Run it in a third directory. Never use a repeat to replace a first answer.

```sh
python -m Helper_Scripts.Evals.qa_stability luna repeat
```

A nonzero exit indicates a verification disagreement, missing decision or unmatched inputs. Read `same_input_summaries`, `changed_summaries` and `changed_inline_citations` separately. Compare the cited passages before interpreting any difference.

ADR required: no. [ADR-138](../ADR/138-chat-horizon-4-native-fork-sync-v2-citations-roleplay-media-and-spec-voice.md) and [proposed ADR-152](../ADR/152-research-citation-bound-claims-verification.md) continue to govern source fidelity and separate verification. Provider defaults, evidence ownership and saved findings are unchanged.
