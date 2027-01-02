# Citation review replay, December 11, 2026

For TASK-15505.6 and [PR 3480](https://github.com/rmusser01/tldw_server/pull/3480), I reused Job 8's frozen text, 30 sections, 35 overview points and 26 answers on the 922-page Mandate for Leadership. PDF SHA-256 `7f2e97507370bbadb109034ecda0085c5a2e5f3837cfb843da272c3a41523c4c`. I checked the saved evidence against the ingested source and replayed the Claims verifier with OpenAI GPT-6 Luna through a direct chat adapter. I reused responses for unchanged prompts within the replay and sent changed prompts again. Ingestion, generation, intermediate extraction batches, browser interactions and export were outside this comparison. ADR assessment under proposed ADR-152 found no new architectural decision. Existing receipts remain readable.

## Development controls

| Control set | Incorrect statements accepted | Expected positives rejected | Uncited correctly flagged |
| --- | ---: | ---: | ---: |
| Previously aligned v6 cases | 0/10 | 2/9 | 1/1 |
| Summary compression | 0/4 | 2/8 | — |
| New paired cases | 0/4 | 0/4 | — |

The previous run accepted 2/14 negatives and rejected 1/17 positives on the two older sets. This run caught both the missing bilateral aid limit and the conflation of DOJ, presidential and congressional roles. It rejected 4/17 expected positives, including the unresolved Bowes backlink, the parental consent repair and both positive competition-policy controls. Review the attribution of privacy concerns and whether “same” accurately paraphrases “similar” before changing those labels. Five older v6 cases without exact quote alignment were excluded in both comparisons.

The [eight new cases](../../Helper_Scripts/Evals/configs/political_pdf_propositions.v1.json) pair an incorrect statement with a repair on identical evidence. They exercise who preserves FEC membership, regulatory authority for housing reforms, a factual assertion inside a heading, and the difference between Fair Trade and Free Trade. Pilot failures informed the prompt and repairs. These are provisional, source-audited development labels awaiting independent human review. The rates do not estimate real-world accuracy.

## Frozen document results

| Text | Supported | Insufficient | Contradicted | Missing citation | Evidence limit | Invalid response |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Chapters | 270 | 171 | 10 | 6 | 10 | 2 |
| Overview | 25 | 8 | 2 | 0 | 0 | 0 |
| Reference-page answers | 38 | 3 | 1 | 1 | 0 | 0 |
| Retrieved answers | 40 | 2 | 0 | 1 | 0 | 0 |

All 164 standalone heading flags disappeared. The six uncited prose findings remain. Chapter approvals fell from 309 to 270, so audit the additional rejections before claiming higher overall accuracy. Fully supported answers increased from 9 to 10 of 13 with reference pages and from 7 to 10 of 13 with retrieval.

The overview flagged points 1, 3, 7, 8, 16, 18, 28, 29, 30 and 33. The previous false approval on point 33 assigned the President's role to DOJ (PDF pages 898–899). Point 16 omitted the regulatory restriction. Point 28 misnamed Navarro's contribution. The verifier accepted points 27 and 35. The numeric guard had interpreted the SBA budget claim's citation IDs as quantities even when Luna supported the stated amount. A regression test now rejects a changed dollar amount while accepting the correct one.

Two empty responses in chapters 15 and 25 were retried separately with a 16,384-token completion cap instead of 4,096. Luna found insufficient support in chapter 15 and a contradiction in chapter 25. The table retains the initial run. Ten other units exceeded the evidence limit and remain unchecked.

## Follow-up on rejected positives

I retained the same Job 8 text and original control labels and rebuilt the contribution ranges from the saved navigation, page map and source. I reran GPT-6 Luna for all controls and the overview. Chapter and answer checks reused earlier Luna responses only for matching prompts, including the evidence and contribution context. Changed prompts went back to Luna. The replay used a 16,384-token completion cap. It did not regenerate the summaries or measure the effect of the new writing instructions.

| Fixed set | Incorrect statements approved | Expected positives rejected |
| --- | ---: | ---: |
| Original 40 cases, including one correctly flagged uncited case | 0/18 | 2/21 |
| Six additional precision cases | 0/3 | 0/3 |

Three previously rejected positives passed. The parser now connects the literal superscript 53 to Robert Bowes's contribution, the consent repair names the activities covered, and the concise competition-policy summary preserves comparable proof. One pilot approved a consent claim by importing activities from the passage. Requiring the submitted wording in the comparison caught it. These cases informed tuning and are not a blind accuracy estimate.

Two expected positives remained under review. The competition-policy revision uses “same” for a source that says “similar.” The SBA summary, accepted previously, implies a sequence after review but leaves out Congress considering the report. Both warrant independent review. The unchanged SBA prompt also illustrates that model verdicts can vary across runs.

The overview had 26 supported, 6 insufficient and 3 contradicted points. The DOJ actor, HUD condition and incorrect trade title were all flagged. Across 30 chapters there were 269 supported, 173 insufficient, 11 contradicted, 6 uncited and 10 over the evidence limit, with no judge errors or standalone heading flags. Twenty of 26 answers were fully supported. These counts describe verifier decisions, not citation accuracy established by human review.
