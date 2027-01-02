# Requested details and citation checks in PDF answers

2 January 2027 · [PR #3480](https://github.com/rmusser01/tldw_server/pull/3480) · TASK-15505.57

**Mandate remained at 71/90 usable first answers.** All 90 returned this time. The [previous trial](PDF_OUTLINE_AND_SEARCH_FIXES_REVIEW.md) scored 71 with four refusals, so performance on returned answers fell from 71/86 to 71/90. The earlier [77/90](PDF_COMPLETED_PASSAGES_REVIEW.md) has not been recovered. Adopted revisions brought this trial to 74, down from 78.

**Five fresh PDFs scored 53/60, then 56/60.** All three gains were summaries. The previous panel used different documents. The two scores do not measure a trend.

## Results by pass

Each cell gives usable answers on passes 1, 2 and 3, then the combined fraction. An adopted revision replaces its original only in the second column for that corpus. No retry replaces a first attempt.

| Writer | Mandate first | Mandate after adoption | Fresh first | Fresh after adoption |
| --- | --- | --- | --- | --- |
| GPT-6 Luna | 11, 11, 11 · 33/45 | 12, 12, 13 · 37/45 | 9, 9, 8 · 26/30 | 10, 9, 10 · 29/30 |
| DeepSeek Flash | 13, 11, 14 · 38/45 | 13, 10, 14 · 37/45 | 9, 9, 9 · 27/30 | 9, 9, 9 · 27/30 |
| **Both** | **71/90** | **74/90** | **53/60** | **56/60** |

The frozen NotebookLM comparison scored [8/15](MANDATE_15_SCORECARD.md) on one historical run. It was not rerun. Luna's three identical totals hide different failures. DeepSeek's three fresh passes also missed different details.

| First answers | Accuracy | Completeness | Citation coverage | Local support | Usable |
| --- | ---: | ---: | ---: | ---: | ---: |
| Mandate · Luna /45 | 41 | 40 | 45 | 39 | 33 |
| Mandate · DeepSeek /45 | 42 | 43 | 45 | 40 | 38 |
| Fresh · Luna /30 | 28 | 29 | 30 | 27 | 26 |
| Fresh · DeepSeek /30 | 29 | 28 | 30 | 29 | 27 |

## Where the regression came from

The largest drop was H03. Both trials retrieved the key passages. This time one answer omitted the firewall between agencies and two left the verbs they used outside the citation. The other losses were one each on R03 and H01. One gain each on R04, H02, H05, H06 and H07 offset those five losses. Every Mandate question received a different set of passages from the previous trial. Changes to the index, code, writer variability and grading cannot be isolated by comparing the totals.

| Question | Previous → current first /6 | What failed this time |
| --- | ---: | --- |
| R03 | 2 → 1 | All six preserved the goal of the programs. Three omitted the board quorum example, one attributed a bank claim to the critic and one cited the statement without the passage establishing its year. |
| R04 | 4 → 5 | One extended an argument about foreign beneficiaries to the whole group. |
| H01 | 4 → 3 | The reason stayed with the correct proposal in all six. Twice the citation identified only “these data” without the preceding source naming the supplier. One answer misidentified which proposal was an alternative. |
| H03 | 6 → 3 | P3 contains the collection and synthesis duties. P4 alone is insufficient. One of those answers also broadened a qualification. |
| H06 | 3 → 4 | Two explained the mechanisms without naming either Act. |
| X01 | 3 → 3 | Two broadened procurement policy to procurement. One omitted the unified position. |
| S01 | 4 → 4 | Two Luna summaries reached 184 and 187 words against a maximum of 180. One became usable after revision. |

All six first answers passed on each remaining question. Across R03, H06 and X01, the median fell from 150 to 130 prose words and 12/18 fit within 150. The longest grew from 252 to 261. Usability stayed at 8/18.

## Summary omissions and new documents

The writer now receives multiple distinct requests per passage in question order. The two extra passage slots favor sources covering more requests. Review warnings can identify an omitted phrase even when another is present. On 25 archived summaries the number of distinct cues rose from 63 to 86. Only one writer source set changed and both versions retained 91 anchor matches. This measures prompt coverage, not answer quality.

All 30 fresh summaries fit 110–160 words. **24/30** passed first and **27/30** after revision. Fresh comparisons stayed at **29/30**. Wind and glacier answers passed throughout.

- Two cave summaries skipped the carbon dioxide mechanism even with P6–7 available. One removed “may” from deposition and one cited P8 for a climate effect in P7.
- One sea otter summary turned a research aim into a promised result. One comparison copied a diagram label into “oceanographic stations”. The rendered page resolves the ambiguity.
- One flight summary lost the paper-bag connection. All six repeated a questionable century in the source. These grades measure fidelity to the document.

Accepting the narrow critique alone on R03 would add two Mandate passes. Allowing a prior sentence's citation on H01 would add two more. Relaxing both the research aim and paper-bag requirements would add two fresh passes. These alternatives are excluded from the scores.

## Verification and revisions

All 150 answers parsed and all 150 first checks completed. Against passage review, 123 were approved. Of these, 111 were usable, nine had support but failed another criterion and three had support errors (two H01 and one sea otter summary). Of 27 flagged answers, 12 had support errors, 13 were usable and two failed for other reasons. A citation on every sentence is insufficient to establish support.

Of 24 local rewrite requests, 22 produced a revision. Another 22 whole drafts were revised. All 44 were checked, 37 adopted. Across both corpora seven changed a failure to a pass and one did the reverse, taking 124/150 to 130/150. In DeepSeek pass 2 on H05 the rewrite copied a court condition on a presidential action onto separate congressional duties. The verifier approved it.

**Version boundary.** The live build already prevented prior approval from overriding an error, a missing check, an uncited claim or a contradiction. After grading, an additional check holds a rewrite for review when a leading condition on an approved claim appears verbatim on more distinct claims. It ignores duplicate evidence rows. It can miss paraphrases or hold a legitimate shared condition.

Replaying only the adoption decision across five archived rounds, including this one, held eight of 214 previously adopted revisions. The first check held two usable-to-usable rewrites (an error and a contradiction). The added condition check held six usable-to-failing rewrites, all H05. No usable gain was lost. The current round would retain the original H05, giving **75/90 in replay only**. No provider was called for this replay. Generalization beyond that question remains unproven.

## Reproduction and limits

- Follow the [Mandate](MANDATE_15_REVIEW.md) and [multi-PDF](PDF_CORPUS_REVIEW.md) guides. Freeze the [bank](../../Helper_Scripts/Evals/configs/pdf_request_coverage_10.v1.json) before retrieval. Its SHA-256 is `4ead977c8e0d8e207c77f9fea09950325de69923c62cbf7f7f8f1202e90baefe`. Check prior URLs and hashes. These five documents are now regression material.
- The live server and runner used `ad3e048d01a9ed110b3a11186191c26056f37671`, tree `dbb6ab42f432dac6c7c3242f621e595ba4bed018`. Start with fresh workspaces, database, media, index, embeddings and responses. Only model weights were reused. PyMuPDF 2.0 and `sentence-transformers/all-MiniLM-L6-v2` were used. Three uploads initially lacked vectors. After making the local weights available, the trial regenerated embeddings without changing the extracted text or rechunking. All six were ready before generation.
- Use [multi-PDF retrieval](../../Helper_Scripts/Evals/configs/pdf_corpus_local.v1.json) for both groups, reranking 12 and keeping eight. Preflight covered expected pages for all 25 questions, verified the offsets of 300 hits and 449 passages and found 56/56 fresh anchors. Each run matched the preflight passages. A diagram can still pollute extracted text even if its anchors match.
- Run at most two jobs at once. Use `gpt-6-luna` at medium reasoning with 16,384 tokens and `deepseek-flash` with 128,000. Luna supplied one shared outline per summary and checked both writers. For each question all six writer requests matched after excluding provider, model, extra body and token cap. This compares writers under shared planning and checking.
- One assistant graded the 150 answers and 44 revisions with the writer and pass masked by randomized letters per question. Grades were frozen before unmasking. Usability requires all four axes above plus any requested length. Inspect the exact cited passages, treating headings as attribution only. Use the recorded adoption decision, separate from automatic approval. There was no independent human review.

## Regression checks

All 1,030 targeted tests passed. Fast CI passed 793 changed tests and 117 static checks, plus the repository guards, Ruff and mypy. Bandit reported only test assertions in a separate scan including the tests. The new tests use unrelated questions and duties. They cover shared sources, omission warnings, evidence selection, goals and causes, incomplete or conflicting rechecks, copied conditions, duplicate evidence and word boundaries. The scheduler test supplies a fake scope check at its call boundary and still exercises cancellation and the deadline.

```sh
source .venv/bin/activate
export PYTHONPATH="$PWD:$PWD/packages/tldw_profile_core/src:$PWD/apps/mcp-unified/src"
python -m pytest -q --tb=short --disable-warnings \
  tldw_Server_API/tests/Evaluations/test_pdf_brief_pipeline.py \
  tldw_Server_API/tests/Evaluations/test_answer_reliability.py \
  tldw_Server_API/tests/Claims/test_citation_support.py \
  tldw_Server_API/tests/Evaluations/test_short_summary_scope.py \
  tldw_Server_API/tests/Evaluations/test_political_pdf_eval_workflow.py \
  tldw_Server_API/tests/Evaluations/test_pdf_corpus.py \
  tldw_Server_API/tests/Research_Workspace/test_citation_verification_api.py
python Helper_Scripts/ci/run_local_ci.py --fast --jobs 2 --base db9a772e1638c95f1750217e1a990e533d4bc8b4
```

ADR required: no. Preserve existing passage, claim and moderation contracts in Docs/ADR/145-research-workspace-calm-ia-evidence-integrity-and-server-first-persistence.md, Docs/ADR/152-research-citation-bound-claims-verification.md and Docs/ADR/358-moderation-matching-and-waiting-limits.md. Only selection, prompts and revision review change.
