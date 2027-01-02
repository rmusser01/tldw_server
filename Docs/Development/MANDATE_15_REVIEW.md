# Repeat the 15-question PDF comparison

The [requested details trial](PDF_REQUEST_COVERAGE_REVIEW.md) scored 71/90 with all first answers returned and 74/90 after adopted revisions. A later offline replay checks when a condition spreads to a different claim. Keep those results separate.

The [outline and search fixes trial](PDF_OUTLINE_AND_SEARCH_FIXES_REVIEW.md) reports three passes per writer on the same passages as the trial before it for 14 of the 15 questions. First answers scored 71/90, with four refused by an overloaded server, and reached 78/90 after adopted rewrites.

The [completed passages trial](PDF_COMPLETED_PASSAGES_REVIEW.md) reports three passes per writer with passages finished to whole sentences. First answers scored 77/90 and reached 82/90 after adopted rewrites.

The [wider search trial](PDF_SEARCH_POOL_REVIEW.md) reports three passes per writer with 12 search results instead of eight. First answers scored 72/90 and reached 77/90 after adopted rewrites.

The [sentence rewrite review](PDF_SENTENCE_REWRITE_REVIEW.md) reports three passes per writer with one rewrite for each disputed sentence. First answers stayed at 77/90 and reached 83/90 after adopted rewrites.

The [claim coverage review](PDF_CLAIM_COVERAGE_REVIEW.md) reports three more passes per writer. Mandate stayed at 77/90, all 13 failures were Luna's, and nearly every citation check completed.

The [follow-up evidence review](PDF_FOLLOWUP_EVIDENCE_REVIEW.md) covers three passes per writer, two live controls on earlier PDFs and a fresh five-document panel. It separates missed evidence, unsupported claims and incomplete verification.

The [passage boundary review](PDF_CONTIGUOUS_EVIDENCE_REVIEW.md) compares three passes per writer on identical initial Mandate passages and shows where the cited text still loses conditions or broadens a role.

The [comparison and summary review](PDF_COMPARISON_ROLES_REVIEW.md) reports three fresh passes per writer, with separate counts for completeness, citation support and length. The linked bank includes five new comparison and summary pairs.

The [named row and comparison review](PDF_NAMED_ROWS_REVIEW.md) pairs three passes per writer with a separate five-document panel. Check comparison length alongside completeness and passage support. Record reports with no answer as misses and exclude them from word counts.

The [summary evidence and comparison length review](PDF_SUMMARY_FOCUS_REVIEW.md) records three passes per model, two separate follow-up checks and the live table results. Keep the first responses and any later prompt experiments in different run directories.

The [concise answers review](PDF_CONCISE_ANSWERS_REVIEW.md) measures length, coverage and consistency across three passes per writer. It separates the first attempts from the later table retrieval replay. Use the evaluated commit for an exact code comparison.

The [structure and completeness review](PDF_STRUCTURE_AND_COMPLETENESS_REVIEW.md) compares six Mandate passes with the previous trial using identical initial passages. It also checks table labels and footnotes on two earlier PDFs and five new ones.

The [scope and budget review](PDF_SCOPE_AND_BUDGET_REVIEW.md) records the preceding Mandate regression, shared outlines, DeepSeek allowance and a separate trial on five new PDFs. Its scorecard keeps all 150 first attempts.

The [table and comparison review](PDF_EVIDENCE_BOUNDARIES_REVIEW.md) records three runs per writer on six PDFs. It separates missing evidence from errors in scope, citation support and output length.

The [panel](../../Helper_Scripts/Evals/configs/mandate_15.v1.json) carries the original questions, page fingerprints, expected facts and **frozen, assistant-reviewed grades** for NotebookLM and Luna. The prior Luna run used `e56cabec342`. The file contains no original responses. This familiar panel measures regressions. It cannot establish general superiority, validate new NotebookLM behavior or substitute for independent review.

The [claim preservation review](PDF_CLAIM_PRESERVATION_REVIEW.md) records three passes per model, separate live table checks and all 150 first-attempt grades. Follow the [shared outline procedure](PDF_CORPUS_REVIEW.md) for comparisons with identical summary inputs. Inspect `brief_warnings` alongside the cited passage, condition and requested detail. Keep any revision separate even when the verifier approves it.

See the [fixed-outline comparison and table replay](PDF_FIXED_BRIEF_REVIEW.md), the [three-pass comparison and fresh PDF panel](PDF_THREE_PASS_REVIEW.md), the [full paired repeats and five-PDF review](PDF_REPEAT_REVIEW.md), the [previous paired trial](PDF_QA_RELIABILITY.md#fresh-first-attempts), the [earlier comparison](PDF_QA_SCOPE_REVIEW.md#fresh-comparison), the [original regression](MANDATE_15_SCORECARD.md) and the [multi-PDF guide](PDF_CORPUS_REVIEW.md). For the latest settings, use one model per run as shown below and configure the corresponding server credentials privately.

## Start a new trial

Record the server and runner commit with `git rev-parse HEAD`. Use the same checkout for both. Activate the Python 3.12 project environment. Use an empty local database and vector store. Configure OpenAI on the server and supply the local credential via `TLDW_API_KEY`. Keep credentials out of run files. Upload [Mandate for Leadership](https://static.heritage.org/project2025/2025_MandateForLeadership_FULL.pdf) once and link it to a new workspace. For offline indexing, provision the configured tokenizer and model weights first. This run used sentence-transformers/all-MiniLM-L6-v2 on CPU. An upload can report completion even if an offline model is unavailable. Wait for text_extracted, fts_ready, citation_ready and vector_ready in the workspace source status before running QA. Use the media ID, workspace ID, API origin and local PDF path in a private `trial.json` outside version control.

```json
{
  "schema_version": 1,
  "api": {"base_url": "http://127.0.0.1:8000", "api_key_env": "TLDW_API_KEY", "timeout_seconds": 600},
  "cases": "Helper_Scripts/Evals/configs/mandate_15.v1.json",
  "source": {
    "path": "/absolute/path/to/Mandate-2025.pdf",
    "sha256": "7f2e97507370bbadb109034ecda0085c5a2e5f3837cfb843da272c3a41523c4c",
    "pdf_pages": 922,
    "media_id": 1
  },
  "workspace_id": "replace-with-new-workspace-id",
  "qa": {"contexts": ["retrieved"], "retrieval_mode": "hybrid"},
  "retrieval": {"modes": ["hybrid"], "top_k": 8, "hybrid_alpha": 0.5},
  "models": [{"key": "openai-gpt-6-luna", "provider": "openai", "model": "gpt-6-luna", "max_tokens": 16384, "reasoning_effort": "medium"}],
  "verification": {"provider": "openai", "model": "gpt-6-luna", "required": true}
}
```

To reproduce the [shared outline trial](PDF_CORPUS_REVIEW.md#compare-writers-on-one-fixed-outline), enable `qa.brief_pipeline` and set `api.timeout_seconds` to 1500. Keep the Luna configuration for planning and verification. For the DeepSeek writer, copy the file and replace only the `models` array with the one below. Each writer needs its own run directory. The allowance is an explicit output ceiling for the evaluator. It leaves the server default and Luna budget unchanged.

```json
[{"key": "deepseek-flash", "provider": "deepseek", "model": "deepseek-flash", "max_tokens": 128000}]
```

Run from the repository root with fresh output paths. The first command validates the plan offline. The second spends provider credits. A nonzero result can reflect failed checks. Preserve first attempts and inspect the ledger before retrying.

```bash
source .venv/bin/activate
python -m Helper_Scripts.Evals.run_political_pdf_eval plan --config trial.json --stages source,qa
python -m Helper_Scripts.Evals.run_political_pdf_eval run --config trial.json --stages source,qa --run-dir trial --execute
python -m Helper_Scripts.Evals.paired_pdf_review trial > packet.json
```

### Optional short-summary trial

Enable `qa.brief_pipeline` for strict runs to record selection, a first answer and an optional independently verified revision. Keep the same word range and first-attempt rubric. Review the `qa_plan` request for initial retrieval and the `qa` request for evidence retained by the writer. Only the first `qa` and `qa_verification` count toward the baseline comparison. Review `qa_repair` and `qa_repair_verification` separately. See the [three-pass workflow](PDF_CORPUS_REVIEW.md#three-passes-with-short-summaries) for costs and scoring.

A single-section workspace summary uses its existing source-bound extraction and synthesis. For an explicit short request it may offer one checked revision of the overview if a complete assessment identifies a problem and the length pass did not already change the draft. The original stays visible. Only a supported alternative that passes the citation, coverage and length checks is shown for review.

## Review and compare

Review the first answer, the cited passages in the request and the PDF. Check omissions even when Claims passes. `review_parts_not_found` highlights concepts whose common phrasings were absent from answer prose. Inspect paraphrases and negation manually. The hints never grant a pass. Strict QA separately records `citation_review` offsets for missing or unknown IDs, orphan citations and independent assertions sharing one trailing citation. A format warning does not cancel the semantic Claims check.

Copy the `grades` object from the packet to `grades.json`. Retain each fingerprint. Fill each score with a five-character string of ones and zeros. A recorded first attempt without a complete, parseable answer gets `00000` and appears in `comparison.unanswered`. Retain the original fingerprint and record the HTTP status or finish reason in the note. Do not substitute a later answer or drop that case. If there is no generation attempt on record, investigate the incomplete run before grading. Use the columns in order.

1. Is the answer factually correct, including attribution and scope?
2. Is every requested part present?
3. Does every material claim have a citation?
4. Do all citations support their claims?
5. Is the answer usable as written? Require all four checks and compliance with explicit constraints.

```bash
python -m Helper_Scripts.Evals.paired_pdf_review trial --grades grades.json > comparison.json
```

To probe generation variance, copy the config and add `"case_ids": ["R02","R03","H01","H06","X01","S01"]` at the top level. Run again in a new directory using the same source, model and retrieval settings. Compare with `python -m Helper_Scripts.Evals.qa_stability trial repeat`. A changed draft includes changes to the submitted evidence list. The comparison exits nonzero on changed approvals, changed inputs or missing decisions. Record any recovery of an incomplete check separately from the original pair. Only compare complete decisions with identical generation inputs. Use [fixed controls](POLITICAL_PDF_MODEL_EVALS.md) to measure verifier drift independently.

## Context and intent regressions

Use the first-attempt instructions above for generated answers. For an independent verifier check, add the following field to a copy of the config, then run the `source,verification_regressions` stages in a separate directory.

```json
{
  "verification_regressions": {
    "path": "Helper_Scripts/Evals/configs/political_pdf_intent_context.v1.json",
    "sha256": "dd578f2c253db0d8ca0b865b7dd6b8b92d0597fc2f6416d2543b7cc599aef214"
  }
}
```

The ten entries form five pairs. They test a missing antecedent, purpose versus effect, two staff responsibilities, who elects a representative and which office a director leads. All quotes must resolve to unique, exact spans in the owned source. A rejection or timeout on a positive is a failed check. An incomplete check never counts as a correct rejection.

For the management question, review hints look for the actor and responsibility in the same clause. Manually check sentences that use pronouns or split the role across clauses. For short summaries, count prose words and verify the full office name against the cited passage. Count the first attempt even if it misses a length limit. The server's focused prompt now plans sentences within the range. It does not silently truncate or replace a completed answer.

Run the offline tests with the project environment active.

```bash
python -m pytest -q tldw_Server_API/tests/Evaluations/test_paired_context_and_scope.py
```

## Check usability across two full passes

Use a new output directory per model and pass. Use the same model settings, verifier, PDF, index, retrieval settings and questions for both passes. Keep every first attempt, including unavailable or malformed answers. For each directory, generate a review packet with `paired_pdf_review`, copy the grades object into a separate file and review the exact returned answer and passages before comparing totals. Keep model order hidden during review when possible.

```bash
python -m Helper_Scripts.Evals.qa_stability first repeat --grades first-grades.json repeat-grades.json
```

The two grade files must match their respective recorded fingerprints and cover the same full panel. The command rejects changed inputs and reused attempts. The `usability` lists report which answers passed both reviews, lost usability, gained it, or failed both. Count losses even when gains offset them. A loss, incomplete verification or change in approval produces a nonzero exit. The existing ungraded form still works for a planned subset. Report wording and inline citation changes separately from changes to the meaning of an answer.

In a short brief, check that each qualification stays with the person, action or group it restricts. A body that acts on behalf of its members can have different authority from the members themselves. A plain-language request also requires readable prose without unexplained shorthand. Check these points against the original even when every automatic finding passes.
