# Repeat the 15-question PDF comparison

The [panel](../../Helper_Scripts/Evals/configs/mandate_15.v1.json) carries the original questions, page fingerprints, expected facts and **frozen, assistant-reviewed grades** for NotebookLM and Luna. The prior Luna run used `e56cabec342`. The file contains no original responses. This familiar panel measures regressions. It cannot establish general superiority, validate new NotebookLM behavior or substitute for independent review.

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
  "models": [{"key": "openai-gpt-6-luna", "provider": "openai", "model": "gpt-6-luna", "max_tokens": 16384}],
  "verification": {"provider": "openai", "model": "gpt-6-luna", "required": true}
}
```

Run from the repository root with fresh output paths. The first command validates the plan offline. The second spends provider credits. A nonzero result can reflect failed checks. Preserve first attempts and inspect the ledger before retrying.

```bash
source .venv/bin/activate
python -m Helper_Scripts.Evals.run_political_pdf_eval plan --config trial.json --stages source,qa
python -m Helper_Scripts.Evals.run_political_pdf_eval run --config trial.json --stages source,qa --run-dir trial --execute
python -m Helper_Scripts.Evals.paired_pdf_review trial > packet.json
```

## Review and compare

Review the first answer, the cited passages in the request and the PDF. Check omissions even when Claims passes. `review_parts_not_found` highlights concepts whose common phrasings were absent from answer prose. Inspect paraphrases and negation manually. The hints never grant a pass. Strict QA separately records `citation_review` offsets for missing or unknown IDs, orphan citations and independent assertions sharing one trailing citation. A format warning does not cancel the semantic Claims check.

Copy the `grades` object from the packet to `grades.json`. Retain each fingerprint. Fill each score with a five-character string of ones and zeros. Use the columns in order.

1. Is the answer factually correct, including attribution and scope?
2. Is every requested part present?
3. Does every material claim have a citation?
4. Do all citations support their claims?
5. Is the answer usable as written? Require all four checks and compliance with explicit constraints.

```bash
python -m Helper_Scripts.Evals.paired_pdf_review trial --grades grades.json > comparison.json
```

To probe generation variance, copy the config and add `"case_ids": ["R02","R03","H01","H06","X01","S01"]` at the top level. Run again in a new directory using the same source, model and retrieval settings. Compare with `python -m Helper_Scripts.Evals.qa_stability trial repeat`. A changed draft includes changes to the submitted evidence list. The comparison exits nonzero on changed approvals, changed inputs or missing decisions. Record any recovery of an incomplete check separately from the original pair. Only compare complete decisions with identical generation inputs. Use [fixed controls](POLITICAL_PDF_MODEL_EVALS.md) to measure verifier drift independently.
