# PDF corpus review checkpoint

Work in progress for TASK-15505.39 and TASK-15505.40. ADR required: no. Shared checks retain the provenance boundary in ADR-138 and the cited evidence model in proposed ADR-152 without changing ownership or persistence.

## Current workflow

Use the project Python environment on macOS or Linux. The bank at `Helper_Scripts/Evals/configs/political_pdf_holdout.v1.json` records the source URL, file digest and question references for five public PDFs. Put copies named dnc.pdf, rnc.pdf, law.pdf, policy.pdf and report.pdf in one directory. Keep all run data outside git. The held-out questions have only been preflighted. They have no model scores.

```bash
source .venv/bin/activate
BANK=Helper_Scripts/Evals/configs/political_pdf_holdout.v1.json
python -m Helper_Scripts.Evals.pdf_corpus plan --bank "$BANK" --pdf-dir "$PDF_DIR"
```

To add PDFs, create a spec like the following. Use one-based physical page numbers and name the PDF after the document ID, such as example.pdf. The expected facts are for reviewers.

```json
{"documents":[{"id":"example","cases":[{"id":"Q1","question":"What is the deadline?","pages":[1],"expected_source_facts":["Identify the date and any conditions."]}]}]}
```

```bash
python -m Helper_Scripts.Evals.pdf_corpus freeze --bank questions.json --pdf-dir "$PDF_DIR" --out bank.json
```

The live command currently requires each PDF to be uploaded, fully indexed and enrolled in a workspace. Copy `Helper_Scripts/Evals/configs/pdf_corpus_local.v1.json` to a private settings file and configure the model and local API origin. Use the named environment variable for server authentication. Map every bank document ID in a private bindings file, for example `{"example":{"media_id":1,"workspace_id":"your-workspace-id"}}`.

```bash
python -m Helper_Scripts.Evals.pdf_corpus plan --bank "$BANK" --pdf-dir "$PDF_DIR" --settings settings.json --bindings bindings.json
# This command sends model requests. Use a new private output directory.
python -m Helper_Scripts.Evals.pdf_corpus run --bank "$BANK" --pdf-dir "$PDF_DIR" --settings settings.json --bindings bindings.json --out trial --execute
cp trial/review.json grades.json
# Fill in the grades on the copy before scoring.
python -m Helper_Scripts.Evals.pdf_corpus score --out trial --grades grades.json
```

Use the [Mandate rubric](MANDATE_15_REVIEW.md). Enter one five-digit score per original answer in the grades section. Keep the fingerprints. The digits cover factual accuracy, answer completeness, citation completeness, citation correctness and usability. Missing answers receive 00000. The last digit may be 1 only if all four preceding checks pass and explicit constraints are met.

## Resume

The application checkpoint is `40597f71b41` on PR 3480. The new Mandate run stopped before upload and has no results. After restart, verify the new runner with real multi-document journals, complete the coworker instructions, run the combined local checks, perform a clean Luna pilot following the [runbook](MANDATE_15_REVIEW.md), then update PR 3480 and monitor CI. Keep the [preceding Luna trial](https://github.com/rmusser01/tldw_server/pull/3480#issuecomment-7818316077) separate from the frozen NotebookLM baseline. Do not count the prior results as a new run.
