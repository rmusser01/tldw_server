# Review citations across multiple PDFs

Run one source-scoped question set per document. Use a macOS or Linux checkout with the project Python 3.12 environment, PyMuPDF and server dependencies installed. Run the commands from the repository root. Keep PDFs and output in a private directory outside the checkout. Record the checkout revision, server revision, embedding model and PyMuPDF version with the results.

## Choose a panel

To repeat the [requested details trial](PDF_REQUEST_COVERAGE_REVIEW.md), set `BANK=Helper_Scripts/Evals/configs/pdf_request_coverage_10.v1.json` and save the [five PDFs](../../Helper_Scripts/Evals/configs/pdf_request_coverage_10.v1.json) as `wind.pdf`, `ice.pdf`, `sea.pdf`, `cavern.pdf` and `flight.pdf`. Check every requested detail separately, including details that share a passage. This panel is now a regression set. Freeze unrelated documents for another held-out test.

To repeat the [outline and search fixes trial](PDF_OUTLINE_AND_SEARCH_FIXES_REVIEW.md), set `BANK=Helper_Scripts/Evals/configs/pdf_outline_search_fixes_10.v1.json` and save the [five PDFs](../../Helper_Scripts/Evals/configs/pdf_outline_search_fixes_10.v1.json) as `ash.pdf`, `copyright.pdf`, `mold.pdf`, `hospice.pdf` and `hydro.pdf`. Run no more than two passes at once, and count refused requests separately from wrong answers. This panel is now for regression checks. Freeze new documents for a held-out test.

To repeat the [completed passages trial](PDF_COMPLETED_PASSAGES_REVIEW.md), set `BANK=Helper_Scripts/Evals/configs/pdf_completed_passages_10.v1.json` and save the [five PDFs](../../Helper_Scripts/Evals/configs/pdf_completed_passages_10.v1.json) as `sinkholes.pdf`, `leave.pdf`, `loan.pdf`, `sleep.pdf` and `vehicles.pdf`. For each summary, compare the claims proposed for the outline with the claims kept. This panel is now for regression checks. Freeze new documents for a held-out test.

To repeat the [wider search trial](PDF_SEARCH_POOL_REVIEW.md), set `BANK=Helper_Scripts/Evals/configs/pdf_search_pool_10.v1.json` and save the [five PDFs](../../Helper_Scripts/Evals/configs/pdf_search_pool_10.v1.json) as `radon.pdf`, `storms.pdf`, `terms.pdf`, `yellowstone.pdf` and `cyber.pdf`. Check whether each supplied passage ends in the middle of a sentence or list. This panel is now for regression checks. Freeze new documents for a held-out test.

To repeat the [sentence rewrite review](PDF_SENTENCE_REWRITE_REVIEW.md), set `BANK=Helper_Scripts/Evals/configs/pdf_sentence_rewrite_10.v1.json` and save the [five PDFs](../../Helper_Scripts/Evals/configs/pdf_sentence_rewrite_10.v1.json) as `animals.pdf`, `stones.pdf`, `hire.pdf`, `gifts.pdf` and `deposits.pdf`. Grade first answers and adopted revisions separately. Check every frozen fact against the text sent to the writer, because search missed one for five of these questions. This panel is now for regression checks. Freeze new documents for a held-out test.

To repeat the [claim coverage review](PDF_CLAIM_COVERAGE_REVIEW.md), set `BANK=Helper_Scripts/Evals/configs/pdf_claim_coverage_10.v1.json` and save the [five PDFs](../../Helper_Scripts/Evals/configs/pdf_claim_coverage_10.v1.json) as `solar.pdf`, `wells.pdf`, `eclipses.pdf`, `berries.pdf` and `bat.pdf`. Check each frozen fact against the retrieved text as well as the anchors, and check whether a fact appears only in a source heading. This panel is now for regression checks. Freeze new documents for a held-out test.

To repeat the [follow-up evidence review](PDF_FOLLOWUP_EVIDENCE_REVIEW.md), set `BANK=Helper_Scripts/Evals/configs/pdf_followup_evidence_10.v1.json` and save the [five PDFs](../../Helper_Scripts/Evals/configs/pdf_followup_evidence_10.v1.json) as `compost.pdf`, `hubble.pdf`, `monarch.pdf`, `hazard.pdf` and `thermal.pdf`. Reingest the originals to apply column ordering before indexing. Check both sides of each citation boundary and compare the outline, writer selection and cited text. This panel is now for regression checks. Freeze new documents for a held-out test.

For the [passage boundary review](PDF_CONTIGUOUS_EVIDENCE_REVIEW.md), use `BANK=Helper_Scripts/Evals/configs/pdf_contiguous_evidence_10.v1.json`. Save the [linked PDFs](../../Helper_Scripts/Evals/configs/pdf_contiguous_evidence_10.v1.json) as `cycle.pdf`, `energy.pdf`, `earth.pdf`, `tides.pdf` and `pioneers.pdf`. Compare the initial passages with the exact writer selection. Inspect the adjacent text at each missing fact, including a new sentence that continues the same subject. Keep this bank for regressions and freeze unseen documents for a new panel.

To repeat the [comparison and summary review](PDF_COMPARISON_ROLES_REVIEW.md), set `BANK=Helper_Scripts/Evals/configs/pdf_comparison_roles_10.v1.json`. Download the five URLs in the [bank](../../Helper_Scripts/Evals/configs/pdf_comparison_roles_10.v1.json) as `cloud.pdf`, `scrum.pdf`, `space.pdf`, `slides.pdf` and `water.pdf`. For each comparison, check the premise, actor and limits on each side against the passages sent to the writer. Score completeness separately from support and record prose length. For each summary, check which passages survived outline selection. Use different documents for a fresh evaluation.

To reproduce the [named table row review](PDF_NAMED_ROWS_REVIEW.md), use `BANK=Helper_Scripts/Evals/configs/pdf_named_rows_10.v1.json`. Download the five source URLs in the [bank](../../Helper_Scripts/Evals/configs/pdf_named_rows_10.v1.json) as `storage.pdf`, `aluminum.pdf`, `survey.pdf`, `prices.pdf` and `weather.pdf`. Compare each answer to the row and column labels in the original PDF, including the scale, status markers and notes. A matching number elsewhere on the page can produce an anchor hit. This bank is now for regression checks. For a new held-out run, freeze different sources and expected facts before looking at retrieval results.

For the [summary evidence review](PDF_SUMMARY_FOCUS_REVIEW.md), set `BANK=Helper_Scripts/Evals/configs/pdf_summary_focus_10.v1.json` in the example. Use stocks.pdf, visits.pdf, copper.pdf, safety.pdf and cyclone.pdf from the [frozen bank](../../Helper_Scripts/Evals/configs/pdf_summary_focus_10.v1.json). This panel is now a regression set. Check separate total and subgroup labels, including those either side of a page break. Compare the exact writer passages with the original PDF before grading a number or note.

For the [concise answers review](PDF_CONCISE_ANSWERS_REVIEW.md), substitute `BANK=Helper_Scripts/Evals/configs/pdf_concise_10.v1.json` below. Use acreage.pdf, brief.pdf, science.pdf, flight.pdf and storm.pdf from the [frozen bank](../../Helper_Scripts/Evals/configs/pdf_concise_10.v1.json). This bank is now a regression set. For a long table, inspect the header and final rows at their separate offsets. Compare the physical page with the actual writer evidence. Two tables can reuse a note number with different meanings, even when every search anchor matches.

To repeat the [structure and completeness review](PDF_STRUCTURE_AND_COMPLETENESS_REVIEW.md), substitute `BANK=Helper_Scripts/Evals/configs/pdf_structure_10.v1.json` below. Put flocks.pdf, survey.pdf, quake.pdf, courts.pdf and orchards.pdf in a new directory. Use the [publisher links and file digests](../../Helper_Scripts/Evals/configs/pdf_structure_10.v1.json) to identify each edition. Ingest the original PDFs again so the extractor can use character positions. Check the group label, units, cell value and attached note against the physical page and the writer’s passages. Use different PDFs for a fresh held-out test.

For the [scope and budget review](PDF_SCOPE_AND_BUDGET_REVIEW.md), use `BANK=Helper_Scripts/Evals/configs/pdf_scope_10.v1.json` in place of the first bank assignment below. Supply lakes.pdf, citrus.pdf, health.pdf, pilots.pdf and retail.pdf in their own directory. Check each file against the [bank](../../Helper_Scripts/Evals/configs/pdf_scope_10.v1.json) since other panels can reuse filenames. This panel is now a regression set. Check that the cited row includes its group label and that each definition belongs to the same table.

For the [table and comparison review](PDF_EVIDENCE_BOUNDARIES_REVIEW.md), set `BANK=Helper_Scripts/Evals/configs/pdf_boundaries_10.v1.json` in place of the first bank assignment below. Supply milk.pdf, survey.pdf, lighting.pdf, storm.pdf and food.pdf. This panel is now a regression set. Compare the last rows and each referenced note with the actual passages sent to the writer.

The [claim preservation review](PDF_CLAIM_PRESERVATION_REVIEW.md) used [pdf_coverage_10.v1.json](../../Helper_Scripts/Evals/configs/pdf_coverage_10.v1.json). For a regression run replace the first `BANK` assignment below with `BANK=Helper_Scripts/Evals/configs/pdf_coverage_10.v1.json` and use honey.pdf, health.pdf, wind.pdf, water.pdf and schools.pdf. For a new held-out run choose other documents before searching. Include at least one row near a table boundary and a qualification outside the main paragraph. Check actual rows, units and footnotes in the citable passages. A match in an attribution excerpt alone cannot support a factual claim.

The bank at `Helper_Scripts/Evals/configs/political_pdf_holdout.v1.json` records the source URL, file digest and question references for five public PDFs. Put copies named dnc.pdf, rnc.pdf, law.pdf, policy.pdf and report.pdf in one directory. Keep all run data outside git. The [first live review](PDF_REPEAT_REVIEW.md#five-pdf-transfer-test) used this bank on 17 December 2026. Subsequent runs on it measure regression. Freeze a different bank for another held-out assessment.

```bash
source .venv/bin/activate
umask 077
export PYTHONPATH="$PWD:$PWD/packages/tldw_profile_core/src:$PWD/apps/mcp-unified/src"
WORK=$(mktemp -d)
PDF_DIR="$WORK/pdfs"
mkdir "$PDF_DIR"
# Place the source PDFs there before continuing.
BANK=Helper_Scripts/Evals/configs/political_pdf_holdout.v1.json
python -m Helper_Scripts.Evals.pdf_corpus plan --bank "$BANK" --pdf-dir "$PDF_DIR"
```

For a new panel, save a spec like this in `$WORK/questions.json`. Add one document per PDF and at least one case per document. Use short alphanumeric IDs with optional underscores and hyphens. A case ID may recur across documents. Use one-based physical page numbers and name the PDF after the document ID, such as example.pdf. The expected facts are for reviewers.

```json
{"documents":[{"id":"example","cases":[{"id":"Q1","question":"What is the deadline?","pages":[1],"expected_source_facts":["Identify the date and any conditions."]}]}]}
```

```bash
python -m Helper_Scripts.Evals.pdf_corpus freeze --bank "$WORK/questions.json" --pdf-dir "$PDF_DIR" --out "$WORK/bank.json"
BANK="$WORK/bank.json"
```

Freeze before seeing model output. Keep the original bank with the run. A changed file or changed page extraction fails the plan. Check the source version and PyMuPDF version before creating a different bank. Scanned pages need a text layer.

## Bind and run

For each PDF, use the local server to upload the original with retention, chunking and embeddings enabled. Enroll the resulting media item once in a research workspace. Wait for text, FTS, vector and citation readiness in workspace source status. Check that the media navigation endpoint reports available with a version. Short PDFs without a recognized heading may need bookmarks. If you change the PDF, freeze a new bank and upload the revised file before running. Record the numeric media ID and workspace UUID. Copy `Helper_Scripts/Evals/configs/pdf_corpus_local.v1.json` to a private settings file and configure the model and local API origin. Set TLDW_API_KEY privately for local server authentication. Configure provider credentials on the server only. The verifier defaults to the answer model. Map every bank document ID in a private bindings file, for example `{"example":{"media_id":1,"workspace_id":"your-workspace-id"}}`.

```bash
# Save settings.json and bindings.json in $WORK. Plan is offline.
python -m Helper_Scripts.Evals.pdf_corpus plan --bank "$BANK" --pdf-dir "$PDF_DIR" --settings "$WORK/settings.json" --bindings "$WORK/bindings.json"
# This command sends model requests. Use a new private output directory.
python -m Helper_Scripts.Evals.pdf_corpus run --bank "$BANK" --pdf-dir "$PDF_DIR" --settings "$WORK/settings.json" --bindings "$WORK/bindings.json" --out "$WORK/trial" --execute
cp "$WORK/trial/review.json" "$WORK/grades.json"
# Fill in the grades on the copy before scoring.
python -m Helper_Scripts.Evals.pdf_corpus score --out "$WORK/trial" --grades "$WORK/grades.json" > "$WORK/scores.json"
```

Use the [Mandate rubric](MANDATE_15_REVIEW.md). Enter one five-digit score per original answer in the grades section. Keep the fingerprints. The digits cover factual accuracy, answer completeness, citation completeness, citation correctness and usability. Missing answers receive 00000. The last digit may be 1 only if all four preceding checks pass and explicit constraints are met.

## Three passes with short summaries

Read the [three-pass results and limitations](PDF_THREE_PASS_REVIEW.md) for the first use of this bank. Use [the ten cross-domain questions](../../Helper_Scripts/Evals/configs/pdf_cross_domain_10.v1.json) for a regression check on risk.pdf, postal.pdf, space.pdf, households.pdf and solar.pdf. Use different sources for the next held-out test. The first live review consumes a held-out panel. For a new bank, an optional `evidence_anchors` list on each question accepts short literal phrases from the designated pages. Freeze checks them before any search. Reference answers, anchor phrases and expected page numbers are for review only.

For the evidence selection and correction trial, set `brief_pipeline` to `true` at the top level of each private corpus settings file. A single-PDF config instead uses `qa.brief_pipeline`. Both require strict verification. The extra operations are off by default. With one generator and these ten questions, the plan allows ten answers, ten checks, five selection calls, at most five revisions and at most five revision checks. A check can use multiple provider calls.

The planner proposes verbatim spans for each actor, action and condition. The writer sees the original selected passages. If no valid plan survives, the original prompt runs with all the passages and the failed plan stays in the journal. After a complete check, a length, citation placement or support problem allows one separately recorded proposal. An incomplete receipt cannot authorize a rewrite. Never replace the first answer when scoring.

For a repeated trial, prepare separate settings for each model and use the same workspace bindings, retrieval parameters and verifier. Run the plan command for each settings file. Change the output directory on every run. Preserve exit codes and inspect journals before continuing if any result is missing. Keep the PDFs, models and questions fixed throughout. Report each run’s usable total, the questions that pass three times and those with mixed decisions. A prompt that changed after evidence selection belongs in a separate comparison from changes on identical writer inputs.

Read `anchor_hits.retrieved` and `anchor_hits.writer` in each review row in the order of `evidence_anchors`. Each match stays inside one passage, ignoring case and whitespace. Spans split across passages, different extraction of hyphens and equivalent wording can produce misses. Read the actual cited spans before deciding whether the required fact was available and whether the answer used it correctly.

## Audit the first attempt

A live run checks every document before generation. An incorrect original, missing navigation, failed hybrid vector check or invalid enrollment blocks the entire panel. Look at stderr and each document’s report. Exit 1 can also mean a missed page or failed verification after generation. Exit 2 signals invalid inputs or an interrupted operation. Do not automatically retry paid work. Rebuild a review from intact journals with the following command.

```bash
python -m Helper_Scripts.Evals.pdf_corpus review --out "$WORK/trial" > "$WORK/rebuilt.json"
```

Keep the original trial directory intact. A missing or corrupt journal needs investigation. Within a journal, questions without answers remain in the denominator. For each document, model and question, compare the answer with the expected facts, the actual passages under each cited ID and the original pages. Record a reason for each failed axis. Check dates, attribution, conditions, omissions and explicit constraints independently of automatic findings.

The summary counts questions per model. `pages_found` counts questions with every reference page retrieved. `clear_placement` counts answers with no placement warning. `all_supported` counts complete positive verification receipts. `unchecked` includes missing and incomplete decisions. The five reviewer totals stay null until scoring. Preserve the ungraded review separately for independent reviewers. Share only authorized PDFs, bank, review and scores through an approved private channel. The full trial can include local paths, original files, workspace IDs and provider responses.

## Rehearse with two synthetic documents

The review kit contains two practice PDFs. Copy `smoke-north.pdf` and `smoke-south.pdf` into `$PDF_DIR` as `north.pdf` and `south.pdf`. Select `smoke-bank.json` as BANK or practice freezing `smoke-questions.json`. The repeated Q1 ID is intentional. Expect two separate rows. North may open Monday only if funding is approved. South may open Friday only after inspection. Both dates are provisional. For a zero-cost walkthrough, compare the included smoke review, grades and scores. Fresh attempts require their own fingerprints.

On 17 December 2026 both answers cited only their own P1 and both passed all five review axes. Use these two cases to check document isolation.

## Diagnose an incomplete answer

Check the text behind each local ID against the original reference page. If the fact is absent, look for it in the retained canonical version. Compare its character range with every excerpt sent to generation. A page hit can include just the beginning or end of the page. Record separately whether extraction preserved the fact, retrieval reached the page, and the supplied text included the fact. A fully supported answer can still omit what the reader asked for.

## Compare writers on one fixed outline

See the [six-draft comparison and table replay](PDF_FIXED_BRIEF_REVIEW.md) for results and limitations. Use this procedure to measure variation after planning. Start from a private Mandate config and corpus settings as above with strict verification, retrieved context only, brief planning enabled and a **single** planner model. Use a new directory per experiment. The [table regression bank](../../Helper_Scripts/Evals/configs/pdf_tables_10.v1.json) uses mineral.pdf, storm.pdf, homes.pdf, economy.pdf and energy.pdf. For a held-out assessment, freeze different sources and questions before inspecting retrieval.

The two commands below perform real retrieval and paid planning. Each short question gets one planning request. They submit no drafts or verification requests. Use the same server, source versions and workspace bindings throughout. Set the local authentication variable named by the configs privately.

```bash
python -m Helper_Scripts.Evals.pdf_corpus outlines --config "$WORK/mandate-planner.json" --out "$WORK/mandate-outlines" --execute
python -m Helper_Scripts.Evals.pdf_corpus outlines --bank "$BANK" --pdf-dir "$PDF_DIR" --settings "$WORK/planner.json" --bindings "$WORK/bindings.json" --out "$WORK/panel-outlines" --execute
```

To reproduce the structure and completeness or scope and budget reviews, copy the `models`, `verification` and timeout settings from the corresponding [Mandate configurations](MANDATE_15_REVIEW.md#start-a-new-trial). Set `brief_pipeline` at the top level of each corpus settings file. Use the Luna settings for both outline preparations. Check the DeepSeek settings for an explicit `max_tokens` of 128000 before executing.

Keep the planning journals private. Do not edit the selected spans after reading answers. If preparation stops, inspect the operation journal for dispatched requests before starting another directory. Use the exported records from one successful preparation for **every** writer. For example, using jq with one config and one settings file per model,

```bash
for model in luna deepseek; do
  jq --slurpfile f "$WORK/mandate-outlines/frozen_briefs.json" '.qa.frozen_briefs = $f[0]' "$WORK/$model.json" > "$WORK/$model-fixed.json"
  jq --slurpfile f "$WORK/panel-outlines/frozen_briefs.json" '.frozen_briefs = $f[0]' "$WORK/$model-settings.json" > "$WORK/$model-fixed-settings.json"
done
```

Repeat the offline plan checks on the fixed files. Expect zero new planning calls. Count the initial planning cost separately. Run the [single PDF procedure](MANDATE_15_REVIEW.md) and the corpus commands above three times per writer with those files and six distinct output directories per panel. Use only one generator per run. Preserve all first attempts and any optional revisions separately.

The runner compares the source digest, workspace, case, question, full canonical passages including offsets and versions, and attribution context. It revalidates every outline span and checks the hash of the rebuilt writer messages. A mismatch stops the affected request before generation. A failure can follow earlier paid questions. Across passes compare `brief_writer_sha256` on the first QA events for each short question. Keep missing events visible. A shared outline can omit a fact on every run. Compare initial evidence, the outline and the selected writer passages before attributing omissions to prose generation.
