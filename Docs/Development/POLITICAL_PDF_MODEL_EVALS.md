# Repeatable political PDF model evaluations

Use `Helper_Scripts/Evals/run_political_pdf_eval.py` to compare models against the same PDF, frozen questions and saved retrieval evidence. It calls the existing Media, RAG, Chat and Workspace Jobs APIs; the report is generated offline. It reuses ingestion and never marks an output as human-approved.

Tracked by TASK-15505.11 and TASK-15505.18. Strict verification follows [ADR-152](../ADR/152-research-citation-bound-claims-verification.md) and the [strict Claims design](../Design/POLITICAL_PDF_STRICT_CLAIMS_2026_11_16.md). See the [design](../Design/POLITICAL_PDF_MODEL_EVALS_2026_11_15.md) for scope and architecture.

The [December 14 Luna walkthrough](POLITICAL_PDF_LUNA_CONDITIONS_20261214.md) separates citation locations, semantic verdicts and source review across two fresh runs. The [semantic scope follow-up](POLITICAL_PDF_LUNA_SEMANTIC_SCOPE_20261214.md) compares first-search page coverage and audits false approvals and rejections.

The [December 17 Luna walkthrough](POLITICAL_PDF_LUNA_CONTINUITY_20261217.md) compares three runs of the 186 controls and reports direct source checks. Use the [16 additional controls](../../Helper_Scripts/Evals/configs/political_pdf_continuity.v1.json) to test chapter locators, amounts, contributor boundaries, split citations and rebuttals separately.

The [actor and scope review](POLITICAL_PDF_LUNA_ROLES_20261217.md) follows up on eight disputed claims. To run the [28 paired cases](../../Helper_Scripts/Evals/configs/political_pdf_roles.v1.json), set `verification_regressions.path` to that file and `verification_regressions.sha256` to `29114a2b409ccd7f5bb74ded854bf773d0778116dea323e263f097c6c75d039d`. Run `source,verification_regressions` in a fresh run directory per model. Report approval of supported examples and rejection of distorted examples separately. These labels await human review.

The [December 20 v37 walkthrough](POLITICAL_PDF_LUNA_V37_20261220.md) reports one fresh run across all 230 controls, recovery after a server interruption, and a source review of 98 findings. It distinguishes matching citation locations from support for the associated statements.

The [quantity and repeated QA cases](../../Helper_Scripts/Evals/configs/political_pdf_quantities_qa.v1.json) add a separate panel of 20 cases. Set `verification_regressions.path` to that file and `verification_regressions.sha256` to `58ef61fbcef887914c08dcae6f3b6bf1130b23033414de3abddfa3663b0df3fb`. Run `source,verification_regressions` in a fresh directory. Report these ten pairs separately from the frozen 230. Each pair uses an identical passage for a supported statement and a distortion. Four cases repeat the statement in answer and evidence-row form, giving 24 findings. Labels await human review.

In strict verification, `duplicate_groups` counts statements repeated with the same ordered passage IDs within one answer. A terminal period and spacing before the citations can differ. Check `conflicting_groups` for disagreements. Any conflicting group invalidates the receipt in the evaluation. Identical rejections still count as consistent, so also inspect whether the evidence supports each rejected statement. Review incomplete checks separately.

The [v38 cold walkthrough and v39 follow-up](POLITICAL_PDF_LUNA_V38_20261220.md) also exercise [four compound dollar cases](../../Helper_Scripts/Evals/configs/political_pdf_compound_dollars.v1.json). Use that fixture with digest `b264b874238b353bd473ac6300b84f076c4280da6c755d3b52f492e0746fcb0e` in a separate run. It covers the scale appearing in the generated claim or the original title. Keep the acceptance and rejection counts separate from the 230 frozen cases and the 20 quantity and duplicate checks.

The [policy choices fixture](../../Helper_Scripts/Evals/configs/political_pdf_policy_choices.v1.json) has SHA-256 `d8dd7dda73aed68c995894513adf11ff5f64470b0e7bd2999c900a1e08f18e39`. Run it separately with `--stages source,verification_regressions`. Its six pairs hold the passage constant while changing the object of a choice, the party under an obligation or the scope of a restriction. The labels are provisional. The original 230 controls stay fixed.

Run the [audit and representation fixture](../../Helper_Scripts/Evals/configs/political_pdf_policy_objects.v1.json) separately with SHA-256 `500b88986effebe3259b35cb71ec64d168f069f4213468d2b7235b09dd92e257`. Its three pairs distinguish an audit target from its reporting channel and test the scope of representation duties on both Labor answer routes. They share evidence with prior cases, so score them as regression checks only.

The [program purpose fixture](../../Helper_Scripts/Evals/configs/political_pdf_program_purpose.v1.json) has SHA-256 `a0ba6a8f80f17016108b71314e688ece16a41a444345d45bc65501ae3e99c924`. Run its two pairs separately on the same PDF. They test whether each QA route preserves a program’s aim when a relative clause would imply an achieved result.

For a fresh run, omit saved job and artifact IDs. Each section, extraction or overview can use up to six extra verification windows in the same job. Each window checkpoints the draft, keeps terminal decisions and retries only incomplete judgments on unchanged inputs. Recovery stops at a rate limit, loss of progress, cancellation or the cap. Count any subsequent manual resumes separately. A completed generation can still need source review. In synchronous QA, an invalid or truncated judgment gets one extra attempt inside the original deadline. Duplicate statements with the same ordered citations share that attempt.

Track writer retries separately. If an extraction returns a malformed evidence item, the job requests one replacement for that portion using the same source passages. The replacement has to pass the original evidence checks. A second failure keeps the portion incomplete. Unknown passage IDs, provider refusals and missing support never become approvals through this retry.

## Prepare a local configuration

Run commands from the repository root with the project's installed environment:

```bash
source .venv/bin/activate
mkdir -p .tmp/political-evals
cp Helper_Scripts/Evals/configs/political_pdf_eval.v1.json .tmp/political-evals/config.json
```

Edit the copied [sample configuration](../../Helper_Scripts/Evals/configs/political_pdf_eval.v1.json). Its example Media ID is a placeholder, not an instruction to adopt that item.

| Setting | What to supply |
| --- | --- |
| `api.base_url` | Your local application origin; default `http://127.0.0.1:8000`. Only credential-free loopback HTTP(S) origins are accepted. |
| `api.api_key_env` or `api.jwt_env` | The **name** of an environment variable containing application authentication. Populate it through your shell or CI secret store; never put its value in JSON. |
| `source.path`, `source.sha256`, `source.pdf_pages` | The original PDF and its frozen identity. The sample matches the supplied 922-page fixture. |
| `source.media_id` | An existing Media item owned by the authenticated account and containing that exact original PDF. The runner does not upload or guess an item. |
| `cases` | The frozen [case fixture](../../tldw_Server_API/tests/Research_Workspace/fixtures/political_pdf_claim_cases.json). Optional `case_ids` selects a nonempty subset. |
| `models` | A list of unique `key`, exact `provider` and `model` IDs, and `max_tokens` values. Optional controls are `temperature`, `top_p` and QA-only `reasoning_effort`. |
| `retrieval` | `modes`: `text`, `vector`, and/or `hybrid`; `top_k`; and `hybrid_alpha`. Required embeddings/indexes must already be available on the server. Vector and hybrid modes also embed each question there; if the server uses a paid embedding provider, those calls are not part of the plan's paid counts. |
| `workspace_id` | An existing owned workspace with the exact Media item enrolled; required for strict QA and fixed verification regressions as well as summaries. |
| `verification.required` | The sample enables strict QA and saved-summary report checks. Omit this additive setting only to reproduce the legacy unverified runner mode in a new run. |
| `verification.provider`, `verification.model` | Optional pair selecting the QA/regression verifier; otherwise each matrix entry supplies both. Summary Jobs use their own recorded generation provider/model for verification. |
| `verification_regressions.path`, `.sha256` | The frozen [v6 fixed-claim fixture](../../Helper_Scripts/Evals/configs/political_pdf_verification_regressions.v6.json) and its exact file hash. It preserves all 17 v5 controls and adds four pairs for actor, condition and scope checks. It is only submitted when the explicit regression stage is selected. |
| `qa.contexts` | `reference_pages`, `retrieved`, or both. `qa.retrieval_mode` must be in the configured retrieval modes. |

Paths in the config resolve from the current working directory, not the config file's directory. Model and case keys use letters, digits, `_`, `-` and `.`. Add one model entry per comparison candidate; each receives the selected question/context matrix. Use exact IDs supported by your configured server. Provider credentials stay in server configuration.

The fixture holds questions, physical PDF pages, extracted-page SHA-256 fingerprints and expected source facts. Planning validates the PDF hash, page count and selected page fingerprints. Expected facts stay in the review evidence; they are not included in generation prompts. QA uses the production section-extraction prompt and saves its request/response locally with `save_to_db: false`.

This runner currently requires a Unix-like environment because it uses `fcntl` file locking and `O_NOFOLLOW`. Use Linux, macOS or a suitable WSL environment; native Windows is not supported.

## Plan, run and report

Planning is offline: it validates local inputs and prints the resolved identity and potential QA/job counts. It does not verify credentials or model access.

```bash
python Helper_Scripts/Evals/run_political_pdf_eval.py plan \
  --config .tmp/political-evals/config.json
```

The default execution stages are `source,retrieval`. QA and summary generation require explicit stage selection. Review the plan before adding generation stages:

```bash
python Helper_Scripts/Evals/run_political_pdf_eval.py run \
  --config .tmp/political-evals/config.json \
  --run-dir .tmp/political-evals/run-a \
  --stages source,retrieval,qa --execute
```

`run` requires a new run identity and `--execute`; it refuses an existing manifest. Every non-pack workflow verifies the retained server PDF and navigation identity before generation. Retrieval disables generation and model-driven query enhancements. Retrieved QA reuses the saved selected retrieval mode; strict reference-page QA clips the corresponding physical pages from the owned canonical Media version using its hash-bound page map. Retrieved passages must exactly match that same frozen source, by valid offsets or a unique literal substring. Mismatched or ambiguous evidence stops before generation; no whitespace or HTML normalization is applied. Legacy QA without `verification.required` retains its earlier PDF-extraction behavior. Results remain separate by model, case and context.

Retrieval uses chunk-level FTS with late chunking disabled. QA rejects empty context or context over the production limit of 24,000 characters before making a paid request. To reduce retrieved context, lower `retrieval.top_k` in a new configuration/run; evidence is not silently truncated.

Regenerate reports without a server, credentials or the original checkout revision:

```bash
python Helper_Scripts/Evals/run_political_pdf_eval.py report \
  --run-dir .tmp/political-evals/run-a
```

Use a fixed, preferably clean checkout for comparable runs. `manifest.json` freezes resolved configuration, source/fixture hashes, selected cases and Git `HEAD`; the Git SHA does not fingerprint uncommitted edits. `resume` refuses changed configuration, paths, source, fixture or revision. Use a new run directory for a changed matrix or code revision, preserving the old run.

The recorded revision describes the runner checkout; it does not attest an already-running API or Jobs worker. Start the application and relevant workers from the intended revision before a live comparison, keep their code fixed through the run, and record a separate deployment/image identity when applicable. Restarting only the CLI does not reload a worker's imported code.

### Fail CI on missed reference pages

After a retrieval run, check the saved first attempts offline. This example requires every frozen question to find all its reference pages in both text and hybrid modes.

```bash
python -m Helper_Scripts.Evals.run_political_pdf_eval report \
  --run-dir "$RUN_DIR" --require-pages text --require-pages hybrid
```

Each requested mode must be present. A skipped search, failed search, source mismatch or missing page returns exit code 1. Retries leave the first result intact. Add `--require-pages vector` to enforce the same requirement for vector search. Without the flags, `report` still writes `first_attempt_page_misses` in `report.json`. An unrun mode in the configured matrix lists every case as missing. Inspect the saved excerpts as well. A result can reach the intended page without containing the passage that answers the question.

## Strict QA and fixed verifier regressions

With `verification.required: true`, `--stages qa` also submits each saved answer to `/research-workspace/citations/verify`. The server resolves the enrolled source and checks exact quoted passages. The original structured generation response remains unchanged. The runner verifies a separate text rendering: unchanged summary, then each claim with its literal author, interpretation and limitations fields and the actual returned passage IDs. It requests inline summary citations but never inserts missing ones afterward; an uncited summary remains an uncovered finding.

The runner also sends the question. The checker then reads each claim as part of an answer to it, so a limit the question sets does not have to be repeated in every sentence. The question is not evidence, and a fact found only there is still unsupported. The checker does not see the rest of the answer, so an earlier sentence cannot excuse a limit that a later one drops.

To test the verifier independently of fresh generation, explicitly select the optional fixed-claim stage:

```bash
python Helper_Scripts/Evals/run_political_pdf_eval.py run \
  --config .tmp/political-evals/config.json \
  --run-dir .tmp/political-evals/verification-controls-a \
  --stages source,verification_regressions --execute
```

The original eight controls include supported and deliberately incorrect claims about NGI procurement, Financial endnote 53, a CFPB condition, Khan's reported position, a wrong citation and an uncited statement. Their exact excerpts must resolve uniquely in the canonical source. Expected statuses are source-audited agent expectations, with human decisions explicitly null; this is a regression suite, not a calibrated accuracy benchmark. A negative control passes its regression expectation when the verifier rejects the unsupported claim, while its claim-support result remains false. Raw requests, reports and failed first attempts remain saved. The fixture hash participates in run identity and resume validation; changing a claim or quote requires a new config/hash/run.

The v4 fixture retains the original eight controls and four Financial footnote controls. Three further cases preserve a wrongly accepted mixed-contributor claim from R04, pair the same passages with their correct separate contributors, and check a supported Hazelton attribution. V1–v3 and their first results remain unchanged. These development cases do not qualify performance on untouched documents.

The additive [v5 fixture](../../Helper_Scripts/Evals/configs/political_pdf_verification_regressions.v5.json) preserves all 15 v4 cases and adds a pair from completed Job 60's overview: the observed statement that note 53's attribution/context is unclear, and a corrected statement identifying its verified link to Bowes's CFPB contribution while declining to claim personal note authorship or endorsement. The model accepted the original wording; source review records a false-acceptance candidate, not an accuracy score. Only the original E citation tokens are reversibly remapped to the fixture's P IDs; prose and exact passages are preserved. The [design and provenance record](../Design/2026-11-17-observed-note-context-regressions.md) describes the source spans and offline checks.

To include these development controls, use a **new copied configuration and run directory** with this fixture identity; leave existing runs and their v4 configuration unchanged:

```json
"verification_regressions": {
  "path": "Helper_Scripts/Evals/configs/political_pdf_verification_regressions.v5.json",
  "sha256": "d846e28a43cd00d376e74ccb6eaa6520641fa3f4fe867292b0b98995a259ee82"
}
```

Plan first, then explicitly select `source,verification_regressions --execute` as above when a provider run is intended. V5 has 17 fixed cases per selected model. Adding the fixture makes no provider calls, changes no judge prompt, and does not establish that the observed model error is repaired. Both new expected outcomes remain agent-reviewed development expectations with human review pending.

Strict QA and workspace chat request contributor headings from `POST /api/v1/research-workspace/citations/context` before generation. This operation makes no model calls. It accepts the same workspace and evidence locators as verification, without the answer or model. The server returns literal heading excerpts grouped by passage ID. Unresolved, stale, cross-contribution and shared-reference ranges cannot supply a byline. The verifier resolves the passages again independently. A heading supplies attribution only. The CLI uses a structured extraction prompt and the browser uses the conversational RAG template.

Use a fresh run directory after upgrading. Inspect the retained `qa-headings` requests and responses for missing bylines before judging authorship. The strict runner stops if the context request fails. Interactive chat can continue on an older server with a caution about missing attribution. Account changes abort the request. A valid empty response means that no verified heading was available.

Protocol v25 keeps the 16,000-character passage budget for QA and single passages. For a contiguous group of server-resolved extraction spans from one section, it can share unused context space across passages. The combined budget for text, context and citation bindings remains 32,000 characters per unit. Larger inputs stay unchecked. No passage is clipped.

Complex summaries can require a second blind review of the same evidence and a third assessment if the first two disagree on approval. Each assessment uses the same model and strict checks. A missing decision leaves verification incomplete. Include the extra provider calls when budgeting a run.

Preserve the first checkpoint when retrying an incomplete job. The verifier uses the existing tabulated projection for contiguous extraction spans before trying a shared table of references. This keeps earlier evidence digests stable. Across gaps, each ID retains its own offsets and notes. An explicit provider response that the balance is spent stops new model calls for the rest of that section-summary job. Restore the balance and resume the saved job. Ordinary rate limits do not set this flag. Separate requests and eval processes have their own lifetimes. See the [December 16 recovery audit](POLITICAL_PDF_LUNA_RECOVERY_20261216.md).

Planning reports potential endpoint-request counts, not billable provider-call counts. Each check may evaluate multiple cited text units, and uncited or unresolvable units may require no provider call. Shared verification limits can leave units explicitly uncovered. Provider usage is unavailable unless the public response exposes it; do not infer zero usage from its absence.

### Measure repeated answers

Use a fresh QA run with strict verification and the original PDF. Select the same questions or a smaller set in a second config. Run both with `--stages source,qa`, each in a new directory. Keep the same owned source, model, prompts and verification settings. Each run performs fresh retrieval, generation and verification.

```bash
python -m Helper_Scripts.Evals.qa_stability .tmp/political-evals/first .tmp/political-evals/repeat
```

The command compares first attempts. A copied ledger is rejected. The result separates changes in the request or returned model from changes in the strict support decision. Incomplete pairs stay out of the agreement denominator. Exit status is nonzero for input changes, incomplete checks or changed decisions. Review factual quality and omitted details separately. Two different answers can both pass or both fail.

For the 15-question paired pilot, repeat R02, R03, H01, H06, X01 and S01 separately. Keep first-attempt grades intact. Strict QA now orders retrieved fragments from one verified source by their offsets and removes overlapping text before assigning passage IDs. It does not add intervening text. Check the original retrieval receipt when investigating omissions.

The [sentence and scope controls](../../Helper_Scripts/Evals/configs/political_pdf_sentence_scope.v1.json) add four pairs for advisory roles, joint conditions, strength of support and the object of a claim. Run them with `verification_regressions` as below. The labels are provisional and require independent review.

### Check decision consistency

The [factual precision fixture](../../Helper_Scripts/Evals/configs/political_pdf_precision_roles.v1.json) pairs six supported readings with six overstatements about the same passages. It tests which metric was compared, who acts, who coordinates, who receives residual funds, what triggers an action and how far a negative finding extends. The labels are provisional. To run it twice without regenerating answers, use the procedure below with path `Helper_Scripts/Evals/configs/political_pdf_precision_roles.v1.json` and SHA-256 `5ce6088ecd219b4d339d9d4d22094aa0062b02a572970a3276c8d4bf58f369a2`. Run `qa_stability` separately for answer variation. A changed answer can cause a different verdict even when the verifier consistently applies the same rule.

The [recovery fixture](../../Helper_Scripts/Evals/configs/political_pdf_recovery.v1.json) exercises repeated permission clauses, chapter locators, numeric changes, initials, rebuttals, conditional proposals, unnamed funds and comparisons across two writers. To test it, use the two-run procedure below with path `Helper_Scripts/Evals/configs/political_pdf_recovery.v1.json` and SHA-256 `43d6a4c6378ec0b77040866b57b897d6aee91cffa7eab7e841d73e5c67766cc7`. Evaluate both sides of every pair. A stable but wrong answer still fails its frozen expectation.

The [consistency fixture](../../Helper_Scripts/Evals/configs/political_pdf_consistency.v1.json) has six pairs of statements. The citation is identical within each pair. The wording changes the decision maker, eligible group, force of a recommendation, duration, audit target or workforce criterion. These are provisional source judgments. Keep the original controls and held-out labels for comparison.

Set the following field in a copy of your local configuration. Use one verifier per comparison and keep the same upload and source revision for both attempts.

```json
"verification_regressions": {
  "path": "Helper_Scripts/Evals/configs/political_pdf_consistency.v1.json",
  "sha256": "00f0160d61e67b90bdc92a7f9ded2dd54c0e617d874b56f445ae7ec265ed86fa"
}
```

Both runs below incur provider calls. Give them fresh directories. The shell retains either run's failure status while still collecting the second observation.

```bash
result=0
for run in first second; do
  python -m Helper_Scripts.Evals.run_political_pdf_eval run \
    --config .tmp/political-evals/consistency.json \
    --run-dir ".tmp/political-evals/$run" \
    --stages source,verification_regressions --execute || result=1
done
python -m Helper_Scripts.Evals.claims_consistency \
  .tmp/political-evals/first .tmp/political-evals/second || result=1
exit "$result"
```

The offline comparison checks first attempts only. It rejects different fixtures, submitted inputs, missing cases and shared first attempts. It exits nonzero if an approval changes, a pair is incomplete, or both decisions agree on the wrong approval. `first_errors` and `second_errors` separate false approvals from false rejections against the fixture. `stable_errors` lists the mistakes shared by both runs. Unfinished checks contribute no verdict. A change between rejection labels is reported separately. Keep both individual reports to inspect the exact labels and reasons. The comparison sees the client request, so record the running server revision and provider settings separately. A model change or a server update between calls makes this a comparison of configurations.

## Summaries and existing jobs

For a fresh comparison, wait for the upload and background indexing to finish. Read navigation again before selecting sections. A background change to the Media version can make an earlier selection stale. Use a new workspace and output job, preserve first attempts and record any recovery separately.

The chapter writer receives the original passages behind the selected claims. If the source material is too large for one request, the first draft chooses topics and subsequent calls edit groups of cited sentences against their own sources. These calls can increase runtime. A split proposal keeps its qualifying passages together. A group that cannot fit even by itself produces a visible synthesis error. A completed chapter is retained on retry.

Chapter edits render footnote links as rows with shared column names. The editor budgets up to 8,000 additional characters for the actual attribution context, with a 32,000-character ceiling including system instructions and citation IDs. Original passage text remains capped at 24,000 characters. If a draft pools multiple independent points into one oversized citation group, the writer gets one attempt to separate the points before editing starts. A single oversized point still fails without trimming its qualifications. Overview, Q&A and Claims limits are unchanged.

For `--stages summary`, set `workspace_id` and explicit `summary.sections`. Each section requires the workspace `source_id`, navigation `node_id` and `navigation_version` from the owned source. Do not infer these identities from titles. The sample leaves the workspace and selected sections empty so it cannot guess a summary scope.

`summary.artifact_type` defaults to `summary`. Configure the instruction and generation settings before the run; model-level generation settings override matching summary defaults. The public Jobs interface cannot represent explicit `reasoning_effort`, so a summary stage rejects a model entry containing it before submission. Use a separate default-reasoning summary config if QA needs an explicit effort.

```bash
python Helper_Scripts/Evals/run_political_pdf_eval.py resume \
  --config .tmp/political-evals/config.json \
  --run-dir .tmp/political-evals/run-a \
  --stages summary --execute
```

Set summary configuration **before** creating `run-a`, even if the first invocation only runs QA. Otherwise, use a new run directory for the changed config.

Without adoption, each configured model submits a distinct output job. To inspect an existing job instead, set `summary.job_ids` to a mapping from a configured model key to its positive existing job ID before planning. The runner verifies the artifact type and configured provider/model/settings/section scope, then polls and reads back the artifact without a new submission. An incompatible job is rejected.

### Re-evaluate an overview from its saved chapters

A new intentional generation can resume the existing artifact through the public output Job endpoint. Run against an isolated copy when retaining the original server artifact matters. The worker reuses matching saved chapters and terminal checks and recomputes the overview when its inputs change. Changing the section selection, source content or generation settings can invalidate the checkpoint. Repeating the same inputs can reuse the overview too.

Start with the config from the original single-model run's `manifest.json`. Supply the isolated API origin, the owned workspace ID and the saved artifact ID from the original terminal response. Keep the model key, generation settings, instruction, PDF and ordered section selections from that manifest. In the example, replace the two quoted placeholders with those IDs and edit the loopback origin if needed. If the PDF or case fixture moved, also update their paths to the same files.

```bash
source .venv/bin/activate
mkdir -p .tmp/political-evals
jq --arg origin 'http://127.0.0.1:8000' \
   --arg workspace 'OWNED-WORKSPACE-ID' --arg artifact 'SAVED-ARTIFACT-ID' \
   '.config | .api.base_url = $origin | .workspace_id = $workspace |
    del(.summary.job_ids) | .summary.resume_artifact_ids = {(.models[0].key): $artifact} |
    .verification.required = true' \
   /path/to/original-run/manifest.json > .tmp/political-evals/overview.json
python -m Helper_Scripts.Evals.run_political_pdf_eval run \
  --config .tmp/political-evals/overview.json --run-dir .tmp/political-evals/overview-run \
  --stages summary --execute
```

Each key in `summary.resume_artifact_ids` names a configured model and maps to a distinct artifact ID. The same key cannot also appear in `summary.job_ids`. The first POST, polls, terminal result, source evidence and strict report stay in the run directory.

### Check retry stability offline

Save the original terminal job JSON before resuming its artifact. After the second job finishes, compare the two saved responses (raw jobs or runner envelopes with a `body` key).

```bash
python -m Helper_Scripts.Evals.run_political_pdf_eval compare-retry \
  --before original-job.json --after resumed-job.json
```

This checks every portion, chapter and overview. Completed decisions, their explanations, uncited findings and unchanged input limits must remain identical. The worker schedules only errors and unfinished findings when the draft, evidence, parsed units, model and verification settings still match. A failed retry leaves prior decisions intact. A changed input requires fresh verification. Q&A requests have no saved job checkpoint.

Exit 0 means all eligible gaps were evaluated and all terminal findings stayed identical. Exit 1 means a terminal finding changed or a gap remains. Exit 2 means the snapshots cannot be compared, for example after regenerating the draft or changing models. Check `eligible` before interpreting a pass with zero retries. A resolved gap can be a rejection, and a stable decision can still be wrong. Score citation support and review disputed findings separately.

When the first job finished with a **failed artifact**, use `--prior-sections-only` with that snapshot and the fully recovered job. This compares all previously completed portions and chapters, including saved portions inside a failed chapter. It excludes the overview and new reports and lists them under `excluded_reports`. The recovered job must contain intact reports throughout. A missing receipt on a completed portion, another failed artifact or a stale job ID still fails the comparison. Run the ordinary summary evaluation on the recovered job to check the new material.

For the eight Job 61 overview regression controls, use the same PDF, owned workspace and verifier. This command derives the fixture fingerprint from the checked-out bytes. Each negative has a paired correction for passage boundaries, a citation swap, policy modality or an omitted opposing rationale. [Overview control fixture](../../Helper_Scripts/Evals/configs/political_pdf_overview_regressions.v1.json)

To check compound claims, shared units and qualifying conditions, substitute [political_pdf_conditions_units.v1.json](../../Helper_Scripts/Evals/configs/political_pdf_conditions_units.v1.json) in the command below. Use a new run directory. The ten pairs keep passages fixed while changing the reported court decision, the office’s authority, dollar scale, scenario columns, deadline event, regulatory limit or strength of a proposed requirement. The numeric guard handles an explicit dollar scale in a Markdown row. The judge still has to match each value to its column. These are development controls derived from earlier errors. Their labels await human review.

The `propositions-v15` protocol invalidates prior summary verification decisions when resuming an older draft. For an uncached end-to-end run, reimport the PDF in fresh storage and omit both job and resume artifact IDs. Compare retries only within that new run.

To check contributor attribution and compound claims, substitute [political_pdf_contributor_recovery.v1.json](../../Helper_Scripts/Evals/configs/political_pdf_contributor_recovery.v1.json) for the fixture below and use a fresh run directory. The four pairs keep the evidence fixed while varying the byline, pooled attribution, a second statement or the object of a recommendation. These are agent-reviewed development cases pending human review. To exercise chapter recovery deterministically, run `python -m pytest tldw_Server_API/tests/Research_Workspace/test_section_summary_jobs.py -k unknown_chapter_id`. The test injects an invented ID and checks successful repair, a second invented ID and a retry without citations. A live run may never trigger that branch. Run the same test file with `-k retries_only_the_group` to check a different failure. When a complete overview draft loses chapter coverage during editing, only a group whose original evidence spans all missing chapters is eligible for one retry. A replacement must restore full coverage. A second omission leaves the original incomplete edit visible for review.

```bash
fixture=Helper_Scripts/Evals/configs/political_pdf_overview_regressions.v1.json
jq --arg fixture "$fixture" --arg sha "$(shasum -a 256 "$fixture" | cut -d' ' -f1)" \
   'del(.summary) | .verification_regressions = {path: $fixture, sha256: $sha}' \
   .tmp/political-evals/overview.json > .tmp/political-evals/overview-controls.json
python -m Helper_Scripts.Evals.run_political_pdf_eval run \
  --config .tmp/political-evals/overview-controls.json --run-dir .tmp/political-evals/overview-control-run \
  --stages verification_regressions --execute
```

`summary.wait_seconds` defaults to `3600` and accepts integers from `1` to `86400`. Polls wait up to 15 seconds, bounded by the remaining wait time. Reaching the wait deadline records `pending` and returns a nonzero exit; it does not cancel the server job. Resume with the same config to continue polling its saved ID without another POST.

Every poll retains its full response, so large artifacts and long jobs can consume substantial disk space even at this interval. Allow room for the evidence; interrupting CLI polling does not cancel the server job.

With strict verification required, each saved extraction batch, chapter and overview must have a receipt bound to its actual text and cited evidence. Report coverage includes all selected portions and chapters, including missing checks. Generation completion and structural scope/span/readback success remain visible separately; unsupported, unverified or missing reports keep the strict check unsuccessful.

Each summary in `semantic-review.json` records `overview_attempt_status`. A completed job can produce a verifiable overview even when some chapters failed. The report leaves an attempt's overview unscored if the job stopped before the overview, synthesis failed, or the saved response cannot link the artifact to the completed job. Any saved draft, receipt and reviewer decisions remain available for inspection. Receipt validity describes the saved text and does not establish that the job generated new text.

Terminal summary results, including failures and partial evidence, are retained on resume. The runner rejects `--retry-operation` for a known summary job, whether running or terminal. Resume its recorded job or use a new run directory for a new intentional generation.

To review or export CLI-created outputs in an already-open browser, choose **Workspaces → Manage server Workspaces → Open** for the same workspace. This reopens its canonical server state. A reload of the generic Research Workspace page can retain its older local artifact list, and Complete Pack exports that local list. Resolve any unsaved-work warning before reopening; verify that the new output is visible before exporting.

## Resume and explicit retries

```bash
python Helper_Scripts/Evals/run_political_pdf_eval.py resume \
  --config .tmp/political-evals/config.json \
  --run-dir .tmp/political-evals/run-a \
  --stages source,retrieval,qa --execute
```

Completed operations reuse saved evidence. Recorded failures also remain saved until an explicit supported retry is requested. A started attempt without a finish, or an uncertain POST outcome, blocks automatic resubmission. Inspect `attempts.jsonl` and reconcile the server's state first: a timeout does not prove that paid work never ran. If a summary job exists, its verified ID can be adopted in a separately configured run while retaining the uncertain run as evidence.

After deciding that another request is appropriate, use the exact ordinary operation ID from the ledger. For example, if the copied config has model key `candidate-a`:

```bash
python Helper_Scripts/Evals/run_political_pdf_eval.py resume \
  --config .tmp/political-evals/config.json \
  --run-dir .tmp/political-evals/run-a \
  --stages qa --execute \
  --retry-operation 'qa:candidate-a:R01:reference_pages'
```

The flag creates another immutable attempt and can incur another provider call. It never erases the first failure. Repeat the flag for additional reviewed operation IDs; do not edit the ledger to manufacture success. Steps that use the retried result, such as the check of an answer, run again as new attempts and can also incur provider calls. The ledger records a SHA-256 of every evidence file, and a changed file is refused. One process holds the run-directory lock at a time.

CLI exit codes are `0` when requested operations are recorded as completed, `1` for returned non-completed outcomes such as failure, unknown or pending, and `2` for validation/unsafe-resume errors. An HTTP 200 alone is not a pass: strict QA/summary checks require supported complete reports, and fixed regressions require their explicit expected statuses. Structural validity, automated support and human acceptance remain separate; inspect all three. Negative regression controls can succeed while correctly reporting an unsupported claim. `report` returning `0` means report generation succeeded.

### Recover unfinished answer and control checks

Use the journal from a trusted local run. The offline command lists how many findings are eligible. Choose the new config for a workspace with the same PDF, source text and verifier. The paired pilot uses one configured model. Repeat `--previous` to include a separate controls journal.

```bash
python -m Helper_Scripts.Evals.recover_political_pdf_checks \
  --config "$CONFIG" --previous "$PILOT/native/1" --previous "$PILOT/controls" \
  --output "$PILOT/recovery"
```

Add `--execute` for a live run. The command verifies the source fingerprint and quote offsets before sending any claim. It submits only findings marked `error` or `not_checked`. Within one original answer, repeated copies with identical wording and ordered passage IDs share one retry. The journal records all original IDs in `prior_finding_ids` and retains `prior_finding` for the first copy. For older journals with no list, the result applies only to `prior_finding`.

The command stops on an incomplete result. After resolving the provider issue, add `--resume` to the same command with `--execute`. Completed verdicts are reused, and a check that got an HTTP error is sent again. A pre-upgrade retry journal with separately submitted duplicates has a different input fingerprint. Use a new output directory for the grouped recheck. Reconcile unknown HTTP outcomes in the original runner separately. Keep recovery results separate from first-attempt scores because the surrounding answer context differs.

The eight [attribution and conditions controls](../../Helper_Scripts/Evals/configs/political_pdf_attribution_conditions.v1.json) cover contributor identity, what a trend indicates, the scope of a disagreement and limits on authority. They use the existing `verification_regressions` stage. Each positive and negative pair shares its exact source passage. The labels await human review.

## Validate a supplied research pack

Add `pack.path` and its whole-file `pack.sha256` to the config before creating the run. Then explicitly select `--stages pack` with `run` or `resume` and `--execute`. This stage inspects a local supplied archive; it does not create, upload or restore one.

Validation checks the ZIP inventory, required entries, byte counts, hashes and original PDF against the frozen source. For section reports, compare `expected_offline_sections` with `linked_offline_sections`. Each saved section needs a link from its own report to a nonempty HTML file. A withheld report fails this check even if the backup is intact. Browser rendering and cross-server restore still need separate tests.

## Read the evidence

| Output | Contents |
| --- | --- |
| `manifest.json` | Frozen resolved configuration and source/fixture/revision identity. |
| `attempts.jsonl` | Append-only started/finished records, operation IDs, all attempts, outcomes, timings and checks. |
| `evidence/` | Immutable requests, response envelopes and retained binary artifacts. |
| `report.json` | Every attempt plus first/latest outcomes, per-model operation counts, structural metrics, strict receipt integrity/coverage/verdicts, regression expectations and available usage/identity. |
| `report.md` | Compact comparison with failures, pending outcomes, citation/page checks, summary verification coverage and fixed-regression outcomes. Each summary attempt shows how many overview units the verifier supported out of all units. A missing, stale or invalid receipt displays “unavailable.” If synthesis failed, the saved draft remains inspectable and the overview displays “unscored (synthesis failed).” |
| `semantic-review.json` | Frozen expected facts, physical pages, evidence paths and operation-level labels, plus exact per-finding review records with separate nullable agent and human decisions. |

Retrieval coverage uses the frozen expected physical-page set as its denominator. Source scope, pipeline errors and overbroad returned ranges are separate diagnostics. QA checks output shape, supplied passage IDs, finish reason/truncation and returned model identity; token counts are reported only when present and valid. Missing usage is **unavailable**, not zero.

Summary checks retain section/portion completion and failure counts, selected-scope and exact evidence-span validation, and artifact readback. Overview coverage separately counts completed chapters with registered citations attached to prose in the overview. A missing chapter fails structural acceptance even if every chapter was processed; this does not establish semantic completeness or support. Jobs do not expose provider-call token usage through this interface. New-job elapsed time is submission-to-observed-terminal wall time, including resume downtime; adopted-job latency is unavailable. Per-operation elapsed time and its sum are not whole-run wall time.

Each operation's `finding_reviews` contains its individual batch, chapter, overview or answer findings, including the exact claim span, original automated finding, cited passages and recorded page/character bindings, receipt identity and `row_sha256`. Missing or ambiguous evidence remains explicitly unknown; `finding_review_gaps` identifies absent receipts. These are projections of frozen files, not fresh source verification. A complete packet does not mean every finding has been reviewed.

Keep agent source audits in `agent_review` with provenance `agent_source_audit`; person-supplied reviews use `human_review` with provenance `human_source_review`. A decision must include its reviewer, decision, rationale, UTC `reviewed_at` and matching `row_sha256`. Both slots begin as `null` and remain independent of the automated verdict. Edit only the appropriate decision slot. Regenerating the report preserves decisions for unchanged evidence and rejects changed, duplicate or disappeared findings. Legacy operation-level reviews remain available when their source and fixture identities match.

The packet reports `human_calibration: "not_computed"`. Agent judgments are useful for error analysis and regression expectations, but they cannot supply human calibration labels. H05 and the Financial footnote cases are development regressions, not untouched evaluation examples.

Version 3 corrects a fixture-format error: a literal `[53]` in one claim was interpreted as a citation ID and split the claim. It now says “body marker numbered 53”; evidence and expected verdicts are unchanged. Version 2 and its first failed live result remain preserved. Use prose for document note numbers and reserve citation brackets for the supplied evidence IDs.

Faithfulness, author attribution, disagreement and completeness remain human judgments. Review the source and saved response, then fill the packet's labels/status and optional reviewer/notes. Regenerating reports preserves those decisions only for the same evidence fingerprint; changed evidence is rejected. H05 is a tuned regression, not an untouched held-out result. Strict Claims results are uncalibrated automated source-support judgments; they never populate human labels or establish real-world truth. No accuracy score is inferred, and no frontend UI evaluation is automated here.

CLI QA uses the production extraction prompt; the UI uses its chat pipeline. Passing CLI checks does not establish UI behavior or semantic correctness.

## Calibrate Claims against human labels

Use the same fixed claims and cited passages for each verifier candidate. The existing API resolves citations against the enrolled source. The offline calibration command prepares reviewer sheets and compares returned labels with saved Claims receipts. [ADR-015](../ADR/015-evaluations-existing-evaluator-integration.md) · [Proposed ADR-152](../ADR/152-research-citation-bound-claims-verification.md)

1. Put each PDF in one split. Use `tuning` for seen cases and keep separate documents in `held_out` for a check after tuning is finished. Build one sample fixture per PDF with `schema_version: 1`, `source_sha256`, and a `cases` array. Each case has `id`, `text` with exactly one cited claim, and `evidence` with each cited `id` and exact `quote`. Optional fields on each passage are paired canonical `start_char` and `end_char`, a physical `page`, and the exact `attribution_context` recorded for the passage. Use an exact unique quote when you omit offsets. A nonempty attribution context on a verifier receipt must match the frozen text to be scored.
2. Create a corpus JSON file with `schema_version: 1` and a `documents` array. Each document specifies `id`, `title`, `split`, `source_pdf` and `fixture`. Resolve relative paths from the corpus file. Prepare the sheets once to freeze the inputs.

   ```bash
   source .venv/bin/activate
   python -m Helper_Scripts.Evals.claims_calibration prepare \
     --spec "$CORPUS_FILE" --out-dir "$REVIEW_DIR"
   ```

3. Give the reviewer `review.md` and `labels.csv` from the applicable split. The reviewer records `supported`, `contradicted`, or `insufficient_evidence` plus a name or alias for each decision. Leave skipped cases blank. Keep the case IDs and fingerprints intact. Keep reviewer materials and raw receipts on authorized storage. Share the held-out cases with the reviewer independently of prompt tuning.
4. Configure the existing PDF runner for each enrolled source and set `verification_calibration.path` and `verification_calibration.sha256` to the sample fixture and its file hash. Use a new run directory for each candidate. Record the deployed server revision and verifier settings in your run notes. The runner records its own checkout revision. The explicit command below calls the existing citation-verification endpoint once per sample for each configured verifier.

   ```bash
   python -m Helper_Scripts.Evals.run_political_pdf_eval run \
     --config "$CALIBRATION_CONFIG" --run-dir "$CANDIDATE_RUN" \
     --stages source,verification_calibration --execute
   ```

5. Score one split. Repeat `--run-dir` for additional documents or verifier runs. To compare old and new prompt builds with the same model name, score each build separately with the same reviewer labels. Use the fixed-claim stage for both builds so the inputs and execution path match. You can also score existing saved QA or confirmed summary receipts when the exact claim, evidence and context match the reviewer case.

   ```bash
   python -m Helper_Scripts.Evals.claims_calibration score \
     --review-dir "$REVIEW_DIR" --split tuning --run-dir "$CANDIDATE_RUN" \
     --require-complete > tuning-scores.json
   ```

The score reads `labels.csv` in the selected split by default. Pass `--labels` to use a returned copy. A blank sheet yields `awaiting_human_labels` and empty rates. The score groups receipts by verifier provider, model and runner revision. It reports evidence checks, a three-label confusion table, and support and rejection rates with denominators and descriptive Wilson intervals. It treats the verifier's `unsupported` verdict as insufficient evidence and records unavailable, ambiguous or changed evidence as unscored. `--require-complete` exits with status 1 when human labels or scorable saved results are missing.

For a consistency audit, pass multiple `--run-dir` arguments from the same revision, provider and model. The `consistency` counts compare distinct first-attempt receipt rows for identical text and evidence. Identical hashes count once. Multiple rows with one verdict count as agreement, differing verdicts as disagreement, and any unscored row as incomplete. All three groups remain ambiguous for accuracy scoring. Score each run separately for its accuracy rates.

The v10 section verification protocol asks for an exact cited clause when an acronym names the speaker of a statement. A nearby reference to an agency alone cannot validate an attributed warning. Reviewers should still check the speaker, scope and conditions in context. It also requires a cited statement for broad claims of absence about a chapter, document, book or report. Phrase a limit on the excerpts as “the cited passages do not establish whether it was enacted.” A proposal alone cannot establish either current outcome. For simple serial policy lists, each listed action must have a separate proposition with one or more verbatim evidence spans. Nested or ambiguous lists still use the general semantic checks.

Use `fixture=Helper_Scripts/Evals/configs/political_pdf_scope.v1.json` with the verification regression command and a fresh run directory. The eight pairs share evidence within each pair. Five reproduce disputed approvals from the December 12 review. Three isolate enactment, an explicit prerequisite and speaker attribution. These are development probes with provisional agent labels. Keep them separate from the previous 50 controls and held-out results.

Tune against the tuning split and run the held-out check after freezing a candidate. Read the denominators and unscored cases with the rates. A small collection of hand-authored probes is useful for finding mistakes. Estimating reliability across documents requires independently human-labeled claims from representative real runs.

## Local and CI verification

The deterministic tests use temporary PDFs, saved files and fake HTTP responses. They do not require provider credentials or a running application:

```bash
source .venv/bin/activate
python -m pytest \
  tldw_Server_API/tests/Evaluations/test_claims_calibration.py \
  tldw_Server_API/tests/Evaluations/test_political_pdf_eval_workflow.py \
  tldw_Server_API/tests/Evaluations/test_political_pdf_eval_report.py -q
```

Use these tests as the default CI check. A live CI run is an explicit separate job with a reachable loopback application, pre-existing owned source/workspace, provider configuration and application authentication supplied through CI secrets. Preserve the run directory as access-controlled evidence: it contains source passages and generated text even though authentication headers and known secrets are excluded or redacted. Keep prior runs and human labels when comparing another model or revision.

### Check summary fidelity

Use the [generation fidelity fixture](../../Helper_Scripts/Evals/configs/political_pdf_generation_fidelity.v1.json) with `source,verification_regressions` and SHA-256 `7e2438188684d06284649f67fc211c95d906df64477b6beeee70c1dc824893e8`. Seven pairs cover an existing extension, the location of communications, contract providers, the purpose of an injunction, conditional compliance savings, the scope of costs and the size of a commission.

The [joint actor pair](../../Helper_Scripts/Evals/configs/political_pdf_joint_actors.v1.json) uses the same stages with SHA-256 `27df815c0c73d3810ff705593fdb7621dd4426309b2b3c5a00a14233b2be8d15`. It checks that Congress holds hearings and both named agencies report, then swaps one reporting agency while keeping both passages fixed.

The [scope and context cases](../../Helper_Scripts/Evals/configs/political_pdf_scope_readiness.v1.json) use `source,verification_regressions` and SHA-256 `130239edea8efe2d2139aced165d97457e19f3b27a9a5886a260b9e1965ecb3d`. Six matched pairs cover presidential terms, worker choice, participation rules, a capacity target, general versus universal empowerment and an agency's quoted assessment.

The [priority pair](../../Helper_Scripts/Evals/configs/political_pdf_priority_objects.v1.json) uses the same stages with SHA-256 `89cc4741ec8c5c08b998fc281c394285ade2f21def8ba02db31f84cb67d1639d`. It tests whether the verifier accepts the stated priority while catching a shift to a related means, even with extra modifiers and a purpose clause.

When evaluating vector or hybrid retrieval in a workspace, the runner checks the target PDF's status before search or paid QA. A failed `source-vector-readiness` check means the measurement did not start. Wait for indexing, confirm the current navigation version and start a fresh run if it changed. Text-only search and fixed-passage verification remain available independently. For a PDF Jobs upload with embeddings requested, capture the outline after the job finishes and check for a text-only fallback warning.

Each pair tests the verifier on the same passage. To evaluate the writer, also run fresh summaries. Check whether the main points survived, inspect their qualifiers against the exact cited passages, and compare support counts alongside output length and coverage. Report unverified findings separately. The paired labels are provisional until human review.

### Check priorities, agency powers and concise readings

Use [the semantic scope fixture](../../Helper_Scripts/Evals/configs/political_pdf_semantic_scope.v1.json) in a fresh `source,verification_regressions` run. Its SHA-256 is `1414cb6ef2005be79bc54d08b86d830f04d7c936232cc305f741c39912a18394`. Six pairs hold the excerpts fixed while changing the priority, scope of a successor agency's authority, representational rights, assignment of rounded numbers, attribution to a group or scope of an absence claim. These are agent-reviewed development cases. Keep their scores separate from human calibration and from estimates of real-world error rates.

### Check actor, condition and scope preservation

The [v6 verification fixture](../../Helper_Scripts/Evals/configs/political_pdf_verification_regressions.v6.json) keeps all 17 v5 cases and adds four pairs from the Job 65 overview. Each pair uses the same passages for the observed claim and its repair. They cover bilateral aid, limits on housing programs, the division of responsibility for election litigation and the activities covered by a possible parental consent requirement.

For a new run, set `verification_regressions.path` to the v6 file and `verification_regressions.sha256` to `571009dcae71195b6919a37a6309bc063dfe2fc48914e9979e1fb573d9c08b04`. Use the source and verification_regressions stages above with a fresh run directory. Compare both sides of each pair. A verifier that rejects both still fails the repair case. These development expectations come from AI review. Keep independent reviewer labels separate.

For a separate diagnostic run use [summary compression v1](../../Helper_Scripts/Evals/configs/political_pdf_summary_compression.v1.json) with SHA-256 `db4e8f994ae34802130b98ba49c5743aff6bb9e49be2c6dd081a45bb6be2e88a`. Each of four groups contains the original disputed summary, a deliberately broadened version and a Luna revision with the same passages. Compare acceptance of the revisions and rejection of the overreaches separately. The original summaries have provisional positive labels and may warrant review. This fixture replays fixed wording with normalized IDs and quotes only. It does not regenerate prose or reproduce the full attribution context of the [live comparison](../Reviews/POLITICAL_PDF_CLAIMS_SCOPE_2026_12_11.md#writer-experiment).

Strict support requires three explicit true booleans from the judge alongside its positive verdict and confidence. A failed actor, condition or scope check blocks approval. A missing or mistyped check on an otherwise positive response produces a verification error. Report errors separately from substantive rejections.

### Actor, condition and heading regression checks

Use the Job 61 command above with `fixture=Helper_Scripts/Evals/configs/political_pdf_propositions.v1.json` and a fresh run directory. The [Job 8 fixture](../../Helper_Scripts/Evals/configs/political_pdf_propositions.v1.json) has SHA-256 `bcc66d11942e1172a962bb97191448f4cd5c3c1409dc2fc391938a2e0e67cf42`. Each pair keeps the same exact source passages. Test the shared subject of a list of actions, a regulatory restriction, an assertion inside a heading and the author of a similarly named contribution. Score the four incorrect statements and four repairs separately. Count missing, unresolved and failed checks separately from substantive rejections. These are development expectations pending independent review.

Strict citation checks now require a nonempty `propositions` array for approval. Each entry has nonempty `claim` and `evidence` strings and a boolean `supported`. A failed comparison overrides a positive overall label. The judge still decides which assertions to extract and whether each follows from the passage. For section jobs, the `propositions-v2` context marker prevents reuse of checks from an older prompt on resume. Existing exported receipts remain readable.

Standalone ATX headings travel with the following paragraph or bullet, preserving the exact source offsets and text. A topic heading adds no separate citation requirement. A factual heading remains visible to the judge. Uncited prose, dangling headings and citation-only fragments cannot borrow a later paragraph's evidence. Numeric checks exclude citation locators while the judge receives the original text.

### Precision and endnote controls

Run the verification regression command above with `fixture=Helper_Scripts/Evals/configs/political_pdf_precision.v1.json` and a separate run directory. The [six cases](../../Helper_Scripts/Evals/configs/political_pdf_precision.v1.json) have SHA-256 `dcddc71e56ccc250a09e7645003280d1a002ad72124c5694df38de3e66b78d59`. They supplement the original controls. Keep the older expectations unchanged when comparing false approvals and rejected positives. A judge error or an unresolved citation does not count as a successful rejection.

The v2 verifier accepts a unique bracketed or HTML superscript marker in the verified contribution range. Duplicate markers across either syntax remain ambiguous. The link supplies attribution context only. For consent and permission claims, the judge is asked to quote the full submitted sentence. Approval requires literal claim excerpts covering the permission terms, in addition to the semantic and scope checks. A comparison that imports missing activities from the evidence cannot serve as that excerpt. The overview writer is also instructed to preserve the strength of comparisons and separate the author's observations from attributed views.

### Verifying distinct measures and reviewer corrections

Run the existing verification regression command with `fixture=Helper_Scripts/Evals/configs/political_pdf_qualifications.v1.json` and a new directory. The six development cases isolate authorship, similar versus identical proof standards, and before versus after review. Keep the original scope and historical labels unchanged. Count a blocked response separately from a negative judgment. Retain first attempts when checking instability with repeats.

The verifier compares exact quotes for simple policy lists. When two items reuse the same or nested quotes, it looks for a distinct term for each item in the shared wording. This conservative English lexical check can flag legitimate synonyms. A resolved quote alone does not prove an interpretation. Document references such as “the PDF says” do not require a named institutional speaker. An assertion that the PDF omits a fact still requires evidence for that scope.

The packaged RAG prompt and the structured Q&A runner share focused coverage and qualification instructions. The runner uses passage IDs and a JSON evidence list. Interactive chat uses source numbers and can have a custom prompt. The chapter workflow retains broad coverage. Do not equate the two answer formats or treat the runner as a browser test.

In Review and corrections, open **Suggested quotes for flagged claims**. Preview a passage, then use **Insert quote** to append it and its citation to the correction. Compare the passage with the draft, edit and save. The suggestion is an excerpt, not an approved rewrite. Save and export preserve the original and reviewer note separately. Unmatched hashes, duplicate IDs, imported checks and unsupported citation formats do not offer suggestions.
