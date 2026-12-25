# Which change improved my prompt?

**Prompt Studio · TASK-16162 · 2026-12-14 · Design for review**

[Backlog task](<../../backlog/tasks/task-16162 - Measure-the-contribution-of-rewrites-and-few-shot-examples-in-Studio.md>) · [Implementation plan](../superpowers/plans/2026-12-14-prompt-studio-saved-version-ablation.md) · [Proposed ADR-332](../ADR/332-prompt-studio-four-variant-scoring.md)

A reviewer has two saved versions of the same prompt. Did the rewrite help by itself? Would the original do just as well with examples? Run one controlled experiment, inspect the answers and explicitly choose a version to work with. The experiment never generates a rewrite or changes the active prompt.

## 1. What the reviewer sees

In **Library → Prompts → Open Prompt Studio**, select a project, candidate and comparison baseline. **Compare rewrite and examples** labels the baseline **Original** and the candidate **Rewrite**, showing both saved version IDs. The existing **Score on held-out cases** continues to score a single source with paired bootstrap. Preserve its default, request and old reports.

| Report row | Saved instructions | Added examples | Question answered |
| --- | --- | --- | --- |
| Original (O) | Baseline | None | How often does the current prompt work? |
| Rewrite (R) | Candidate | None | What changes when we revise the instructions? |
| Original + examples (OE) | Baseline | Shared set | Can examples alone help? |
| Rewrite + examples (RE) | Candidate | Same set, same order | Do the changes work better together? |

1. Choose project cases and one provider/model. Show the metric, both source IDs and an editable example limit (default 3, range 1–20). Explain that two additional saved versions will contain the selected training examples and be visible to authorized project members.
2. **Preview split** makes no provider calls or persistent writes. Show eligible groups, both partitions, duplicate IDs, exclusions with reasons, the selected demonstration IDs and expandable input/answer pairs. Show **4 × H evaluations** for H held-out groups, excluding provider retries. The estimate counts evaluations. Actual cost depends on token usage and retries. With five groups, H is two, so the run evaluates eight cells.
3. **Run four variants** requires a ready, current preview and an explicit **Approve these examples for this run** confirmation. Show every proposed input and answer before confirmation. Clear approval on every new preview or edit. Editing any source, case selection, limit or setting invalidates the preview and launch key. Reject late responses by request generation and account identity. A lost response offers **Retry same job** using the unchanged request and key. A stale preview requires review again.
4. Show the accepted optimization ID immediately. Support refresh, cancel through existing optimization cancellation, and reopening from the project's saved reports after restart. Separate paired and four-way reports by protocol. Disable launch on unsupported servers and keep ordinary comparison available. Never silently fall back to a paired launch.
5. Present the recommendation, coverage, four rows and contrasts first. A case picker opens the four actual answers, scores, reasons and run IDs, with the same case selected across rows. The example list is separate from evaluated answers. Use plain-text rendering for user and provider content. At 60×20 stack rows vertically with keyboard-accessible drill-down and Back. At 170×48 align comparable columns. Avoid a four-column wall of answer text.
6. **Use this version** selects that saved ID as the candidate back in Compare, keeping the original as baseline when distinct. Choosing O clears the second selection and requests another comparison version. Revalidate access, family, live version and frozen content before selection. Disable unavailable or changed versions and explain why. An explicit choice can differ from the recommendation. It does not edit, publish, promote or overwrite a prompt or the historical report.

## 2. What makes this a fair comparison

**Sources.** Require distinct live Studio IDs in one accessible project with the same nonempty family UUID. A name match is insufficient. Accept legacy and structured renderers that can insert the common demonstration block intact. Reject recipes that ignore examples. Resolve variables through the real renderer for every selected case, including optional values and defaults. Compare the effective values of all consumed fields. If either version resolves a different value, exclude the case as `different_effective_inputs` from both partitions. Disabled blocks and unused declarations contribute no fields. Use those same resolved values for demonstrations. Require compatible input and output contracts, equal effective signature semantics (ignore row identity), equal module settings and equal rendered module messages and the same set of consumed input fields. Permit wording and formatting changes. Report the measured effect as the difference between these saved versions. A free-text instruction may itself contain an example, which Studio cannot infer reliably.

**Clean controls.** For this first release require both saved versions to have empty explicit few-shot collections. Refuse existing demonstrations with an actionable request for two example-free versions. Never silently strip a user's examples or score a different version under its ID. If known training evidence is inherited, exclude its case IDs and equivalent tasks under either rendering. Store `source_case_id`, the parent-specific `source_task_digest` for old readers and an ordered `source_task_digests` pair for new readers on each child demonstration. Only metadata varies between children. Both protocols check IDs and the union of legacy and paired digests against both available renderings, including equivalent cases with new IDs. Use the paired renderer’s existing task fingerprint format. Compare both native and historically normalized input renderings to catch numeric spelling and nested object order changes. Follow recorded family ancestry for prior training even after explicit examples are removed, scoped to live authorized history. Verify the root UUID matches the family UUID by value, allowing compact legacy UUIDs. A null parent on a detached descendant does not prove clean ancestry. Treat incomplete known provenance as a blocked comparison with 422 `incomplete_training_provenance` on new requests. Preserve native numeric types and object order for rendering, then hash the actual messages. Bind full typed revisions to approval even when the displayed answers are unchanged. Never re-partition an admitted job or modify old reports. Disclose the limit of recorded provenance for manually copied text.

**Eligible cases.** Allow project-wide cases and cases from the selected family. Exclude captures tied to another family. Preserve the current automatic grading rules for the aggregate score. Exclude human-only or missing references, invalid inputs, unsupported graders, disabled program evaluation and cases that cannot render intact on both sources. Freeze grading mode, expected output, program settings where applicable and the exact prepared inputs. Preserve the difference between an evaluated zero and a failed evaluation. Check live program permission again at execution.

**One deterministic partition.** Prepare both sources without adding demonstrations. Derive canonical provider-visible request keys using the real renderer, system/message split and stable finite JSON encoding. A case with a render failure cannot participate. For every renderable case, retain both keys for overlap detection, even when the case cannot be graded.

- Group connected cases whenever either request key matches any other request key, including cross-version and transitive matches. A matching ID alone is insufficient. Exclude an entire component containing known training evidence or inconsistent grading contracts, expected answers or eligibility. Collapse true duplicates with identical ordered pairs of request keys to the smallest case ID and list aliases. Exclude components with different ordered pairs as `ambiguous_render_collision` so a question collapsed by only one version never gets an arbitrary representative.
- Rank remaining representatives by the SHA-256 fingerprint of protocol, project ID and the sorted pair of request keys, with canonical keys and representative ID as tie breakers. Input order, alias order and swapping the two version labels cannot change the partition. With N eligible groups require N ≥ 3. Hold out the first `max(2, ceil(N / 5))` groups. The remainder are training. Never search for a split that improves a score or move a held-out case into training.
- Select the first eligible training representatives in rank order up to the requested limit. Propose only same-family reviewed `exact_response` captures with nonblank reference answers. Grading mode records how to grade a case. It cannot establish that the current revision was approved. Require fresh, explicit approval for the entire displayed set on **every** launch, including legacy cases and edited captures. The server returns an `examples_digest` over ordered case IDs, full input and expectation revisions, resolved demonstration pairs and provenance. Send it as `approved_examples_digest` only after confirmation. Persist the authorized actor, digest and approved pairs with the admitted snapshot. No change to immutable capture evidence or global approval. A changed input or expectation before launch requires another preview and confirmation. After admission use the approved frozen revision even if the case is edited, while still checking liveness and access. Other automatic graders can contribute held-out evidence. Show why a training case was skipped. A shortage is visible. With zero usable examples return a non-runnable preview. No training-time model calls or generated answers.
- Construct one immutable, ordered demonstration list from the common consumed, prepared input fields and approved responses. Never copy unused case fields, evaluator code, reviewer notes, held-out references or one source's instructions into this list. Render with the existing example renderer. Verify byte-identical inserted messages for OE and RE. The renderer must preserve the corresponding unaugmented request when just the inserted block is removed. Detect clipping before any truncation. A length violation blocks preview with the affected case and variant. Unexpected worker-time divergence fails that cell and blocks promotion. Do not trim a question or silently shorten one side.

The preview digest covers both labelled source IDs, family and frozen contents, signatures, renderer/protocol versions, effective nonsecret model settings, grader settings, selected cases and frozen expectations, partition, exclusions, limits and exact demonstrations. Swapping roles changes this digest even when membership is unchanged. A fresh preview can change membership when inputs change.

## 3. API and persistence

Introduce `studio_ablation_v1` alongside `bootstrap_holdout_v1`. Use separate opt-in routes under `/api/v1/prompt-studio` so older servers cannot ignore an unknown option and start a paired job. Keep the persisted optimizer type `bootstrap` and route execution by the server-owned snapshot protocol. Reject unknown protocols. Existing APIs and historic jobs keep their meanings.

| Route | Contract |
| --- | --- |
| `POST /optimizations/ablation/preview` | Validate one scoped selection, return the preview in `data`. No job or prompt creation. |
| `POST /optimizations/ablation/create` | Same body plus required `approved_examples_digest`, `preview_digest` and `Idempotency-Key` header. Return the existing detailed creation envelope with `data.optimization.id` and `data.job_id`. |
| Existing optimization detail, list, cancel and run detail routes | Return the four-way report only on authorized optimization detail, bounded summaries elsewhere, and actual output through authorized run detail. |

Example preview body for an original and rewrite in project 8:

```json
{
  "project_id": 8,
  "initial_prompt_id": 18,
  "rewrite_prompt_id": 35,
  "test_case_ids": [10, 11, 12, 13, 14],
  "max_examples": 2,
  "target_metric": "aggregate_score",
  "model_config": {"provider": "local", "model": "fixture"}
}
```

Use strict positive signed 64-bit integer IDs and the existing 1–1,000 case bound. At the upper bound there are at most 200 held-out groups and 800 planned evaluations. Reject duplicates, extra fields, other metrics, multiple targets, credentials and sensitive settings. Require a provider and model. Preserve existing optimization normalization, quota, rate limits and token limits across the entire job. Use a single frozen effective configuration, with defaults expanded, on all four calls. Runtime credentials stay outside the snapshot. Do not interpret a provider default as a promise of deterministic answers.

For v1 accept only `provider`, `model` and a nested `parameters` object with finite `temperature` (0–2, default 0.7), positive integer `max_tokens` (default 1000, at most 100,000) and optional positive finite `timeout_seconds` (at most 3,600), subject to tighter server limits. Normalize numerically equal sampling settings, including signed zero, before hashing. Reject coercions, unsupported options such as seed or top_p, aliases and conflicting duplicates before normalization. Compare the adapter arguments against the frozen settings. An omitted timeout follows runtime policy.

The preview includes `examples_digest` (null if blocked), `protocol`, `ready`, `reason`, `digest`, both source IDs, `raw_count`, `eligible_count`, training and held-out IDs and counts, `aliases`, `exclusions`, `example_ids`, `examples`, `skipped_training`, `target_metric`, `model_config` and `evaluation_count`. For insufficient groups show empty partitions and zero evaluations. For other blocked previews retain diagnostics and show zero planned calls. Use a 64-character lowercase hexadecimal digest. Reuse the existing response envelope and structured errors.

**Admission.** Require project write permission for preview and creation. Recheck ownership and liveness before returning a receipt. Lock project, both prompts, signatures and cases in deterministic ID order at admission. Resolve an existing actor/project/key receipt before recomputing a preview. Include protocol and ordered role assignment in the request fingerprint. Identical retries return the original optimization even if source data was subsequently edited. Mismatched key reuse returns 409 `idempotency_conflict`. New requests with a changed digest return 409 `preview_changed`. Reject blocked launches with 422 `preview_not_ready`. Preserve existing denial and missing-resource semantics without revealing foreign IDs.

**Durability.** Persist the frozen snapshot, scoped receipt, empty four-cell rows and pending dispatch atomically through the existing backend-neutral bootstrap repository. Enqueue only after commit, using the optimization UUID for stable Jobs identity. Recover an ambiguous dispatch on replay, including `dispatch_pending` with the optimization ID. Version the JSON checkpoint explicitly. Read legacy checkpoints without rewriting them. Chatbook persists one pending submission per account, server and project in private profile storage before sending. Store only request IDs, allowlisted settings, digests, key and any returned optimization ID. Never persist prompts, answers or credentials there. Restore **Retry same job** across dismissal and restart, including a lost response and `dispatch_pending`. An edit invalidates the form, leaving the unresolved receipt separate. Clear after confirmed receipt, definitive refusal or explicit discard with a possible-duplicate warning. Refuse launch on storage failure. Reauthorize on replay even when new admissions are disabled. Never dispatch cancelled or terminal work.

**Resource bounds.** Cap the compact frozen snapshot at 8 MiB of finite UTF-8 JSON and the checkpoint and report at 1 MiB each as initial engineering limits. Enforce an incremental byte budget while building requests, before locks become long-lived, and recheck serialized sizes inside admission. Return 413 `experiment_too_large` before dispatch or child creation with guidance to reduce case count or text length. Reserve space for terminal outcomes using bounded reason codes. Store source text, prepared cases and demonstrations once with hashes of rendered requests for replay verification. Keep answers in run storage. Separate mutable cells from the immutable snapshot, avoid rereading it per cell, and project running reports on demand. Test 1,000 cases and 800 outcomes on both backends, measuring bytes read/written, peak memory, elapsed time and lock duration. Compare with the paired path. Keep admission off if checkpoint costs or lock times prevent cancellation or concurrent ordinary writes. Stage 5 measured an 8,187,904-byte SQLite WAL sample for a single checkpoint. Per proposed ADR-332, store new SQLite ablation snapshots in a private table keyed to the optimization ID and UUID, created and deleted with the optimization. Keep inline snapshots readable. PostgreSQL continues to use the protected optimization row. Reuse Jobs.

**Execution.** Under the owning Jobs attempt and lease, create OE and RE together as normal saved family children of O and R respectively. Use historical-parent support, copy each frozen signature, and store the identical selected examples with provenance. Commit both child IDs and checkpoint in one transaction or roll back both. Preserve the source versions. The preview discloses that children may survive cancellation after creation. Give each child a separate, bounded unique name derived from the optimization UUID and role, independent of the parent's version counter. Keep the parent and family links. Persist the experimental role and experiment ID in server-owned provenance and show an Experimental label in pickers. Both children remain inspectable after cancellation or failure. Never automatically adopt or delete them. **Use this version** adopts only the selection in Compare. Ordinary editing and deletion remain explicit, access-controlled actions. Deleting a child marks it unavailable on reopen. An existing edit of the ordinary source must still save after either outcome. Creating a child never implies a recommendation.

Use the existing runner and provider accounting. Resolve signatures for both frozen sources and their copies. Process a stable case order and rotate the first variant by case index to reduce order effects. Check authority before and after provider work and before writes. Recheck project, source, case, grader and child availability. Persist each terminal cell under `(optimization_id, case_id, variant)` with the owning lease. A retry reuses children and terminal cells. An interruption before a durable checkpoint can repeat inference. If every call fails before any provider success, preserve the diagnostics and mark the job failed. Never promise exactly-once provider billing. Mark cancelled, unattempted or failed cells distinctly. Reconstruct final metrics from durable rows, including recovery when no new call was necessary. Publish the recommendation only inside successful fenced completion.

**Run integrity.** The server binds each persisted run to `optimization_uuid`, `protocol`, `variant`, `case_id`, `prompt_id` and `preview_digest` in protected run metadata. Validate all six fields, project, grade and unique run ID at checkpoint, recovery, publication and inspection. A matching case and prompt from another experiment cannot substitute. Persist a separate fenced `provider_succeeded` fact on successful inference before grading. A grading failure retains that fact and a failed cell. An all-grading-failed replay yields incomplete evidence with O retained. An all-provider-failed run fails. A successful call alone can never justify a grade or a recommendation.

**Visibility.** Keep full `final_metrics.held_out` on project-authorized detail. Return a positive allowlist of protocol, counts, overall recommendation ID and reason in list, sync, job, event and log summaries. Never expose snapshots, example content, individual run IDs, prompts, credentials or answer text there. Apply the same redaction to experiment rows on project run-history lists, exports and sync. Keep ordinary run history compatible. Permit answer content only on authorized run detail and approved examples on authorized preview, optimization detail and saved prompt detail. Apply normal project access checks to those saved versions. Never expose raw capture evidence. Return explicit output state (`complete`, `truncated`, `unavailable`) and stored character limit. Grade the full response before the existing 4,000-character storage cut. Mark a truncated answer as a preview even if its literal suffix looks like a truncation marker. Show the stored prefix and explain that the score used the full answer. An erased or inaccessible run shows “Output unavailable” without falling back to another case or a fresh generation. Existing paired clients must treat an unknown protocol as unsupported, never as a verified pair.

## 4. How to read the scores

The authorized report carries the protocol, optimization status, source IDs, metric, effective settings, partitions, selected examples and provenance, aliases and exclusions, `held_out_count`, `complete_count`, `rows`, `variants`, `contrasts`, `recommended_prompt_id` and `decision_reason`. The variant keys in both `variants` and each row's `cells` are always `original`, `rewrite`, `original_examples`, `rewrite_examples`. Each row contains a representative case ID, grader and four named cells. Each cell stores outcome (`graded`, `failed`, `not_run`), nullable finite score, bounded reason and nullable stored run ID. For each key, `variants` records `prompt_id` when available, `source_prompt_id`, `graded`, `failed`, `not_run`, `mean`, `gained`, `regressed` and `unchanged`. The authorized read adds current `available` and `unavailable_reason` per variant without altering the committed decision.

For example, this excerpt shows a complete evaluation attempt with a failed cell. The zero is evidence. The timeout is missing evidence. The reviewer can inspect runs 501–503 and see why the fourth output is absent.

```json
{
  "case_id": 13,
  "grader": "exact_response",
  "cells": {
    "original": {"outcome": "graded", "score": 0, "reason": null, "run_id": 501},
    "rewrite": {"outcome": "graded", "score": 1, "reason": null, "run_id": 502},
    "original_examples": {"outcome": "graded", "score": 1, "reason": null, "run_id": 503},
    "rewrite_examples": {"outcome": "failed", "score": null, "reason": "timeout", "run_id": null}
  }
}
```

For each variant, graded + failed + not run equals H. Compare only rows with four finite grades. Count gains, regressions and unchanged cases against O on those same rows. O has zero gains, zero regressions and one unchanged per complete row. Display comparable counts and coverage alongside every mean. Zero complete rows yields null means and contrasts. Partial means may be inspected as provisional and never drive a recommendation.

| Contrast on the same complete cases | Formula using variant means |
| --- | --- |
| Rewrite without examples | R − O |
| Rewrite with examples | RE − OE |
| Examples on the original | OE − O |
| Examples on the rewrite | RE − R |
| Combined change | RE − O |
| Interaction, or how much the effect of examples changes with the rewrite | (RE − R) − (OE − O) |

For example, on five held-out cases let O score 0.40, R 0.60, OE 0.60 and RE 1.00. Each change alone gains 0.20. Together they gain 0.60. The extra 0.20 is the interaction on these cases. These are descriptive differences from one run and do not establish statistical significance. Repeatedly tuning against the same held-out cases can bias a result.

### Reviewer guidance

- Show **No complete cases** at zero, **Very limited evidence** at 1–4 complete cases (one is necessarily partial), **Limited evidence** at 5–19 and **Larger evaluation sample** at 20+. Display the exact complete/H count, provisional state and a reminder that these labels convey sample size only. They never change the decision.
- Beside score and change in percentage points, show per-variant mean input tokens, latency in ms and cost with currency when recorded. Use the same complete rows, report observed count per measure and show “Unavailable” for missing observations. Preserve genuine zeros. Never infer input tokens from total tokens, pool currencies or treat estimates as charges. Label elapsed run time separately from provider latency. Keep usage out of ranking.
- Translate both example contrasts and their interaction into a sentence. For O=60%, R=80%, OE=80%, RE=90%, say “Examples improved the original by 20 percentage points and the rewrite by 10. The gain was 10 points smaller with the rewrite on these cases.” Handle decreases, equal effects and sign reversals. Use unrounded contrasts for direction, avoid causal or significance claims, mark partial results provisional and omit the sentence at zero coverage.

**Decision rule.** A completed, authorized run with H ≥ 2 and all 4H cells graded can recommend the unique highest-scoring variant if it strictly improves on O. Compare unrounded totals over the same rows with stable summation, rounding only for display. Any tie at the top, including a tie between alternatives above O, keeps O. A tie below a unique winner does not prevent selection. A worse alternative cannot veto a better one. If O alone wins, retain it. Preserve O for partial, stopped, invalid or still-running work, including cancellation after the last grade. If a saved version no longer matches its measured configuration, retain O with a stale-source warning and disable automatic application. Never substitute a mutable current prompt for frozen evidence. Historical reports reflect the decision at publication, with an additional availability warning when reopened.

| Evidence or state | Decision reason | Selected ID for the durable result |
| --- | --- | --- |
| Pending or running | `pending` or `running` | Original recommendation, no published winner |
| Stopped or invalidated | `cancelled`, `failed`, `access_revoked` or `source_changed` | Original recommendation, respect access revocation |
| Some cells failed or missing | `incomplete_evidence` | O |
| Complete with tied leaders or O uniquely best | `tie` or `original_best` | O |
| Complete with one strictly better winner | `variant_improved` | R, OE or RE |

Keep `optimized_prompt_id` consistent with the completed decision. Expose initial and final scores only for complete results, using O and the retained or winning version. An original score of zero has no defined relative improvement percentage. Display the absolute difference.

## 5. Delivery and acceptance

| Backlog criterion | Evidence required |
| --- | --- |
| 1 · Four comparable variants | A provider spy captures exactly four distinct labelled evaluations per held-out case in a clean run. Both enhanced requests contain the exact same demonstration messages. Removing those restores each matching control. The model settings and grader agree for all four. |
| 2 · Training provenance and interpretable results | Shuffle, alias, transitive collision and conflicting-expectation tests prove disjointness. The saved report reopens after restart with matching IDs, scores, coverage, gains, losses, failures and real run outputs. |
| 3 · Conservative choice | Test all possible winners, ties at and above O, missing grades, zeroes, cancellation at commit, retries and revoked access. Verify a human can inspect and choose without changing the recommendation or global defaults. |

Server first, then Chatbook. Keep `TLDW_PS_ABLATION_ENABLED` off by default until all workers that can claim Studio jobs recognize this protocol. When off, the new routes refuse preview and fresh launches with 503 `ablation_disabled`. Authorized recovery of accepted receipts and reading reports remain available. Keep admission disabled during mixed-worker rollout. Disable new submissions first on rollback and drain or cancel accepted work with compatible workers. Preserve old report readers and stored evidence. Defer generated rewrites, model sweeps, hand-picked test partitions, significance claims and automatic promotion.

**ADR assessment.** A new ADR is required. [Proposed ADR-332](../ADR/332-prompt-studio-four-variant-scoring.md) defines the four-way evidence and recommendation contract. [Proposed ADR-153](../ADR/153-prompt-studio-reviewed-case-provenance.md) informs lineage and [proposed ADR-154](../ADR/154-prompt-studio-held-out-bootstrap-scoring.md) continues to describe paired scoring. [ADR-055](../ADR/055-prompt-studio-db-single-implementation.md) governs SQLite/PostgreSQL parity. The [earlier design](2026-12-10-prompt-studio-compare-save-and-held-out-scoring.md) remains the reference for comparison, case review and two-way scoring.
