# ADR-135: Evaluations Execution Ownership

**Status:** Accepted
**Date:** 2026-12-04
**Backfilled from:** Embedded ["Async Evaluation Processing"](https://github.com/rmusser01/tldw_server/blob/b57e7aa8d5ef66c5ff7fb846c03559a43d5d9fa0/Docs/Evals/Evals-Plan-1.md#adr-006-async-evaluation-processing) and the [Evaluations module guide](https://github.com/rmusser01/tldw_server/blob/b57e7aa8d5ef66c5ff7fb846c03559a43d5d9fa0/tldw_Server_API/app/core/Evaluations/README.md)
**Decision owner:** Human requester authorized the implementation-backed INV-014 backfill
**Related task:** TASK-16027
**Related spec/plan:** [INV-014 reconciliation](inventory/2026-09-25-decision-inventory-reconciliation.md)
**Evidence baseline:** `origin/dev` at `b57e7aa8d5`

## Decision

Keep core Evaluations API runs owned by the in-process evaluation runner and queued Evaluations recipe runs owned by Jobs, with Evaluations retaining the recipe run record and report.

## Context

The historical embedded decision describes asyncio background tasks. That still describes core runs created through the Evaluations runs API. The CRUD route delegates to `UnifiedEvaluationService.create_run`, which persists the run and schedules its coroutine after the mandatory audit succeeds. The coroutine registers with `EvaluationRunner.running_tasks` and awaits the runner. The runner records progress and results in the Evaluations database, and the runner and service dispatch webhooks on configured paths. The runner can request cancellation of a task it owns. The service also has a database status fallback for eligible runs when no local task can be cancelled.

The recipe API creates or reuses an Evaluations recipe run through `RecipeRunsService`. A pending launch uses `enqueue_recipe_run` to create an owner-scoped Jobs entry in the `evaluations` domain with type `recipe_run` and an idempotency key derived from the run ID. A recipe worker consumes that entry through `WorkerSDK`, loads the run under the resolved owner, dispatches the recipe, and writes the recipe status and report data back to Evaluations. The recipe status and report API reads the Evaluations record.

This is the Evaluations-specific boundary under [ADR-003](003-jobs-vs-scheduler-default.md). [ADR-015](015-evaluations-existing-evaluator-integration.md) governs evaluator reuse, and [ADR-120](120-backend-aware-evaluations-persistence.md) governs persistence. The alternatives below were assessed for the backfill.

Implementation evidence: [Core run service](https://github.com/rmusser01/tldw_server/blob/b57e7aa8d5ef66c5ff7fb846c03559a43d5d9fa0/tldw_Server_API/app/core/Evaluations/unified_evaluation_service.py#L453), [recipe launch API](https://github.com/rmusser01/tldw_server/blob/b57e7aa8d5ef66c5ff7fb846c03559a43d5d9fa0/tldw_Server_API/app/api/v1/endpoints/evaluations/evaluations_recipes.py#L240), [recipe job handler](https://github.com/rmusser01/tldw_server/blob/b57e7aa8d5ef66c5ff7fb846c03559a43d5d9fa0/tldw_Server_API/app/core/Evaluations/recipe_runs_jobs_worker.py#L1116), [worker startup spec](https://github.com/rmusser01/tldw_server/blob/b57e7aa8d5ef66c5ff7fb846c03559a43d5d9fa0/tldw_Server_API/app/services/startup_sidecar_owned_jobs_pollers.py#L108), and [sidecar inventory](https://github.com/rmusser01/tldw_server/blob/b57e7aa8d5ef66c5ff7fb846c03559a43d5d9fa0/Docs/Deployment/sidecar_workers_manifest.json).

## Alternatives considered

| Option | Why rejected |
| --- | --- |
| Use the core async runner as the execution owner for recipe runs | Recipe launches already use Jobs for queueing and worker retry handling, with a separately readable Evaluations run and report. A local task path would duplicate that execution ownership. |
| Move existing core runs to Jobs as part of the decision | That would require a migration for existing launch, progress, cancellation, and notification behavior. Core runs currently use the local runner. |
| Store recipe run state and reports only in Jobs | The recipe API reads its run records, report data, and child run relationships from Evaluations. Jobs tracks execution attempts. |

## Consequences

- Core task handles live in the process that started them. Persisted status and progress are available to readers. The database-only cancellation fallback updates status and records audit without sending a cancellation webhook. Work still executing elsewhere can write results later and set the status to completed.
- The recipe API creates a pending record before enqueueing. When the worker flag is off or enqueueing raises a handled error, the API marks that record failed and returns HTTP 503. A reusable completed record can be returned without launching another job.
- Jobs owns recipe queueing, claims, and retry scheduling. The recipe worker writes a retryable failure as pending before Jobs checks the retry budget, so retry exhaustion can leave the recipe pending after the job has failed. A non-retryable execution failure handled by the recipe worker sets the recipe to failed. Jobs and Evaluations write separate records; there is no atomic launch or exactly-once execution guarantee.
- The shipped startup path runs the recipe Jobs poller in-process when enabled. Sidecar mode suppresses it, and the shipped sidecar inventory has no recipe consumer. The API checks the enable flag, so it can accept launches in sidecar mode and leave jobs unconsumed.
- Core task cancellation and configured webhooks are specific to their implemented paths. The recipe API does not expose the core run cancellation route for recipes, and the recipe worker runs its synchronous handler through `asyncio.to_thread`. This record does not promise that cancelling a Job interrupts that handler or updates the recipe record.
- Keep specialized direct evaluations, standalone evaluator calls, and the separate embeddings A/B execution modes outside this decision.

## Follow-up

This record resolves INV-014 at the verified boundary. Keep the original embedded decision as historical evidence. Any migration of core runs to Jobs or addition of coordinated recipe cancellation needs its own review.
