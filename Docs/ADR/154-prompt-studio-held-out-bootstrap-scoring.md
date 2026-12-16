# ADR-154: Freeze the cases used for held-out bootstrap scoring

**Status:** Proposed
**Date:** 2026-12-10
**Decision owner:** Prompt Studio maintainers, pending review
**Related task:** [TASK-16160](https://github.com/rmusser01/tldw_server/blob/dev/backlog/tasks/task-16160%20-%20Score-Prompt-Studio-bootstrap-candidates-on-held-out-cases.md)
**Related work:** [spec](https://github.com/rmusser01/tldw_server/blob/dev/Docs/Design/2026-12-10-prompt-studio-compare-save-and-held-out-scoring.md) and [implementation plan](https://github.com/rmusser01/tldw_server/blob/dev/Docs/superpowers/plans/2026-12-10-prompt-studio-compare-save-and-held-out-scoring.md)

## Decision

Freeze the baseline rendering inputs and group cases by the baseline request the model sees before adding demonstrations. Split eligible groups reproducibly, build at most one candidate from eligible training answers, and score both versions on the same held-out representatives. Exclude known training demonstrations already present in the baseline, including equivalent rendered tasks with new case IDs. If the candidate’s demonstrations would truncate a held-out question, record that side as failed and retain the original. Each accepted runnable optimization has one recoverable Jobs identity.

## Context

The existing bootstrap optimizer selects demonstrations from the same case IDs used to score the candidate. Both rendering and grading can read mutable test cases. A list of IDs and a seed cannot reproduce the preview when an answer changes while a job is queued. The user chose an automatic split with a preview.

## Alternatives considered

| Option | Tradeoff |
| --- | --- |
| Score directly on the demonstration pool | A prompt can receive credit on an example it includes verbatim. |
| Group by raw case inputs | An unused variable can put identical rendered tasks on both sides of the split. |
| Keep only a seed and case IDs | An edited signature, reference answer or scorer can change the rendered request or grade after preview. |
| Require users to maintain two sets manually | Users gain precise control, with extra dataset management before their first comparison. |

## Consequences

Studio records the partition, exclusions and duplicate IDs, frozen prompt and signature contents, renderer version, baseline messages, grading contracts and model settings with the optimization. Identical effective requests share one vote. Exclude a group with conflicting grading contracts or expectations. The worker retains live authorization and lifecycle checks and reuses the frozen rendering and grading inputs. Training examples use the reviewer-approved exact answer or a fully passing, nonblank observed answer from another supported grader.

Commit the scoped request receipt, immutable snapshot and pending dispatch with the optimization. Use the optimization UUID as a stable Jobs enqueue identity. On an authorized replay, recover the accepted job or dispatch the pending one. A different request under the same key conflicts. Jobs owns job identity and leases. Studio owns the snapshot, receipt and measured outcomes. [ADR-003](003-jobs-vs-scheduler-default.md)

Record each held-out side as `graded`, `failed`, or `not_run`. A valid zero counts as graded. Show graded-pair coverage, incomplete pairs and failed/unattempted sides separately. Store a copy of the admitted signature with the candidate in the same transaction. Only successful completion with complete paired evidence and a strict improvement from eligible demonstrations can recommend the candidate. Running checkpoints and stopped runs keep the original recommendation. Keep the original for ties, losses, insufficient evidence or absent demonstrations. Historical scores retain their original interpretation. Version the protocol if these semantics change.

Snapshots increase per-run storage. Keep the full contents in authorized Studio detail and the public job summary small. Evaluations has a related immutable-dataset decision, while Studio uses its own repository. [ADR-055](055-prompt-studio-db-single-implementation.md) · [ADR-133](https://github.com/rmusser01/tldw_server/blob/dce61a70cb02e924e82a4f9e823bc7f50cf1cdeb/Docs/ADR/133-evaluation-recipe-dataset-snapshots.md)
