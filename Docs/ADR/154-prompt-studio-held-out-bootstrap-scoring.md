# ADR-154: Freeze the cases used for held-out bootstrap scoring

**Status:** Proposed
**Date:** 2026-12-10
**Decision owner:** Prompt Studio maintainers, pending review
**Related task:** [TASK-16153](<../../backlog/tasks/task-16153 - Score-Prompt-Studio-bootstrap-candidates-on-held-out-cases.md>)
**Related work:** [spec](../Design/2026-12-10-prompt-studio-compare-save-and-held-out-scoring.md) and [implementation plan](../superpowers/plans/2026-12-10-prompt-studio-compare-save-and-held-out-scoring.md)

## Decision

A held-out bootstrap recommendation must identify a frozen partition, construct the candidate using only training cases and compare that candidate with its original on the same evaluation cases.

## Context

The existing bootstrap optimizer selects demonstrations from the same case IDs used to score the candidate. Both rendering and grading can read mutable test cases. A list of IDs and a seed cannot reproduce the preview when an answer changes while a job is queued. The user chose an automatic split with a preview.

## Alternatives considered

| Option | Tradeoff |
| --- | --- |
| Score directly on the demonstration pool | A prompt can receive credit on an example it includes verbatim. |
| Keep only a seed and case IDs | Assignment can be reconstructed, but the reference answers, scorer or input may have changed. |
| Require users to maintain two sets manually | Users gain precise control, with extra dataset management before their first comparison. |

## Consequences

Studio records versioned split rules, eligible contents, exclusions, model/grader settings and paired results under its own optimization record. The existing Jobs worker enforces authorization and lifecycle checks on retries and uses the captured contents. Reporting accounts for each held-out case, including failures. The original stays recommended on ties, losses or incomplete evidence. Historical jobs keep their original score interpretation. Preview numbers and display defaults are specified in the design and can evolve under a new protocol version if their meaning changes.

Snapshots increase per-run storage. Keep the full contents in authorized Studio detail and the public job summary small. Evaluations has a related immutable-dataset decision, while Studio uses its own repository. [ADR-055](055-prompt-studio-db-single-implementation.md) · [ADR-133](https://github.com/rmusser01/tldw_server/blob/dce61a70cb02e924e82a4f9e823bc7f50cf1cdeb/Docs/ADR/133-evaluation-recipe-dataset-snapshots.md)
