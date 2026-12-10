# ADR-153: Keep reviewed Prompt Studio cases with their source evidence

**Status:** Proposed
**Date:** 2026-12-10
**Decision owner:** Prompt Studio maintainers, pending review
**Related tasks:** [TASK-16154](<../../backlog/tasks/task-16154 - Capture-a-reviewed-Studio-output-as-a-prompt-family-regression-case.md>) and [TASK-16152](<../../backlog/tasks/task-16152 - Compare-outputs-from-two-saved-Prompt-Studio-versions-in-Chatbook.md>)
**Related work:** [spec](../Design/2026-12-10-prompt-studio-compare-save-and-held-out-scoring.md) and [implementation plan](../superpowers/plans/2026-12-10-prompt-studio-compare-save-and-held-out-scoring.md)

## Decision

Store a reviewed answer as an ordinary project test case with optional immutable evidence identifying its source Studio version, prompt family and observed execution. Make explicit confirmation idempotent per creator and project.

## Context

A comparison runs saved versions and produces answers without creating a durable pair of runs. A reviewer may change the proposed test input while saving. Later versions need to find the case after a rename. History currently groups rows by project and name, while saved revisions have explicit parent links. Existing project cases also support uses unrelated to review.

## Alternatives considered

| Option | Tradeoff |
| --- | --- |
| Keep feedback in Chatbook’s local Library | Other Studio clients and server-side runs would need to synchronize a second copy. Local Library IDs identify different records. |
| Find cases by name, tags or prompt text | A rename loses the association and an unrelated prompt can share the same text. |
| Store every comparison as a pair of test runs | Studio runs reference saved cases. This creates durable content before the reviewer chooses what to keep. |

## Consequences

Studio resolves family membership from project-scoped parent links and stores the source UUID and root UUID with the case. Capture evidence retains the original variables and the selected model answer separately from the editable test input and reviewer-authored expectation. A note can request human review. Automatic grades require an explicit machine-checkable expectation. Replaying a confirmed save with the same content returns its case. Conflicting content under that operation identity returns a conflict.

The API and migration must handle older cases, soft-deleted ancestors, bounded traversal, deletion, concurrent saves, and tenant access on SQLite and PostgreSQL. Raw observed content is available through authorized case detail. Adopt the existing Studio repository boundary. [ADR-055](055-prompt-studio-db-single-implementation.md)
