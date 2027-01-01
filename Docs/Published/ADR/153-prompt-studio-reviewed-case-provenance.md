# ADR-153: Keep reviewed Prompt Studio cases with their source evidence

**Status:** Proposed
**Date:** 2026-12-10
**Decision owner:** Prompt Studio maintainers, pending review
**Related tasks:** [TASK-16161](https://github.com/rmusser01/tldw_server/blob/dev/backlog/tasks/task-16161%20-%20Capture-a-reviewed-Studio-output-as-a-prompt-family-regression-case.md) and [TASK-16159](https://github.com/rmusser01/tldw_server/blob/dev/backlog/tasks/task-16159%20-%20Compare-outputs-from-two-saved-Prompt-Studio-versions-in-Chatbook.md)
**Related work:** [spec](https://github.com/rmusser01/tldw_server/blob/dev/Docs/Design/2026-12-10-prompt-studio-compare-save-and-held-out-scoring.md) and [implementation plan](https://github.com/rmusser01/tldw_server/blob/dev/Docs/superpowers/plans/2026-12-10-prompt-studio-compare-save-and-held-out-scoring.md)

## Decision

Store reviewed answers as project test cases with immutable source evidence. Assign an immutable `family_uuid` to each prompt version and inherit it from the authorized parent on every derived write. Store the same value with the case. Make confirmed capture idempotent per creator and project.

## Context

A comparison runs saved versions and produces answers without creating a durable pair of runs. A reviewer may change the proposed test input while saving. Later versions need to find the case after a rename. History currently groups rows by project and name, while saved revisions have explicit parent links. Existing project cases also support uses unrelated to review.

## Alternatives considered

| Option | Tradeoff |
| --- | --- |
| Keep feedback in Chatbook’s local Library | Other Studio clients and server-side runs would need to synchronize a second copy. Local Library IDs identify different records. |
| Find cases by name, tags or prompt text | A rename loses the association and an unrelated prompt can share the same text. |
| Walk to the current root on each read | Hard deletion clears children’s parent links. Descendants would silently acquire a different family after deletion. |
| Store every comparison as a pair of test runs | Studio runs reference saved cases. This creates durable content before the reviewer chooses what to keep. |

## Consequences

Family lookup uses the authorized project and stored `family_uuid`. Parent links describe ancestry. A root or intermediate can be hard-deleted while surviving relatives retain access to their cases. Backfill each verifiable legacy component using its surviving root, including soft-deleted ancestors. Already-separated historical components may have lost their earlier relationship. Cycles, dangling links and cross-project edges require an explicit unavailable-lineage outcome.

Store the source UUID as historical evidence alongside the observed answer and original variables. Preserve them when the reviewer edits the test input or expectation. An exact-answer rerun through the HTTP batch route or optimizer uses the same grading rule and writes one run. A completed human-review rerun has a null score. An authorized save replay with matching content returns the original case. Reusing the key with different content returns a conflict.

The API and migration must handle older cases, soft-deleted ancestors, bounded traversal, deletion, concurrent saves, and tenant access on SQLite and PostgreSQL. Raw observed content is available through authorized case detail. Adopt the existing Studio repository boundary. [ADR-055](055-prompt-studio-db-single-implementation.md)
