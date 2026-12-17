# Include the WebUI and startup work in the gameplay PR

TASK-16520 combines the two branches on a separate integration branch. ADR-020
and ADR-021 govern database paths and lifecycle ownership. The proposed
ADR-336 through ADR-338 describe the gameplay and party behavior retained here.
No durable rule changes, so this integration needs no new ADR.

## Stage 1. Reconcile the records

**Goal** Keep both sets of implementation notes and evidence.
**Success criteria** Preserve the gameplay IDs. Move this branch's TASK-16492
through TASK-16500 to TASK-16520.1 through TASK-16520.9 in order. Keep the
fourteen startup and testing subtasks below the ninth task.
**Tests** Check uniqueness, format, dependency links and both evidence trees.
**Status** Complete. Backlog-py renumbered all 23 related records. Its
normalization check and the repository task ID check passed.

## Stage 2. Reconcile the code

**Goal** Combine the three WebUI modes and startup fixes with the current RPG head.
**Success criteria** Retain gameplay request recovery, polling and database behavior.
**Tests** Review the merged changes and run affected frontend and backend suites.
**Status** Complete on the initial combined head. Six files needed manual
resolution. The WebUI accepts both saved GM message formats and emits the
compact prompt recognized by the gameplay backend. Saved character turns
use the generation deadline with the default 10-second browser profile.
Per-call, chat and custom general deadlines still apply. The mandatory
PostgreSQL policy check validates the selected content backend in the owned
worker. The 174 frontend and 78 backend tests passed. Scoped ESLint and the
strict TypeScript ratchet passed on all ten production files. A separate
unfiltered TypeScript invocation reported diagnostics in imported legacy
files. Bandit found the same seven test assertion warnings as the PR base.

## Stage 3. Publish and verify

**Goal** Include the reviewed changes in the existing draft PR against dev.
**Success criteria** Both histories are reachable from the remote head.
**Tests** Verify the pull request head, base and ancestry after the update.
**Status** In progress. [Draft PR #5832](https://github.com/rmusser01/tldw_server/pull/5832)
targets dev. Only a fast-forward push is permitted for this update.
