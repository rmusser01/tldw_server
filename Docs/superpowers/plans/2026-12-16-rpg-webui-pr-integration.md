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
**Status** In progress.

## Stage 3. Publish and verify

**Goal** Include the reviewed changes in the existing draft PR against dev.
**Success criteria** Both histories are reachable from the remote head.
**Tests** Verify the pull request head, base and ancestry after the update.
**Status** Pending.
