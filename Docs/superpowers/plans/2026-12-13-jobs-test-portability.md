# Jobs test portability (TASK-16430)

Test-only follow-up after #4567. Keep TASK-15696 routing separate. No new ADR:
ADR-058 and ADR-060 still govern job identity and workflow persistence.

## Stage 1: Reproduce
**Goal:** Identify session and worker sensitivity on unmodified dev.
**Success Criteria:** Four Pacific timestamp failures and worker ID differences explained.
**Tests:** Workflow lifecycle and schedule cases; two-worker prepared mismatch selection.
**Status:** Complete

## Stage 2: Repair the assertions and collection
**Goal:** Compare instants using the parity helper and name random cases explicitly.
**Success Criteria:** Preserve naive SQLite UTC, exact due counts and real mismatch writes.
Check that rejected operations leave the stored job unchanged.
**Tests:** Run all three modules in Pacific time across two workers.
**Status:** Complete

## Stage 3: Qualify
**Goal:** Verify equivalent coverage without skips or forced runtime timezone settings.
**Success Criteria:** Same node IDs under both executions and all cases pass.
**Tests:** UTC serial versus Pacific xdist, local review, lint, formatting, compile,
Bandit delta, task checks and whitespace.
**Status:** In Progress
