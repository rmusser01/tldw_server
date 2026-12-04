# Existing-only Media DB Windows fixtures — TASK-13260.278.18.83.119

The original Windows 3.12 run failed in fixture setup: an illegal physical question-mark filename and two attempts to unlink a database while the fixture held its own SQLite handle. The existing production URI producer already uses `Path.as_uri() + "?mode=rw"`; no production defect is established.

ADR required: no. Preserve existing DB path/default SQLite and ownership contracts under ADR-020, canonical task editing under ADR-059, and task identity under ADR-084. This is test portability and stronger lifecycle evidence, not a new persistence or platform admission policy.

## Stage 1: Expose the fixture's missing reopen evidence
**Goal**: Preserve the bound hosted RED and add deterministic local controls before changing the original fixture behavior.
**Success Criteria**: Both original query entrypoints fail a new actual-reopen observation on the unmodified fixture; pure question-mark URI-producer controls exercise the actual producer without opening an illegal physical filename.
**Tests**: Targeted new controls with private SQLite and normal offline fixtures; retain complete natural exits.
**Status**: Complete

## Stage 2: Repair only the owned fixture setup
**Goal**: Use genuine host-legal filenames and release only the current private-pool checkout before unlinking.
**Success Criteria**: Keep the private pool live, prove the owned handle closed, and require each original query entrypoint to attempt exactly one noncreating reopen. Preserve every original assertion. Retain physical question-mark integration on POSIX and clearly distinguish the pure serialization control on Windows.
**Tests**: Both query methods; no-release, retired-pool and creating-open negative controls must reject false greens.
**Status**: Complete

## Stage 3: Verify complete scope and security integrity
**Goal**: Run the whole affected module and connected SQLite pool lifecycle modules under existing budgets.
**Success Criteria**: Production, unrelated factory pools, original schema/registry/race/error/ownership assertions and timeouts remain unchanged. Record baseline/current syntax, Ruff, Black and Bandit; zero new non-assertion findings, no suppression changes.
**Tests**: Whole existing-only module; SQLite pool closed/pruning modules; normal private/offline/no-Docker profile. Native Windows and actual PostgreSQL remain unverified.
**Status**: Complete

## Stage 4: Review and handoff
**Goal**: Freeze exact source and canonical evidence for independent review and normal coordinator publication.
**Success Criteria**: Independent actual-source review is CLEAR; no local result is promoted to native Windows or whole-CI acceptance. Normal publication remains pending until verified by the coordinator.
**Tests**: Original-assertion/source integrity, canonical task checks and final manifest. Retain this plan while publication-dependent work remains open.
**Status**: In Progress

Independent actual-source review is CLEAR at test `c531c82e5a2874d4ae4031041300bbeb5190694fb681bf25e1d31ae42220559d`. Local verification and handoff are complete. Normal publication remains pending coordinator verification, so this stage and the canonical task stay open. Fresh hosted Windows and actual PostgreSQL acceptance remain unverified.
