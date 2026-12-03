# Native CI ingestion repairs — 2026-12-03

Backlog: TASK-13260.278.18.83.69 and TASK-13260.278.18.83.71.

Scope: repair the MediaWiki integer-total regression and a host-dependent UTF-8 test input found by the full hosted run at `5ed9317ce0`. Keep the original endpoint assertions, single-pass import, storage/cleanup behavior, reader output bytes, timeouts and CI admission unchanged.

ADR assessment: no new ADR. This restores the documented streaming event contract and preserves existing decoded-byte semantics; ADR-059 governs task edits. Existing architecture decisions and accepted rationale remain unchanged.

## Stage 1: Bind and reproduce the failures
**Goal**: establish causal failures from exact-head hosted jobs and normal local fixtures.
**Success Criteria**: original endpoint fails on a nullable total; Windows text-write emulation fails the original exact-LF assertion.
**Tests**: original MediaWiki endpoint smoke and original UTF-8 fast-path case.
**Status**: Complete

## Stage 2: Add controls and repair the causes
**Goal**: announce an exact integer only after successful import completion, and write deterministic UTF-8 fixture bytes.
**Success Criteria**: successful/empty imports emit one final total before summary; interrupted parsing emits neither; resources close; LF/CRLF/CR inputs retain their decoded line endings.
**Tests**: B6 streaming/cleanup/failure controls and byte-preservation cases, with observed RED then GREEN.
**Status**: Complete

## Stage 3: Verify and review
**Goal**: qualify affected and adjacent behavior without local service or model starts.
**Success Criteria**: original endpoint verdicts remain intact; affected tests, baseline/current static/security checks and independent review are recorded.
**Tests**: complete affected modules and connected MediaWiki security/storage tests; scoped Ruff, syntax and Bandit.
**Status**: Complete

## Stage 4: Publish and bind hosted results
**Goal**: publish the reviewed repairs through a normal commit and PR.
**Success Criteria**: exact reviewed patch committed with configured cached hooks; actual native outcomes recorded without replaying useful frozen-head CI; unknown/skipped scopes remain explicit.
**Tests**: normal hook run, exact committed-patch proof and genuine hosted qualification.
**Status**: In Progress
