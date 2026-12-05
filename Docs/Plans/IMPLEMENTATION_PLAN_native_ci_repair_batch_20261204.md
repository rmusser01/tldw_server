# Native CI reviewed repair batch — 2026-12-04

Backlog: TASK-13260.278.18.83; existing per-unit tasks and frozen review manifests remain authoritative. PR: https://github.com/rmusser01/tldw_server/pull/4264 .

ADR assessment: no new durable architecture decision. This batch preserves per-unit ADRs and accepted rationale; ADR-059 and ADR-084 govern canonical tracking and unique IDs. Task155 remains a held proposal and inactive diagnostic, not an approved production backend.

## Stage 1: Freeze causal source repairs
**Goal**: bind each repair to actual failure evidence and retain original assertions, workloads and applicable budgets.
**Success Criteria**: per-unit RED/GREEN, inverse and independent source/security evidence recorded; cold/provider/skipped limitations explicit.
**Tests**: scoped controls recorded in each unit; no unchanged heavy test replay.
**Status**: Complete

## Stage 2: Verify the combined candidate
**Goal**: validate source and tracking together before publication.
**Success Criteria**: full quality ratchet passes without baseline changes; configured cached hooks pass; all source hashes remain exact.
**Tests**: full5727-file quality scan PASS/no new offenses; scoped syntax/static/Bandit retained; configured cached hooks PASS with zero initializations/installs. Independent final index review belongs to Stage 3.
**Status**: Complete

## Stage 3: Publish all owned work for review
**Goal**: normal commit and exact-fcab-lease fast-forward to existing Native branch/PR, leaving it unarmed.
**Success Criteria**: independent final index review CLEAR; exact reviewed index=committed patch; remote/REST/GQL new head verified; authored PR body unchanged; original stash/backup objects preserved; protected lock/cache/foreign files excluded.
**Tests**: fresh complete publication guards and postpublication census.
**Status**: In Progress

## Stage 4: Qualify the repaired source honestly
**Goal**: obtain actual required/admitted full Native, UX and Jobs evidence at appropriate new heads without retrying unchanged work.
**Success Criteria**: whole configured owners pass; skipped/old-head/local/control-only evidence never substitutes; all original native/cold/provider/release criteria stay open until proven.
**Tests**: source-derived1228nativecells/max223 after exact integration47/SQLite71 partitions; genuine new-head hosted qualification only when ready. Current oldfcab1210-cell run continues without cancellation. Existing current Jobs/E2E and original5ed UX bindings retained only for their exact heads.
**Status**: Not Started

Known holds: Windows native backend/signature/compiler/P03/ordinary profile and G1-G6; prepared-client fixture does not prove cold construction-inclusive wall-clock compliance; original provider/card/scene inputs remain unavailable; Native4264 merge authority/human Change summary waiver is absent. No source/body/protection/approval bypass.

## Independent security dispositions

Task159 and Task13583 fixed trusted test-AST execution sites are reviewed test-only non-vulnerabilities, with their raw B102 findings retained unsuppressed. Private Task13519 projection.py96 and Task111 projection.py56/71 compile only reviewed fingerprinted named source/control ASTs with exact omissions and fixed inert namespaces; full builtins remain, so these are not untrusted-code sandboxes or general execution waivers. Independent reviewers resolved the exact sites; no finding suppression or baseline growth occurred. Task111 repository scope has36LOW assertion findings and no MEDIUM/HIGH/errors; its two private B102 findings are outside the shipped code. All per-unit security/source limits and actual hosted holds remain binding.
