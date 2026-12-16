---
id: TASK-16446
title: Deduplicate CLAUDE.md/AGENTS.md, add Python suppression/TODO/Bandit guards,
  and codify runtime verification evidence
status: Done
labels:
- ci
- docs
- lint
- security
- guards
references:
- Docs/superpowers/specs/2026-12-13-prose-to-code-guards-and-verification-norm-design.md
- Docs/superpowers/plans/2026-12-13-prose-to-code-guards-and-verification-norm.md
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Track C of inner-loop engineering guardrails: deduplicate CLAUDE.md into a concise pointer to AGENTS.md, trim AGENTS.md prose bloat while keeping all operational rules and linking mechanical gates, add tokenize-aware diff guard Helper_Scripts/checks/guard_python_suppressions_and_todos.py (blocking unreasoned # noqa/# type: ignore, bare # nosec, and unreferenced TODO/FIXME on added Python lines), add changed-file Bandit check to run_local_ci.py, and align .github/pull_request_template.md with Change summary + Runtime Verification Evidence.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 CLAUDE.md is a concise pointer to AGENTS.md with zero Media_DB_v2 references (keeping test_claude_guide_no_longer_mentions_media_db_v2_in_source passing)
- [x] #2 AGENTS.md is trimmed by >50% while retaining all Backlog.md, ADR, Scheduler vs Jobs, Merge Queue, AI PR Change summary, Postgres fixture, and 3-attempt rules plus a Mechanical Gates table
- [x] #3 Helper_Scripts/checks/guard_python_suppressions_and_todos.py rejects bare/unreasoned # noqa, bare/unreasoned # type: ignore, bare # nosec, and TODO/FIXME without TASK-N/#N/ADR-N on newly added Python comment lines while ignoring string literals and untouched legacy lines
- [x] #4 Guard wired into .pre-commit-config.yaml and Helper_Scripts/ci/run_local_ci.py (with blocking changed-file Bandit phase in run_local_ci.py)
- [x] #5 .github/pull_request_template.md includes Change summary and Runtime Verification Evidence; unit tests, Media_DB_v2 doc guards, backlog format tests, ruff, mypy, and Bandit all pass
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR check: ADR required: no — deduplicating CLAUDE.md, tightening AGENTS.md/PR template, and adding diff-scoped suppression/TODO/Bandit local/pre-commit guards operationalize existing documented policies without changing required GitHub CI lane architecture.
Renumbered from TASK-16428 to TASK-16446 to avoid collisions with open PRs.
PR #5127 review. Mypy 1.20.1 rejected the prescribed double dash after a type ignore code. The guard and spec now require a second comment marker for the reason. Verified the rejected and accepted forms with mypy and a failing then passing guard regression. Eight guard and 256 workflow, task and documentation checks passed. Ruff and mypy clean, Bandit only test assertions. No new ADR. Preserve default mypy and the Bandit phase when reconciling with #5125 after #5126.
Review of #5127 reproduced a missed suppression in a tracked Python file with an accented name. Decode the Git diff header before testing its scope so the same rules apply to staged and unstaged edits. All 53 local CI, reference, tracking and guard checks passed, including nine guard tests. Ruff and mypy passed on both edited files. Bandit reported only test assertions across all three Python files in this PR. No architecture change. The existing plan still applies.
Runner review found that staging a file dropped it from the scan and that a missing Bandit executable reported a passing skip. Include index, worktree and untracked paths using NUL-separated Git output and pass through the scan exit status. Both new tests failed before the fix. All 55 checks passed afterward. Ruff passed. The missing YAML stubs and Bandit diagnostics on the original test helper matched baseline outside assertions.
Rebased after #5125 at 50767a3e7be, preserving the static Python checks, suppression check and Bandit in the local runner. Reproduced a failure in the quoted pytest argument fixture when it ran the new mypy and static lint tools inside an empty scratch repository. Stub just the unrelated phases in this parser test and keep its argument assertions. All 292 tests passed. Ran the actual fast local CI without pytest separately. Syntax, Ruff, mypy, repository guards and Bandit passed. Bandit on the full diff retained the three existing subprocess helper findings in the tests. Queue after #5126.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Implemented Track C prose-to-code consolidation and verification norm: replaced 528-line drifted CLAUDE.md with a 14-line pointer to AGENTS.md (zero Media_DB_v2 references); trimmed AGENTS.md from 613 lines to 130 lines while retaining all operational rules and adding a Mechanical Gates table + Runtime Verification Evidence norm; added pure-stdlib tokenize-aware diff guard Helper_Scripts/checks/guard_python_suppressions_and_todos.py rejecting unreasoned # noqa/# type: ignore, bare # nosec, and unreferenced TODO/FIXME on added Python comment lines; wired guard into .pre-commit-config.yaml and Helper_Scripts/ci/run_local_ci.py alongside a blocking changed-file Bandit phase; added Change summary and Runtime Verification Evidence sections to .github/pull_request_template.md. Verification: 264 passed (unit, Media_DB_v2 doc guards, backlog, workflow contracts), run_local_ci.py --fast passed, ruff 0 errors, mypy 0 errors, Bandit 0 findings. Note: task ID allocated offline; verify ID uniqueness against open PRs before pushing.
<!-- SECTION:FINAL_SUMMARY:END -->

## Definition of Done
<!-- DOD:BEGIN -->
- [ ] #1 Acceptance criteria completed
- [ ] #2 Tests or verification recorded
- [ ] #3 Documentation updated when relevant
- [ ] #4 Bandit run for touched code when applicable or document non-code/environment skip
- [ ] #5 Final summary added
- [ ] #6 Known skips or blockers documented
<!-- DOD:END -->
