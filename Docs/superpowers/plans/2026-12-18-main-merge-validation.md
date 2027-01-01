# Validate a main promotion before release

TASK-16556. ADR required: yes. [ADR-335](../../ADR/335-main-merge-release-evidence.md) defines which evidence binds PR-only checks to the release commit.

1. Identify the missing evidence and verify GitHub response shapes. Complete. On #5873 a deleted branch left an empty workflow PR list. A commit can be associated with multiple PRs.
2. Reproduce missing PR contexts and reject unrelated evidence with regression tests. Complete. Missing PR evidence, unsupported skips and checkout movement reproduced.
3. Bind the merged tree to its PR and qualify the exact main push. Complete. The verifier checks the latest matching workflow attempt and rechecks the remote tip.
4. Run the release, workflow, documentation and static checks before staging the promotion. Complete. 426 tests and fast CI passed. The old merge correctly failed verification. The first release using this contract must confirm live success.
