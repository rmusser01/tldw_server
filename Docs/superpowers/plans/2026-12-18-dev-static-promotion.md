# Dev cleanup for release 0.1.48

TASK-16562 applies ADR-324. No new ADR is needed. The release workflow and metadata stay on #5884.

1. Reproduce the full promotion comparison. Complete. The 63567b25bdc comparison with main c786f6fdd81 identified 936 mypy and 183 Ruff regressions grouped by file and rule.
2. Bring the tested runtime repairs to dev and restore type information lost across module splits. In progress.
3. Check the affected runtime suites and static comparisons with dev and main. Pending.
4. Land the reviewed cleanup through the dev queue. Refresh the promotion, qualify its exact tree, and verify the main merge and publication. Pending.
