# Dev cleanup for release 0.1.48

TASK-16564 applies ADR-324. No new ADR is needed. The release workflow and metadata stay on #5884.

1. Reproduce the full promotion comparison. Complete. The 63567b25bdc comparison with main c786f6fdd81 identified 936 mypy and 183 Ruff regressions grouped by file and rule.
2. Bring the tested runtime repairs to dev and restore type information lost across module splits. Implemented.
3. Check the affected runtime suites and static comparisons with dev and main. Complete.
4. Land the reviewed cleanup through the dev queue. Refresh the promotion, qualify its exact tree, and verify the main merge and publication. Pending.

## Verification before the dev PR

- The dev-only tool environment reproduced 12 groups of type errors that a fully installed server hid. Adding type stubs for Bleach and cachetools and correcting the application annotations kept the existing checks intact. The isolated dev run passed 117 architecture tests, the HTTP patch guard and the static comparisons covering 946 Ruff and 755 mypy files.
- The full dependency comparison to main passed mypy across 2,192 files. The suppression guard passed. A subsequent change sorted the single remaining provider repository import block.
- The 229-case rerun includes both Prompt Studio completion regressions. The 32-case rerun covers the admin registry and API key reads and the environment reference. The PostgreSQL archive repair passed 39 persona cases. The Sync router retained its public schema. Under the supported schema dependencies the application export matches dev byte for byte and the published fingerprint and path union pass.
- The first combined workspace run had 41 PostgreSQL setup errors. All 137 workspace tests passed in the independent rerun. A process key changes the migration CLI fixture outcome. With that key absent the original test passes.
- Use the main comparison to track remaining legacy import, function-size and endpoint patch failures. Keep those repairs separate from publishing the first dev cleanup. No release grant or version changes belong on this branch.

## Promotion failures reproduced on dev

ADR required: no. The changes apply ADR-324 and ADR-325. The requester authorized repairing the boundaries in code and keeping the existing ceilings.

- Keep the Studio handoff scoped to the selected workspace and consume it once after Chat hydrates. The Workspace runs passed 122 unit tests and three parity scenarios, including a Studio-first visit with a mocked completion. The mobile layout and onboarding runs passed eight and two tests respectively.
- Confirm the Watchlists cancellation before checking its state. Use the TypeScript parser to distinguish callback parameters from duplicate props. Chromium passed the affected case. Four parser and 61 scale cases passed.
- Register the async plugin explicitly in the isolated Notes workflow and match current dependency signatures. The Notes rerun passed 72 tests.
- Shared lint checked 6,983 files with zero new failures. Full frontend typecheck passed after adding a missing-store assertion in the parity scenario.
- Regenerate and review the frontend grant inventory on the promotion branch after dev lands. The prior approval covers only the previous inventory.

## Service boundaries and CI diagnostics

- Move pure wire helpers into core utilities and preserve the public Sync exports. Check both sides for runtime imports, including local imports. The database contract count dropped from 85 to 37. Runtime Sync imports remain zero. Only tighten existing limits.
- Keep bookmark transactions in the storage owner. Bind lazy quota providers at startup. Audio Studio, VN and exports share the existing service and shutdown path. Sync still gets a fresh checker. The 133 startup and quota cases and 21 isolated production startup cases passed. The subprocess now uses the worktree's profile and MCP sources. The Reading rerun passed 33 cases. PostgreSQL and SQLite transaction tests cover ownership and rollback.
- Verify public wire compatibility and the moved implementation. The focused moodboard and compatibility rerun passed 669 cases. Review confirmed the identity of 131 public exports.
- Retain the real Jobs lease and await incident persistence. The Jobs and moderation rerun passed 90 cases. Chat and RAG passed 238 cases after comparing measured outputs to the fixtures.
- Use the production guarded websocket entry point in the privacy fixture. The old class import failed before the server started. All 147 offline checks passed. Docker scenarios need the rebuilt image in CI.
- Isolate Python bootstrap from the checkout, restrict cache writes to protected pushes, and use event-specific checkout commits. Workflow tests passed 358 cases. CATS passed 78 cases. Confirm the security scan on the new commit.

## Review and final comparison

- Qodo reported that the workspace ran out of credits. Independent Superpowers review caught two missing entry points. The recovery controller now re-exports the original objects, and packaged extension options register Calendar. Both regressions reproduced before repair. Add invalid-event and workspace-switch coverage for Studio. Verify that preview history stores only image metadata and stale chat callbacks stop on teardown.
- Node 20 Vitest passed 496 tests across 19 affected shared UI files and 40 across five web files. Subsequent overlapping runs passed 21 route, 87 Studio and 215 capture cases. The shared lint run checked 6,983 files with zero new failures. Web lint reported 198 warnings and zero errors. Full and strict web typechecks, admin typecheck and import cycle checks passed.
- The isolated dev suite passed 117 tests. Ruff and mypy reported no new findings on dev (1,115 and 840 files) and main (5,427 and 2,235 files). The full architecture and CI contract rerun passed 2,806 tests with two skips. Recovery and wire checks passed 673 cases. The pinned OpenAPI export matched dev exactly at 2,394 paths and 3,635 schemas.
- Bandit compared 808 original and 848 changed files without scan errors. Production findings fell from 130 to 128. The bookmark seed warning moved with the existing query. Additional assertion findings were confined to tests. A separate scan of the recovery shim and wire annotations was clean.
- The rebase onto dev through #5009 preserved all seven patches. The three incoming files cover Jobs connection options and their regression test and task. Keep release artifacts and human review of changed protected files on #5884.
