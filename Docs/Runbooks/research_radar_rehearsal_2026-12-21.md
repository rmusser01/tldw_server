# Research Radar Phase 4 local deployment rehearsal

21 December 2026 · TASK-16944 · [Operator procedure](research_radar.md) · [Acceptance cases](../Product/Research_Radar_PRD.md#release-acceptance)

**Decision.** Keep shared rollout on hold. Preparation of the 30-day worksheet does not constitute consent, authorization for a provider request or the first observed day.

## Environment and procedure

- Exported candidate `f5a6dbeffd4b718b48182ed69b7a591e32cbe556` into disposable local directories on macOS. The export needs the Python package roots in `pyproject.toml`, including the MCP and profile packages. Initial incomplete exports failed during import. All reported HTTP checks used the corrected export.
- Ran the candidate's FastAPI application through Uvicorn on ephemeral IPv4 loopback ports, with separate SQLite AuthNZ and per-user content catalogs per mode. Enabled Watchlists, workspaces and auth, deferred heavy startup and restricted the harness to local connections. No principal, request, permission, quota or database dependencies were replaced.
- Initialized AuthNZ through the project setup helpers and created two temporary user accounts with the user role in multi-user mode. Used form login to obtain bearer tokens. Used a fresh API key and the fixed user in single-user mode. No production accounts or data were used.
- Reused the [rehearsal seed](../../tldw_Server_API/tests/Watchlists/radar_rehearsal.py) on a fresh owner Watchlists catalog. The seed writes a synthetic retained observation, a validated claim and two simulated occurrences. Created one inactive RSS source, a private research destination and a permitted matching Media item. Kept downloads off. Disabled model spending, ranking, trends, citation watches and external paper actions.
- Read feeds, monitors, matches, exact observation and Workspace status through authenticated HTTP. Repeated the same handoff, comparing match, observation, Media and source identifiers locally. Killed the multi-user process after the confirmed transaction and started a new process against the same storage and continuation key. Tested role removal after restart and then restarted with Radar disabled.

## Observations

| Check | Observed result |
| --- | --- |
| Authentication | Both modes returned 401 for anonymous reads and 200 with valid credentials. The authenticated monitor settings exposed no enabled optional experiments. |
| Account boundaries | The second reader received 404 for another reader’s match and import, both before and after restart. Mismatching the expected account returned 412. After the first reader lost the user role, a fresh login still allowed reading but handoff returned 403. |
| Validation | Both modes rejected an unsupported provider and filter combination with 422. The count stayed at one monitor. |
| Evidence | Each mode showed one match after the two seeded occurrences. The ready card’s exact observation resolved and the claim matched the abstract at the stored offsets. |
| Retry and restart | Both modes reused the personal Media item and returned an identical receipt on repeat. The multi-user process recovered the same identifiers after abrupt termination. One source remained in each destination. |
| Readiness | The source preview returned the expected text. Metadata, extracted text, full-text search and citations were ready. Both sources reported `partially_queryable` with `chunking_pending`. Vector readiness was false. Radar accepts that state for handoff. Full indexing remains unverified. |
| Rollback | Restarting each mode with Radar disabled returned 404 for academic monitors. The authenticated legacy feed listing returned 200 and retained the inactive RSS source. This checked readability, not scheduled feed execution. |

## Supporting tests

The six Watchlists suites below covered scheduling, recovery, replay, daily selection, delivery and evidence handling. Of 74 cases, 73 passed in the first run. The PostgreSQL card replay and budget case was skipped in the sandbox and passed separately with the repository Docker fixture. All 23 offline pilot tests passed. Ruff, Bandit and fast local CI passed on the changed scope.

```sh
python -m pytest -q tldw_Server_API/tests/Watchlists/test_radar_{runs,health,cards,briefing,delivery,scheduler}.py
python -m pytest -q tldw_Server_API/tests/Research/test_radar_pilot.py
```

## Paused pilot

The [preparation tool](../../Helper_Scripts/prepare_research_radar_pilot.py) created the private, Git-ignored worksheet at `.research-radar-pilot/` in the rehearsal worktree. The directory has owner-only permissions. All 30 days are blank, all measurement fields are unknown, consent and launch approval are false and no date, scope or provider is assigned. An empty report fails validation. An existing directory is protected against a second preparation run. No monitor or automation was registered for the pilot.

## Still required before expansion

Use a new [candidate decision record](research_radar.md#first-release-decision-record) on the integrated build. The local checks above complement the existing fixture runs.

- **A1–A3.** Run an actual staged upgrade with pre-upgrade feeds, confirm a preview-backed schedule, and verify real producer, queue and worker versions. Observe two actual daily slots, missed-slot recovery and a worker restart. Reconcile the frozen two-provider corpus. A simulated occurrence and a crash after a completed transaction cannot establish behavior during an interrupted page commit.
- **A4–A6.** Rehearse a 48-hour return, interrupted imports and independently reconciled delivery with the candidate's configured workers. Verify full source processing and queue age. Repeat on the target PostgreSQL deployment if applicable. The HTTP rehearsal used existing Media, synthetic evidence and SQLite.
- **A7.** Perform the keyboard and screen-reader walkthrough with an accessibility reviewer. Earlier automated Chromium runs covered keyboard behavior with fixture principals.
- **Pilot.** Obtain explicit opt-in, withdrawal instructions, approved dated searches spanning two disciplines, provider and cost authorization, local time and time zone. Record a separate launch decision before any live preview or schedule. No real-world performance or cost conclusions follow from this run.
