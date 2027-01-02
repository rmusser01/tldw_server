---
id: TASK-18550
title: Repair Jobs lease, fixture and shutdown tests failing on dev
status: Done
labels:
- tests
- jobs-and-storage
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Four tests fail on dev at afa258708c3 because refactors moved the code they patch: the Jobs lease cap is now read through config_sections, the shutdown handoff counts leases through poller claims, and the retry-admission fixture probe cannot import tldw_profile_core from its temporary directory. Two empty-batch lease tests patch the same old lookup and can no longer fail.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 The batch renewal routing cases pass on both backends and still require one live lease cap read per item
- [x] #2 The retry-admission fixture probe passes without an installed tldw_profile_core and with a relative or missing PYTHONPATH
- [x] #3 The shutdown parity test passes and still covers an unavailable lease count
- [x] #4 The empty-batch lease tests fail if an empty batch reads the lease cap
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. Tests only; no production contract changes.
Causes: 1702f9c8f6b moved the lease cap read from os.getenv to config_sections.jobs.jobs_lease_max_seconds, so patching os.getenv no longer reached it. b0f7244bdae replaced _load_shutdown_job_manager with count_live_poller_claims. The fixture probe runs from a temporary directory, where neither the pytest pythonpath setting nor a relative PYTHONPATH finds packages/tldw_profile_core/src, so the full AuthNZ bridge failed in teardown.
The shutdown test still injects an ImportError, now from the current lease count. The two empty-batch lease tests guarded os.getenv and could not fail any more; they now guard the current lookup.
Four other failures reported with these are already fixed by open PRs and are not repeated here: #5955 (empty ChaCha database recovery, a real bug, and the newer-schema wording), #5887 (email Collections fixtures), #5956 (assistant reopen repairs) and #5977 (content scope left by test_research_chat_exchange.py).
Opus review of 56af03e43c2: no critical or important findings, three minor ones, all fixed. The shutdown test now asserts that the lease count was recorded as unavailable (it fails with 0 when the patch is bypassed), and the injected message names the lease count. Correction: #5955, #5887, #5956 and #5977 were open, not merged, on 2026-12-28, so the other failures remain on dev until they land.
Verification on 2026-12-28 with -p no:randomly and a private PostgreSQL 18 set as required, so PostgreSQL cases could not skip:
- Shutdown and lifecycle Services files: 344 passed. Jobs renewal, lease, shutdown and settings files: 208 passed. Jobs batch, worker SDK, claims and requeue files: 450 passed.
- Fixture probe files: 13 passed. The probe imports the whole app twice and took 80 s; it exceeded its existing 90 s limit per inner run when the shared Mac's load was above 60. The limit was not changed. It also passed with PYTHONPATH unset.
- dev merged locally with #5955, #5956, #5887, #5977 and this change: every file named in the report passed (281 tests), including the Sync then VectorStores order.
- Controls: the empty-batch tests fail when a cap read is added, and the shutdown test fails when its patch is bypassed.
- run_local_ci.py --fast --no-pytest passed. Bandit had no production files to scan.
Renumbered from TASK-18531, which three other unpushed local branches also use.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Six tests now follow code that earlier refactors moved. Lease cap tests set the real environment value and count or forbid calls to the current lookup. The shutdown test injects its failure into the current lease count and checks that the count was recorded as unavailable. The fixture probe gets an absolute path to tldw_profile_core. No production code changed and no check was loosened.
<!-- SECTION:FINAL_SUMMARY:END -->

## Definition of Done
<!-- DOD:BEGIN -->
- [x] #1 Acceptance criteria completed
- [x] #2 Tests or verification recorded
- [x] #3 Documentation updated when relevant
- [x] #4 Bandit run for touched code when applicable or document non-code/environment skip
- [x] #5 Final summary added
- [x] #6 Known skips or blockers documented
<!-- DOD:END -->
