---
id: TASK-15763
title: Resume queued reading imports and retire abandoned status polls
status: Done
labels:
- webui
- collections
- reliability
references:
- TASK-15723.108
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Repair the Collections reading import journey identified by TASK-15723.108. A user who leaves after the server accepts a job can return to a disabled upload with no status request. A status request that finishes after leaving can also keep polling the retired view.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Leaving before the first status check and returning resumes the same accepted import. Completion makes its summary and the next import available.
- [x] #2 An inactive panel, a retired request, or a change of connection cannot publish status into another import or schedule further polling for it.
- [x] #3 Terminal job outcomes and recoverable status failures keep the upload and retry controls usable without duplicating a submitted job.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
On dev 99bb66c1ae, the original mounted probes made zero GETs after returning before the first poll and three GETs after leaving during the first request. All 17 new mounted route cases and the authenticated client regression failed on that same baseline. An upload asserting the wrong account was accepted with HTTP 202 before the backend fix.
The Collections store keeps a small in-memory entry per verified server/account. It records the selected source and tag option, then the numeric ID, optional UUID and state on acceptance. A pending POST can settle while the route is away. An active import tab checks the same job and retires requests on unmount, tab change or authority change. The existing scoped transport handles credentials. The upload and numeric status routes apply the existing optional expected-user check. Status 403 and 404 allow an explicit new attempt. Transient errors retry the same GET. Terminal failures retain partial counts and allow another import.
The 679 related shared tests and 14 Python checks passed, including a separate FastAPI ASGI ownership probe. Chromium on the shipping /collections page used the real loopback server and standard reading worker with all smoke API stubs disabled. There was one authenticated multipart POST 202, no GET before returning to a hidden tab, no additional GET while on another route, and a final GET 200 with one item imported. TypeScript, new-test formatting, diff checks and production Bandit passed. ESLint reported zero errors and the same 87 inherited warnings. Ruff reported the same two pre-existing import-sort diagnostics in the backend files. The test-only Bandit results were pytest assertions.
Submitted against dev in https://github.com/rmusser01/tldw_server/pull/3775. The original audit is PR #3732. Canonical Backlog formatting, the four CI format tests, and the unique task ID scan passed.
OpenAPI integration check. On the initial PR head the Python 3.12 canonical exporter reported schema drift. A comparison to unchanged dev found exactly two operation differences: POST /api/v1/reading/import and GET /api/v1/reading/import/jobs/{job_id} now declare the optional X-TLDW-Expected-User-ID header. All other operation fields, paths and schemas are identical. Regenerated the tracked fingerprint to 00923556ff478596e7a56f7a400cf8a596b6756b4829b19155bab9c5d15feff9; the path union matches. When combining with #3768 and #3771, the merged source needs a combined generated fingerprint.
Resolved the merge conflict against dev at 37c94bba522a by regenerating the OpenAPI fingerprint from the combined backend. The independent export reproduced 3294de0b4a2e and confirmed the committed path union. The focused checks passed 1 backend cases and 26 mounted UI cases.
When selected for the dev merge queue, integrated dev 9d216e9f63d2 and verified the generated OpenAPI fingerprint f19a07620984 and its committed path list.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
An accepted reading import resumes when the user returns to its tab or the Collections route. Pending writes and status reads stay with the verified connection, and late responses cannot replace another job. The receipt lasts for the current browser document and contains only the job identity and submission options. Existing upload and retry controls handle terminal and recoverable outcomes. The existing user interaction needs no additional product documentation.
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
