---
id: TASK-15745
title: Reconcile WebUI audit findings already repaired on dev
status: Done
labels:
- webui
- audit
- verification
references:
- https://github.com/rmusser01/tldw_server/pull/3732
- https://github.com/rmusser01/tldw_server/commit/829e81fe80
- https://github.com/rmusser01/tldw_server/commit/4dcb9ff193
- https://github.com/rmusser01/tldw_server/commit/eb0c8c9e52
- https://github.com/rmusser01/tldw_server/commit/7c0d5da09b
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Verify historical WebUI findings that have already been repaired on dev: Prompt Studio save refusal, Data Management navigation, stale media analysis, canceled ingest fallback, and Repo2Txt provider switching and text decoding. Record the upstream repairs, user actions and verification so each finding has a current disposition.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Run current-dev workflow checks for each finding and distinguish the original symptom from independent gaps.
- [x] #2 Link the original audit and upstream repairs and record reproducible verification before closing the reconciliation.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Source findings are preserved in PR #3732. This is a verification batch against dev 0cb8fe10f7. ADR assessment: no new decision; these are observations of existing workflows.
Verified on dev 0cb8fe10f705ab2b14e46925783c4fdc49b53a51. The original audit snapshot is 6fb5d1cbf21f46f78d6bb77609f7bef3f47091b2. The historical observations remain in TASK-15723.232, .409, .543 and .546 on PR #3732.
Prompt Studio (.232). eb0c8c9e52 repaired save failures. In a mounted prompt drawer with the real API client and controlled HTTP responses, both legacy create and structured update retained the editor and values after 403 and 409. The failure emitted no success and did not invalidate project data. Editing and submitting again sent the corrected body, closed exactly once and invalidated the expected project queries. Four controlled cases passed, along with 15 tests in the existing two Prompt Studio suites.
Data Management (.409). 829e81fe80 added the Next page and 4dcb9ff193 retained it through the Settings update. The permanent route test failed on the audit snapshot with /settings/data as the only missing destination. The same test passed on dev for the full menu, including capability-gated and moderation destinations. A separate inventory check resolved all 29 /settings destinations. In Chromium against the real Next app and controlled loopback API responses, Enter opened /settings/data, Export Data and Import Data were available after refresh, and the Setup & Recovery link returned to /settings. A second browser exercise verified that typing RESET enabled the confirmation and Cancel kept the page intact. No reset was performed.
Media Analysis (.543). eb0c8c9e52 repaired result ownership. Three mounted tests switched from record A to B before an old stream, save success or save failure completed. B kept its own analysis and dialog state in each case.
Quick Ingest (.546). 7c0d5da09b repaired cancellation before queue-full fallback. Seven controlled transport cases covered native files, serialized files, URLs, the corresponding active-upload controls, and one late accepted batch. Cancellation suppressed every persistent fallback. Each active control made one appropriate fallback and a late accepted batch received one remote stop. A mounted wizard confirmed that stopping the file before its deferred 429 produced no second upload.
Validation on current dev included 15 targeted component/service cases across the three workflows, 17 Settings navigation checks, and both Chromium journeys. The permanent route regression and its adjacent Next navigation tests passed. The transport assertions used controlled responses. This batch adds Settings regression coverage and a Backlog record. It changes no runtime implementation. Bandit has no Python scope.
The full Next navigation folder passed 89 tests across 18 suites. The directory check covered all 31 menu destinations, including 29 under /settings. ESLint passed for both changed test files.
Settings regression coverage and verified dispositions are in https://github.com/rmusser01/tldw_server/pull/3758 against dev.
Repo2Txt (.324, .326) was repaired by eb0c8c9e52 under TASK-13260.278.18.83.45 C07. On 0cb8fe10f7 one Next route test, 44 checked-in shared tests and nine mounted route probes passed. Two Chromium journeys on the actual Next page confirmed Cancel then Local ZIP ignores late GitHub work, a multilingual download is byte-exact (135 bytes), and embedded-NUL binary content disables Copy and Download. GitHub replies were controlled locally. The frontend route and providers were identical on dev 99bb66c1ae. The separate 5,000-row tree finding remains tracked in TASK-15723.325.
Notification stream ownership (.329). The upstream lifecycle provider and inbox integration (ac3fe93dd8 and a62e468822) already share one transport. The mounted shell, actual inbox and toast bridge opened one subscription. Leaving the inbox preserved shell toasts; leaving the shell closed the subscription exactly once. The added regression passed with all 79 lifecycle, toast and connectivity cases on the dev implementation. One separate controlled check delivered the same event ID again after the toast flushed. Dev displayed a second toast despite using one transport. The identical check passed on the follow-up in https://github.com/rmusser01/tldw_server/pull/3767, which suppresses the replay at the provider. The audit acceptance criterion for single delivery depends on that repair.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Verified the upstream Prompt Studio, Settings, Media Analysis, Quick Ingest and two Repo2Txt repairs. Added regressions covering every Settings navigation destination, the Data Management keyboard journey, and the lifetime of the shared notification transport. The upstream transport repair still needed the replay handling submitted in PR #3767 to guarantee one toast per event ID.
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
