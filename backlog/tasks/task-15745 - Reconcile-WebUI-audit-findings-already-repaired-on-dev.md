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
- [x] #3 Build the startup-template footer test (.413) with the same persisted bundle constructor as the shipping workflow and exercise modal actions and legacy data in both canonical Vitest targets.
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
Document reader chat (.218 and .219), verified on dev 99bb66c1ae. The current tab owner rejects an old asynchronous load after unmount or a document change. In mounted tests with the real chat store, selecting an unrelated conversation and retrieval source 301 after leaving the reader survived the late history read. Switching document A to B while A was pending kept the hydrated B transcript and retrieval selection when A returned last. Changes 2ae95462f1 and 376bfde71c introduced owner-bound browser and server conversation tabs. The old Clear history control from .219 was retired by 2ae95462f1. New chat opens a fresh tab and leaves the original transcript available by selection. Verified that action with a previously saved transcript. The original deletion acceptance criteria are superseded for this reader design. These checks exercised 27 existing hook and component cases plus three independent mounted controls.
Media Inspector pending renders (TASK-15723.101) were repaired by 4d7b378870 under TASK-15046. On 99bb66c1 the mounted real query observer rendered twice on cold start and four additional times through an uncached search, with no render cascade. The reversed A/B response from .109 also stayed on the active row and total on dev. Cached-hit and failed-current totals from that separate finding remained reproducible and are being repaired under TASK-15762. Three Chromium workflows and the 825 shared Media and Review cases also verified unavailable and genuinely empty servers.
Watchlists query ownership (.316, .508, .509, .511) was repaired by 5c18215a52 under TASK-13950.40.1. On dev 99bb66c1, four separate mounted workflows used the real account-keyed query provider and transports that could still resolve after cancellation. Delayed alert searches and a retired page-two error preserved the newer search and page-one rows. A monitor list preserved the newer workspace and page, rows and totals for late success and error. A reopened monitor preview kept its own result and restored keyboard focus. Switching workspaces retired old rule controls; the saved mutation targeted workspace 84 and rule 82 only. The original probes produced twelve expected outcomes and separately reproduced the missing preview error. Fourteen expanded replay checks passed after the preview fix; three native Chromium workflows used controlled HTTP. The missing error and the two first-page catalogs remained separate findings under TASK-15766 and TASK-15767.
Nuance for Watchlists .511. A delayed rule-list response can no longer replace the active workspace. A separately reproduced case kept an already-open rule editor and its selected filter across a workspace switch. The catalog follow-up TASK-15767 tracks that remaining mutation target and filter retirement. The earlier query-order result is limited to the original reproduction.
Test coverage in .233 and .234 is restored on dev. c447d1706e gave the revision queue jsdom a real HTTP origin. 8ac5f346d8 supplied a MemoryRouter with /data-tables around the actual connection gate. On a fresh frozen 99bb66c1 installation, both the WebUI and shared package runners passed 31/31 tests each across WritingRevisionQueue (9), neighboring writing utilities (17), and the actual Data Tables golden path (5). The latter still exercises the default tab and create route. The old snapshot-state failure (.238) is reconciled separately in TASK-15768, with unchanged snapshot file hashes.
The shipping Next router bridge already reconciles awaited framework navigation (.11). The change originated in 4baee0a53b and was retained by 542a8f18e8. On dev 99bb66c1 all 19 router assertions passed with zero unhandled errors. On the separate integration-command correction (TASK-15769), those same 19 assertions passed through the documented WebUI Bun command, and the independent admin entry point ran its own 37 assertions.
Startup template footer (.413): dev fixed the missing systemPrompt but retained a cast and a character with no ID. Running that object through the persisted-data normalizer lost the Guide identity and failed the mounted modal assertion. The fixture now uses createStartupTemplateBundle and a real character ID. The modal shows Character: Guide and the original delete, cancel and apply assertions pass. On the fresh dev lock the WebUI and shared package commands each passed 20/20 tests across the six modal cases and three neighboring legacy, prompt-mapping and saved-role-play suites.
Media Inspector mount cost (.125) is repaired upstream by eececd2671 (TASK-13524). With current dev and a fresh frozen lock, all 23 media search mount-cost, performance and cache checks passed. Mount requested a single 20-row media list and no 50-row discovery pages. The separate page-two navigation test made one listing read. The canonical behavior retires the unscoped pre-account cache (645e58c6a7) and derives filter values from observed rows. An otherwise unseen type on a later page is not offered on the first page; the original global type-discovery condition remains open. The old unscoped cache should not be restored to satisfy it.
TASK-15723.126 follow-up: commit 8ac5f346d8 restored the MemoryRouter for all eight original Chat Workflows cases. Current WebUI runs retaining all role and accessible-name assertions exceeded the default five-second limit on up to five of those eight cases while Ant Design generated style sheets for jsdom. A probe using its CSS-free unit test mode passed all eight. Verify this narrowly scoped fixture change in both packages and mutate the chat navigation handoff before closing the historical harness finding.
Verified TASK-15723.126 in both default package runners. The test-only Ant Design ConfigProvider uses zeroRuntime for the workflow fixture. All eight original Chat Workflows cases passed through the WebUI command and all eight passed in the shared package, with the usual five-second limit, real MemoryRouter, production controls and original role/name assertions. A temporary copy of the production component with the navigation call removed failed its original free-chat assertion with zero navigation calls. No package configuration or production workflow code changed. Case-only results and the prior timeout comparison are recorded in PR #3758.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Reconciled repaired, superseded and partially repaired audit cases in Prompt Studio, Settings, Media Analysis, Quick Ingest, Repo2Txt, Notifications, reader chat, Media Inspector, Watchlists, Writing and Data Tables. Added regression coverage for Settings navigation and keyboard entry and the shared notification transport. The dated-group chat deletion helper, previously open Watchlists editor, and notification replay were recorded separately from the repaired behavior. The new reader chat tab preserves previous conversations. TASK-15768 verifies the current canonical dependency graph and snapshot ownership.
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
