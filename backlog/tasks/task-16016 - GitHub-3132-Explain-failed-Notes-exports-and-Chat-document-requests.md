---
id: TASK-16016
title: 'GitHub #3132: Explain failed Notes exports and Chat document requests'
status: In Progress
labels:
- frontend
- accessibility
- copy
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Report a first-page Notes export request failure as an error in Markdown, CSV, and JSON. Reuse a shared error-toast formatter for Notes exports and Chat document requests.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 First-page errors show a plain export failure with relevant recovery instructions. Empty libraries, partial exports, and cancellation keep their own outcomes.
- [x] #2 Chat document request error toasts also use shared recovery copy and omit raw request information.
- [x] #3 Show shared recovery guidance for Notes import, tag management, manual link, and Trash request failures.
- [x] #4 Keep the result of an accepted import distinct from a later list refresh failure.
- [x] #5 Map the structured request-scope-change error to plain recovery text.
- [x] #6 Keep unsent composer text after a structured scope refusal before admission, subject to the original draft and account guard.
- [x] #7 Give Notes task updates, title suggestions, and local editor assist readable failure feedback. Display the task conflict notice for version rejections.
- [x] #8 Show plain recovery guidance when Chat image refinement, generation, or settings reads fail. Preserve the current prompt and settings.
- [x] #9 Explain failed character streaming and opening a linked Chat from Notes using shared recovery guidance, with existing ownership, timeout and model setup cues.
- [x] #10 Restore still-owned side-panel drafts after an explicit scope refusal while preparing RAG or vision, with the same plain explanation as full Chat.
- [x] #11 Keep unsent compact website drafts after Stop or an explicit scope refusal during context preparation. Use shared recovery copy for compact website, vision, and preset request failure toasts.
- [x] #12 Explain failed Notes study-pack and flashcard transfers in plain language while preserving browser storage guidance and silent cancellation.
- [x] #13 Restore the original composer draft after a confirmed failed saved-chat settings read before admission on full Chat and compact Chat.
- [x] #14 Use shared recovery guidance for saved character, Compare, and other Chat failure notifications and queued-send feedback. Preserve the existing saved action hints, admission recovery, and internal statuses.
- [x] #15 Chat and side-panel attachment checks show shared, actionable recovery when the request fails. The composer displays the blocked reason without requiring users to open per-file settings.
- [x] #16 Confirmed scope mismatches in saved roleplay and native character requests produce shared server or account recovery copy before dispatch. Saved roleplay restores a draft only while its original source is current.
- [x] #17 Notes Studio creation and regeneration failures show shared recovery instructions. If creation succeeds but the note cannot open, the notice identifies it as created.
- [x] #18 Full Chat and side-panel Continue show shared recovery guidance for an unexpected rejected action. A retired conversation or cancelled request does not publish a stale error, and a saved action never falls through to ordinary Continue.
- [x] #19 Both Chat character pickers explain failed card imports without showing raw details. Bad files have an actionable hint, and a confirmed image-only retry uses the same recovery copy.
- [x] #20 Both Chat character pickers give local guidance for unreadable mood images and shared request guidance for failed portrait updates and removals. If a portrait change is confirmed before a refresh fails, the notice confirms it was saved. A rejected favorite update in full Chat gives shared recovery guidance and restores its optimistic cache.
- [x] #21 Both Chat pickers explain unreadable persona images and rejected browser writes without showing raw errors. A failed save or removal keeps the previously stored image visible. Removal is confirmed after persistence, and a failed portrait-visibility write identifies an already saved image.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Q14 and related Notes export defect NL-02. Reuse the shared backend failure classifier for localized toast recovery. A failed first request currently returns an empty collection and bypasses the bulk export error handlers. No ADR is needed because this reuses the established request and translation contracts.
Issue: https://github.com/rmusser01/tldw_server/issues/3132. All 33 focused Notes export, Chat drawer, and error formatter tests passed. The backend classifier suite passed as well. All 14 checked English error strings match the extension mirror and the copy lint from #3735 passed. The full Playground mirror test finds the same two unrelated ACP keys missing on dev and this branch, already covered by #4199. Scoped ESLint reported no new findings and shared UI typecheck matched the 12 existing diagnostics. Bandit found no Python in the touched scope.
Final verification passed all 57 focused tests. The Chat request-toast test is independent of the drawer typography tests so the related draft remains mergeable.
Draft PR: https://github.com/rmusser01/tldw_server/pull/4240. Trial merges with the copy lint, drawer typography, Notes save copy, and #4199 were clean. The full English Playground mirror matches in the #4199 trial merge.
Continuation on the same latest-dev base and the existing unreviewed #4240 draft. The next changes apply its shared toast formatter to Notes management. Keep the transport scope detector and known conflict behavior intact. Use explicit refresh error handling after an accepted import so a retry does not imply that the write failed.
The shared scope-change recovery also covers the native Chat submit and per-model reply notifications. Keep saved-reply recovery and request cancellation behavior in their existing owner-aware branches.
The extension passed 192 focused tests across Notes management, export, Chat submit and document requests, and the shared formatter. Verified all 30 English request-feedback keys in the extension mirror and ran the pending Chat and Notes copy lint. Scoped ESLint and shared UI typecheck introduced no findings. Bandit found no Python in the touched scope.
Q14 and §10.4: mark the verified prompt and Compare title preflight cases as restorable. Reuse the submission result and check the live source before changing composer state.
The Chat composer restores its own draft after a typed scope refusal during prompt loading or Compare title generation. The submitted result includes the originating account and view check, and both composers check it again before restoring text. All 250 focused tests passed. The 30 updated English strings match the extension mirror. Scoped ESLint found no new warnings or errors, and shared UI typecheck reported the same 12 dev diagnostics. The diff copy lint passed; Bandit found no Python in the touched scope.
Q14 follow-up for the remaining direct error messages in the shared Notes editor. Reuse the request recovery formatter for task and title requests and use localized retry copy for local assist.
Notes title suggestion and checkbox write failures now use shared request guidance. A version rejection keeps the existing conflict action. Local assist uses localized retry copy. All 420 focused tests passed, and all 33 changed English strings match the extension mirror. Scoped ESLint introduced no findings, shared UI typecheck matched the 12 dev diagnostics, the diff copy lint passed, and Bandit found no Python in scope.
Q14 follow-up: apply request recovery copy to image generation, character reply fallbacks in full Chat and side panel, and opening a linked Chat from Notes. Use local recovery copy for reading saved image settings and empty image prompt results.
The compact RAG/vision sender has its own pre-admission scope lease in useMessage. Classify its typed scope refusal through the same formatter and return the original composer fence.
The latest pass adds shared recovery copy for image requests, character reply fallbacks, and opening linked Chat from Notes. Compact RAG and vision return the original draft guard on a typed scope rejection before admission. The targeted suites passed 606 tests in 20 files. All 36 updated English strings match the extension mirror. The patch copy lint passed. Scoped ESLint and shared UI typecheck matched the baseline; Bandit found no Python.
Q14 continuation. Legacy compact website retrieval can roll back an unadmitted question and return a value interpreted as success. Return the original draft guard for verified pre-answer scope refusals, preserve the stop action, and use shared recovery copy for the remaining compact stream fallbacks. Preserve authored local transfer guidance while routing Notes transfer request errors through the shared formatter.
The compact website composer rolls back its optimistic turn on Stop or a typed scope refusal before dispatch and returns the original draft guard for restoration. Compact website, vision, and preset failure toasts use the shared request formatter. Notes transfers preserve the messages authored for browser handoff failures and give shared recovery copy for request failures. The focused suite passed 439 tests in 14 files. All 38 changed English keys match the extension mirror. The patch copy lint passed, scoped ESLint added no findings, and Bandit found no Python.
Q14 follow-up for saved character and Compare. Restore only a true pre-dispatch NativeHistorySettingsReadError for a still-owned composer. Keep existing specific saved action and roleplay guidance and supply plain recovery text to the queued request instead of displaying raw transport details. Admitted or uncertain replies keep their existing recovery records.
A failed saved-chat settings read returns the original composer fence when the failure is known to predate admission. Stop during the read stays quiet and returns a normal cancellation. Saved character and Compare request failures use shared recovery feedback in notifications and queued sends while retaining the original machine outcome for callers. The final suites passed 1,004 tests across 12 files. All 38 updated English keys match the extension mirror. Scoped ESLint, copy lint and the base typecheck comparison passed. Bandit found no Python.
Q14 attachment follow-up on current dev. Reuse the established request classifier for attachment checks and show the resulting reason in the shared document choices. Preserve healthy attachments, existing capability decisions, and the retry/remove flow. No ADR needed because the attachment contracts and error-classification policy stay in place.
Chat and the side panel now use shared request recovery for failed attachment checks. The document choices show a failed check in the composer and still expose each file reason when expanded. The regression run passed all 144 tests in 13 files, including a real side-panel form. All 41 changed English locale values match the extension mirror. Copy lint and scoped ESLint found no new issues, and shared UI typecheck matched the existing 12 dev diagnostics. Bandit found no Python in the touched scope.
Q14 scope feedback follow-up. Emit the existing structured scope refusal for verified owner mismatches. An obsolete conversation or scene selection keeps its own outcome. Preserve the existing request fences and recovery journal. No ADR is needed because the shared error contract already covers this refusal.
Saved roleplay and native character setup now use the shared structured scope refusal for confirmed server or account mismatches. Tests distinguish mismatches, an invalidated account, and a stale scene or conversation. The original roleplay draft can be recovered before admission while its source remains current. The combined attachment and scope regression run passed all 962 tests in 20 files. Scoped ESLint and the pending copy lint passed, shared UI typecheck matched dev, and Bandit found no Python in scope.
Q14 Notes Studio follow-up. Use the existing Notes request reporter for derivation and regeneration. An accepted derivation is tracked separately when refreshing or opening the resulting note fails. No ADR is needed because this changes feedback around existing operations.
Notes Studio creation and regeneration refusals use the shared Notes request reporter. A note created successfully is acknowledged when opening it fails. Final runs passed 962 Chat tests and all 16 Notes Studio tests. Regeneration refusal was also verified in isolation. All 42 changed English strings match the extension mirror. Scoped ESLint and copy lint added no findings, shared UI typecheck matched the 12 existing dev diagnostics, and Bandit found no Python in scope.
Continued Q14 on the current draft against origin/dev. Route a thrown Continue action through the existing shared request-error formatter, preserve recognized saved-reply refusal copy and request ownership, and exercise both public action paths. ADR assessment remains unchanged because this uses the existing request error and chat ownership contracts.
Both public Continue paths report a rejected action through shared request guidance and keep existing saved-reply refusal copy. The side panel retires notifications when its owner changes and stays quiet on cancellation. Verified 847 tests across 11 Chat files, the 43 English mirror entries, scoped ESLint, the pending copy lint, and Backlog format. Shared UI typecheck matched the 12 dev diagnostics and Bandit found no Python in the touched scope.
Q14 character-picker follow-up. Route the two direct card-import entry points through the shared request formatter. Keep the existing local size check, image-only confirmation, and accepted import flow. For unconfirmed outcomes, send users to the character list before another import. No ADR is needed because this uses the existing import and request-error contracts.
Full Chat and the side panel use shared request guidance for rejected character imports. Invalid-card responses recommend checking the file, and generic uncertain outcomes point to the character list before retry. The image-only confirmation and its confirmed retry are covered. Passed 896 tests in 16 files, the 46 English mirror entries, scoped ESLint, copy lint, and Backlog format. Bandit found no Python in the touched scope.
The combined character-import and Continue check reproduces the same 12 shared UI typecheck diagnostics as the dev baseline.
Q14 portrait and favorite follow-up. Treat the portrait write acknowledgment as the boundary between a failed or uncertain update and a confirmed write followed by a failed picker refresh. Keep validation, expected-version checks, selection behavior, and favorite cache rollback. The existing UI request-error and version contracts apply, so no new ADR is required.
Both Chat character pickers distinguish unreadable mood images, rejected changes, and confirmed writes followed by a list refresh failure. The full Chat favorite update retains its cache rollback on a rejected write and uses shared request recovery. Passed 907 tests in 16 files, the 51 English mirror entries, scoped ESLint, copy lint, and Backlog format. Bandit found no Python in the touched scope.
Final shared UI typecheck reproduced the same 12 dev diagnostics.
Q14 browser-local persona-image follow-up. The WebUI adapter applies optimistic render state before persistence, while native Plasmo waits for the backing write. Use the existing storage adapter, default area and stored keys directly for these actions so durable storage confirmation governs feedback and existing watchers publish the result. The shared durable-backend guard already covers both adapters. No ADR is needed because the storage contract and settings keys are unchanged.
Both real picker entry points report unreadable images and browser-storage failures with plain recovery guidance. Direct writes on the existing adapter leave the stored image visible on rejection and notify existing picker and message readers after acceptance. Removal confirms after persistence, and an image that was stored stays reported as saved after a failed portrait-visibility write. The combined run passed 933 tests in 19 files, including real WebUI and native Plasmo storage coverage. All 54 changed English strings match the extension mirror. Scoped lint, copy lint, and canonical task format passed. Shared UI typecheck matched the 12 existing dev diagnostics and Bandit found no Python.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Notes actions and Chat document, image, linked Chat, character, comparison, and compact reply failures show localized recovery guidance. Notes transfers explain request refusals and browser handoff problems. Chat restores a still-owned draft after verified prompt, Compare title, compact RAG, vision, website context, and saved-chat settings refusals before admission. Stop during website or saved-chat settings preparation returns the unsent question to its composer. Queued Chat failures use the same recovery guidance as request notifications. Both Chat composers explain failed attachment checks beside the document controls. Verified server or account mismatches during saved roleplay and native character preparation use shared scope recovery, and saved roleplay retains an unsent draft only for its current source. Notes Studio explains rejected requests and confirms a successfully created note when opening it fails. Rejected Continue actions use localized recovery in both Chat surfaces while the originating chat is current. Character card imports in both Chat pickers use localized recovery and keep the image-only confirmation flow. Both character pickers explain mood portrait failures and confirm acknowledged changes when refresh fails. Full Chat explains failed favorite updates while restoring the cache. Persona image writes and removals in both Chat pickers use explicit browser-storage recovery and report confirmed writes accurately.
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
