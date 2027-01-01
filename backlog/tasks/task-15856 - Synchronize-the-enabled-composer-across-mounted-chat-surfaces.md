---
id: TASK-15856
title: Synchronize the enabled composer across mounted chat surfaces
status: Done
labels:
- chat
- webui
- extension
- settings
references:
- TASK-15723.403
- https://github.com/rmusser01/tldw_server/pull/3732
- https://github.com/rmusser01/tldw_server/pull/3821
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
The Enable new composer preference uses direct localStorage and a shared server profile. The writing control, the main chat and the extension sidepanel can disagree while mounted because same-document writes do not emit a browser storage event and a returning surface never refreshes its profile. Update the enabled preference for every mounted consumer and reconcile on returning to the surface.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 A click on Enable new composer updates the existing Settings control and two mounted composer consumers in the current document and sends exactly one profile PATCH.
- [x] #2 A same-origin storage event updates both recipients without an echo write, and a reactivated separate origin observes the shared profile via focus or visible state without sending a PATCH.
- [x] #3 Keep offline and 0/1 local storage behavior, ignore stale responses after any newer local choice, and remove observers on unmount. Keep initial enabled and variant profile reads coalesced.
- [x] #4 Verify the actual Markdown and Sticky Chat Input storage paths independently of the direct composer writer and record upstream receipts.
- [x] #5 Clearing an area through the WebUI Plasmo writer resets mounted readers for that area. Separate sync/local and tab-session settings remain isolated, and a foreign localStorage clear reconciles current values.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Audit TASK-15723.403, #3732. No new ADR is needed. This retains the existing WebUI/extension localStorage and shared profile contract. Plan: reproduce with the actual writer and two mounted readers, protect local changes and refresh on activation, then verify separate browser origins and established shell/Markdown paths.
Baseline dev c5549047dd: the real Enable new composer checkbox sent one PATCH but two mounted sibling recipients remained false. A changed shared profile was ignored on reactivation. A pending older profile request could also be reused instead of fetching the reactivated origin. Preserve legacy 0/1 local storage, offline startup, native storage events and the single initial profile request shared with the variant selector.
Native Chromium: two origins, three tabs, two recipients and the real settings checkbox in each document. Keyboard Space on the writer updated that document and the same-origin tab via the native storage event. Reactivating the other origin applied the shared preference. Exactly one credential-free fixture PATCH, no page errors. Mounted regressions cover hidden/visible and focus, pending writes, discarded older reads, removal of listeners and no echo writes.
Upstream 661b76c144 / 4755c56047: the actual Bold color setting updated both production Markdown previews to rgb(var(--color-accent)); Sticky Chat Input updated the mounted chat scroll owner and the Settings-to-chat destination with the same outer shell owner. The inner layout remounts on entry to /chat to add HistorySelectionProvider. Independent local/sync and stale hydration controls pass. A separate direct Plasmo clear still left already-mounted consumers stale; it is outside this direct composer repair and remains under the audit finding.
583 shared composer/settings tests, 68 WebUI storage/shell tests and three real writer/consumer fixtures passed, plus the Chromium workflow. Scoped TypeScript, package ESLint, whitespace and canonical task checks passed. No changed Python for Bandit, no REST or documentation contract change.
After the direct composer implementation, a mounted set/remove/clear fixture found that Storage.clear bypassed the shared watch path. Complete this independently confirmed part of audit .403 as a separate commit in the same follow-up PR.
Completed the clear case in a second commit. Plasmo area clears publish removed values, including the WXT Reset Settings writer. Separate session watchers stay isolated; a foreign raw clear reconciles current values. Native two-tab Chromium confirmed Plasmo clear, WXT local clear, foreign native clear, sync/session isolation and no browser errors.
Final candidate verification: 583 shared UI tests, 271 WebUI extension/layout tests, four real settings/Markdown/shell fixtures, native three-tab composer and two-tab storage journeys. Scoped TypeScript, ESLint, whitespace, canonical task format and ID checks passed.
Review PR #3821 includes the mounted composer synchronization and the WebUI settings reset. Both were verified in native Chromium and with the scoped TypeScript, lint and Vitest checks recorded above.
Combined verification with other audit batches exposed a WebUI test double missing storage events. Rechecking the app shell and every existing unit fixture that replaces the browser shim as well as the real storage bridge.
Four app shell and Help suites failed when loading their partial wxt/browser test doubles. Removed the unused doubles so the suites exercise the normal WebUI storage shim, including storage.onChanged. All 129 cases in ten app shell, Help, flashcards, language, and storage suites passed. Scoped ESLint passed. No production files changed in this verification fix.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
The mounted composer receives same-document settings changes and revalidates its shared profile when active, with one PATCH per user edit. Plasmo readers see direct clears and the WebUI Settings writer; independent sync and session values retain their scopes.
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
