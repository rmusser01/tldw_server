---
id: TASK-15668
title: Redesign Quick Ingest preset settings for predictable destinations, providers
  and reset recovery
status: Done
labels:
- webui
- quick-ingest
- accessibility
references:
- https://github.com/rmusser01/tldw_server/pull/3643
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Address the standalone settings review. Make future-run destinations and provider prerequisites predictable and the preset editor usable on phones and by keyboard.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Select one named preset, edit one named region and see the current destination above optional controls on a phone. Shared OCR follows the editor.
- [x] #2 Choose Save to Media, Create review drafts or Extract without saving and see provider guidance next to Analysis. Preserve existing stored settings and verify a new ingest uses the saved choices.
- [x] #3 Reset one named preset or all three, see which were reset, and undo without overwriting unrelated changes.
- [x] #4 Verify settings persistence, keyboard and phone layout, and publish desktop and mobile screenshots with the PR.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Plan: exercise the existing options flow and capture failing page behaviors, implement the editor on the existing preset and OCR storage keys, then verify the fresh-ingest handoff and publish browser evidence. ADR required: no. This is a presentation change to existing settings, storage, provider and ingest contracts.
Implementation preserves the existing preset map and shared OCR keys. The editor exposes the three destinations, missing-provider guidance, one keyboard-navigable preset region and searchable advanced fields. Reset receipts name the affected presets and offer Undo. Preset writes are ordered, and failures retain a retry path. Tests reproduced the prior missing controls, delayed-write data loss and reset/Undo failures. The final focused run passed 450 tests across 21 suites.
Verified fresh session handoff at the WebUI request boundary using a controlled API. The saved Standard preset sent ephemeral extraction with analysis and the chosen provider. A mobile WebKit run passed keyboard preset changes and reset recovery. The 390px page keeps Destination in the first viewport without horizontal scrolling. Final desktop and phone captures are in Docs/Design/assets/quick-ingest/preset-settings/. Frontend typecheck, scoped lint, English catalog parity, guide parity and diff checks passed. Bandit had no Python source in the changed frontend scope.
Published the settings-only PR against dev with both screenshots. Final browser runs passed on desktop Chromium, phone-sized Chromium and mobile WebKit. Provider placeholder contrast measured 8.27:1 in the captured dark theme. Native physical screen-reader validation of the modal is tracked separately in TASK-15667.
PR #3643 frontend shard 7/8 failed at the deferred storage-write test because CI uses Node 20.20.2 and Promise.withResolvers is unavailable. Reproduced the same TypeError locally on Node 20.19.5, then replaced the test fixture with a Promise constructor and a captured resolver. All 13 preset tests and all 62 tests in the six-file CI shard manifest passed on Node 20.19.5. Scoped ESLint passed, and Bandit reported zero Python lines in the touched frontend directory. Failed job: https://github.com/rmusser01/tldw_server/actions/runs/45853247117/job/140040746495
PR review follow-up: reproduce overlapping writes between two preset editors, serialize the shared preset map transaction for WebUI and extension storage, and align extract-only help with both result surfaces. Existing preset format and storage key remain in use.
Reproduced overlapping Undo and destination edits in separate editors. The red test lost the second editor’s change. The read, update and write now hold an origin-wide Web Lock. Self-hosted HTTP pages can use an exclusive transaction on the existing IndexedDB settings table. The native preset key and map are unchanged, and the launcher and wizard only read that key. Updated extract-only help in both English catalogs for the WebUI and extension receipts. Chromium verification opened two independent instances of the production hook and held concurrent writes. Both values survived with WebUI localStorage, native extension chrome.storage.sync and WebUI IndexedDB locking with Web Locks disabled. Both focused suites passed (17 tests), scoped TypeScript and ESLint passed, and the English strings matched. Bandit cannot parse TypeScript. ADR assessment: no new ADR; coordination uses existing browser storage and the existing settings table without a schema change.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
A single named preset editor exposes destination, provider requirements and searchable advanced controls. Single and all-preset resets report their scope, support Undo and recover from storage errors. The settings-to-ingest journey confirmed the selected mode and provider reached the outgoing request. PR #3643 includes the desktop and phone captures.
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
