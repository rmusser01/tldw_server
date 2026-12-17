---
id: TASK-16684
title: Avoid false completion announcements for empty Chat replies and local source
  notices (#3132)
status: Done
labels:
- frontend
- accessibility
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
After a stream settles the message row can announce Response complete alongside its empty-response status or a local retrieval notice. Align the cue with a real reply on both Chat clients.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 An empty reply or selected-source diagnostic does not trigger successful completion after streaming or processing.
- [x] #2 A following real response still announces once and non-text replies remain eligible.
- [x] #3 Verify shared and standalone announcements and the browser accessibility tree.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. This reuses the existing Chat visibility and local retrieval checks in the shared announcement flow. All five new cases reproduced false success before the fix. In apps/packages/ui, bunx vitest run --maxWorkers=2 Message.error-recovery.integration message-visibility ChatReplyAnnouncer Playground.transcript-log.integration body.message-memo local-rag-diagnostic passed 200/200. node scripts/check-chat-notes-copy.mjs --all passed. In apps/tldw-frontend the cold WebUI build exceeded 120s so I started the same local webpack server separately on port 18684. TLDW_WEB_AUTOSTART=false TLDW_WEB_URL=http://127.0.0.1:18684 ./node_modules/.bin/playwright test e2e/smoke/chat-message-views.spec.ts --project=chromium --grep 'only a settled answer|keyboard readers|compatibility headings' --timeout=180000 --workers=1 --retries=0 passed 3/3. Synthetic store updates retained draft focus, exposed one completion cue in the accessibility snapshot only after success and preserved the heading outline and virtual history navigation. Side panel covered at component level. node scripts/check-shared-hooks.mjs passed 7018 files with zero failures, scoped tsc and tsc -p tsconfig.strict.json passed, node scripts/check-strict-ts-ratchet.mjs passed 30 files. git diff --check passed. No native screen reader session. No Python changes for Bandit.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Withhold successful completion for empty replies, cursor placeholders, system rows and local source diagnostics. Keep empty recovery visible and announce image-only replies and subsequent successful answers.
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
