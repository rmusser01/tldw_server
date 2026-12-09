---
id: TASK-16065
title: Remediate WebUI /media UX audit findings across Horizons 0-2
status: Done
labels:
- webui
- media
- ux
- adr
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Implement all findings and owner product decisions 1-6 from the Senior HCI/UX audit of /media and adjacent library surfaces across Horizons 0-2. ADR required: yes (Docs/ADR/143-media-library-ia-server-collections-and-multimodal-boundaries.md).
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Horizon 0: Chrome strip consolidation, lazy Document Intelligence without POST /insights side effect, inline annotation edit replacing window.prompt, broken handoffs (/notes, /media-trash, /media-collections->/knowledge), filter/keyboard/modal/version/read-along bug fixes, PDF/EPUB -> Document Reader CTA, clickable URLs, WCAG AA dark-mode contrast and a11y fixes
- [x] #2 Horizon 1: Unified single-scroller rail + Right Inspector Drawer, Reading List rename + /items -> /reading redirect, Notes toggle removed from /media, server-backed /api/v1/media/collections + 1-click local import, batch reading-progress & server collection/favorite filtering, Range-capable media streaming transport + sticky synced transcript player, inline metadata editing, SSE recent imports, linked chats & annotated PDF export
- [x] #3 Horizon 2: Media embeddings readiness & semantic search mode, structured Claims & FVA verification tab, /media-multi consolidation into /media?view=compare with /media-multi & /review redirects, unified ingestion discovery
- [x] #4 Verification: Targeted frontend Vitest suites, backend pytest suites, frontend typecheck, and Bandit security scan pass with zero regressions
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR-143 accepted and registered in Docs/ADR/README.md. Implemented all Horizons 0-2 backend contracts, frontend UI/UX remediations, and route taxonomy updates.
Live Browser UAT (2026-12-05, desktop 1440x900 + mobile 390x844, dark/light) against isolated ADR-143 FastAPI backend + Next.js WebUI: caught and fixed 2 real issues before PR: (1) replaced common:loading (object {title,description,content} in en/common.json) with common:loading.title in ContentViewerMetadataEditor.tsx, ContentViewer.tsx, and ViewMediaPage.tsx; (2) added GET /api/v1/media/collections, GET/PATCH/DELETE /api/v1/media/collections/{id}, and DELETE /api/v1/media/collections/{id}/items/{item} to isServicePromptRequestPath in service-prompt-scope-error.ts (+11 unit tests, 288/288 passing). Re-verified all 5 UAT parts with 0 console errors and 0 unexpected 4xx/5xx responses: chrome cleanup, Quick Ingest signposts + document upload, unified ContentViewer header + Right Inspector Drawer (Info/Claims/lazy Intel/Versions), server-backed collections (POST 201, GET collection_id 200, DELETE 204 + legacy local migration banner), Compare view (/media?view=compare), redirects (/media-multi, /review, /items -> /reading, /collections Reading List, /media-trash?from=media), and mobile 390x844 zero horizontal overflow.
Renumbered from TASK-16053 to avoid collision with open PR #3241.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Completed all Horizons 0-2 remediations for WebUI /media and adjacent library surfaces per ADR-143 and owner product decisions 1-6. Backend: added POST /api/v1/media/progress/batch, DELETE /api/v1/media/collections/{id}, DELETE /api/v1/media/collections/{id}/items/{item_id}, server-side collection_id filtering on GET /api/v1/media & POST /api/v1/media/search, and HMAC-SHA256 signed Range-capable POST /api/v1/media/{id}/file-token + GET /api/v1/media/{id}/stream. Frontend: consolidated stacked chrome strips into a single-scroller Left Rail + toggleable Right Inspector Drawer (Info | Claims | Intel | Versions), added Document Reader CTA, Listen (TTS) toolbar button, sticky synced audio/video player with Download fallback, lazy per-tab Document Intelligence (explicit Generate insights CTA, clickable DOI links, inline annotation edit/delete), Embeddings readiness + inline bibliographic metadata editor + linked document chats, structured Claims + FVA verification tab, Semantic search mode, server-backed collections with 1-click local import, removed Notes toggle from /media (deep-linking created notes to /notes?note=<id>), consolidated Compare view into /media?view=compare with /media-multi and /review redirects, renamed /collections to Reading List, redirected /items to /reading, reclassified /content-review to Ingest Drafts, and added Quick Ingest signposts to /sources/new and /watchlists. Verification: backend pytest (3/3 ADR-143 contract tests + 6/6 existing media file/listing tests), Bandit (-ll: 0 medium/high issues), frontend typecheck (0 errors in touched files; 8 pre-existing unrelated errors in Flashcards & Prompt Studio), frontend Vitest (all touched Media, Review, and route-metadata test suites passing including new MediaUxRemediation.adr143.test.tsx).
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
