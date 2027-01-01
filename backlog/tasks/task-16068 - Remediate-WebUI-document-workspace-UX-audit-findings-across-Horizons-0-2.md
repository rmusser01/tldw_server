---
id: TASK-16068
title: Remediate WebUI /document-workspace UX audit findings across Horizons 0-2
status: Done
labels:
- webui
- document-workspace
- ux
- adr-146
references:
- Docs/ADR/146-document-workspace-reader-ia-pdf-geometry-and-study-boundaries.md
- IMPLEMENTATION_PLAN_document_workspace_ux_remediation.md
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Implement all findings and recommendations from the independent Senior HCI/UX audit of /document-workspace across Horizons 0, 1, and 2, applying owner product decisions 1B (Generate document in + Open split menu), 2B (optional PDF highlight rects_json + quote anchors with canvas overlay and native highlight PDF export), 3B (fix embedded QuizPanel onto canonical Quizzes API + unified Study tab with Quiz/Flashcards handoffs), 4B (auto-collapse OptionLayout ChatSidebar + 1-click Zen Mode Z), and 5B (unified cross-DB All Highlights read/search bridge via GET /api/v1/media/annotations while keeping separate Media_DB_v2 and Collections_DB write tables).
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Horizon 0: Fix QuizPanel API contract, phantom Tailwind tokens, DocumentPickerModal server filter, keyboard shortcuts & ViewerToolbar page input, /media<->/document-workspace bridges & 404/422 fixes, inline ModelSelect & Open in Chat link, mobile/tablet Tools labeling, wire useDocumentFigures, relocate Generate document into + Open menu
- [x] #2 Horizon 1: Add Focus/Zen Mode (Z), auto-collapse ChatSidebar, single-doc tab bar hiding, xl 3-pane threshold, unified Left Explore & Right Tools tabs without double More dropdowns, EPUB rendition/TOC overhaul, PDF Fit-Width/Fit-Page/Dark-Sepia/Search/PagesTab fixes, mobile doc switcher, WCAG 2.2 AA & 44px touch targets, Cloud/Local chat badges, Highlight+Note, toolbar Page/Chapter Note, Read-current-page TTS + live speed + mini-player, /navigation TOC fallback, enriched CitationPanel, outbound handoffs to /notes, /flashcards, /quiz, /research-workspace
- [x] #3 Horizon 2: Optional PDF highlight geometry (rects_json, quote_prefix, quote_suffix) in document_annotations + PDF canvas overlay + native PyMuPDF add_highlight_annot export, seekable Range streaming in file.py + progressive pdf.js loading, cross-doc GET /api/v1/media/annotations + bulk recent reading progress + figure caption/bbox + Claims badge + unified All Highlights read/search bridge
- [x] #4 ADR-146 authored and linked, Vitest/TypeScript/Pytest/Bandit verification passing
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR check: ADR required: yes; ADR path: Docs/ADR/146-document-workspace-reader-ia-pdf-geometry-and-study-boundaries.md; Establishes durable Document Workspace IA, optional PDF highlight geometry persistence/export, canonical Quiz/Study boundary, Zen chrome policy, and cross-DB read-only All Highlights aggregation.
Verification (2026-12-05): Frontend Vitest 40/40 DocumentWorkspace+Hooks+Highlights files (247/247 tests) and 48/48 Media files (267/267 tests) passed (total 88 files, 514 tests). UI TypeScript typecheck (NODE_OPTIONS=--max-old-space-size=8192 tsc --noEmit) reported 0 errors across all touched files (45 pre-existing errors remain in unrelated Prompt/Flashcards/Watchlists/sidepanel/postcss test files). Backend pytest (TLDW_TEST_NO_DOCKER=1) passed 42/42 SQLite/API tests (5 Postgres-only skipped). Bandit (-ll) scanned 11 touched Python files (2,878 LOC) with 0 Medium/High issues.
Live UAT passed across desktop (1440x900), compact tablet (1024x768 drawers), and mobile (390x844 bottom bar + document switcher) against an isolated local backend + Next.js webpack dev server. Verified PDF upload/open, PDF.js 4.8.69 canvas & Pages thumbnails, Explore tabs (TOC/Pages/Figures/Refs/Info), ViewerToolbar (Zoom/Fit/Appearance/Search/Page Note), Focus/Zen mode (Z), PDF text-selection highlight + interactive [data-testid=pdf-highlight-rect] overlay, Right Tools tabs (Chat/Notes+Export/Insights/Cite/Study), and /collections?tab=highlights -> PDF & EPUB -> Open in Reader (/document-workspace?open=1) auto-open round-trip. Live UAT caught and resolved: single-React webpack alias in apps/tldw-frontend/next.config.mjs, PDF.js worker 4.8.69 sync, ?tab=highlights deep-link reading, HighlightsList {annotations, total_count} response mapping, GET /api/v1/media/annotations + POST /api/v1/media/{id}/file-token service-prompt scope allowlist, and React StrictMode ?open=<id> cleanup.
Opened PR #4409 against dev: https://github.com/rmusser01/tldw_server/pull/4409
Renumbered from TASK-16056 to TASK-16068 to avoid Backlog ID collision with open PR #2538.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Completed full UX remediation of WebUI /document-workspace across Horizons 0, 1, and 2 per ADR-146 and owner product decisions 1B, 2B, 3B, 4B, and 5B. Backend added nullable PDF highlight geometry (rects_json, quote_prefix, quote_suffix) with SQLite/Postgres migrations, native PyMuPDF add_highlight_annot export with legacy fallback and graceful non-page annotation skipping (X-TLDW-Skipped-Annotations), seekable Range streaming in filesystem_storage/file.py, PDF figure caption+bbox extraction, and cross-document GET /api/v1/media/annotations. Frontend added auto-collapsed ChatSidebar + 1-click Focus/Zen Mode (Z), unified Explore (TOC|Pages|Figures|Refs|Info) and Tools (Chat|Notes|Insights|Cite|Study) rails without double More dropdowns, split + Open menu (Library/Upload/Generate PDF draft), xl 3-pane threshold + mobile doc switcher & Tools labeling, interactive PDF canvas highlight overlays + Fit-Width/Fit-Page/Dark-Sepia + cached scale=1 metrics, EPUB rendition/TOC/highlight/keyboard overhaul, canonical Quizzes API wiring + Study handoffs, inline ModelSelect + Open in Chat + Cloud/Local sync indicators, toolbar Page/Chapter Note + Highlight+Note + Save to Notes, TTS Read-current-page + live playbackRate + narration mini-bar, Media Figures thumbnails, and unified Collections All Highlights (Reading List | PDF & EPUB) bridge.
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
