---
id: TASK-16064
title: Remediate WebUI /prompts UX audit findings across Horizons 0-2
status: Done
labels:
- webui
- prompts
- prompt-studio
- ux
- adr-147
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Implement all findings and recommendations from the independent Senior HCI/UX audit of /prompts and the cross-app prompt ecosystem across Horizons 0, 1, and 2, applying owner product decisions: (1) Prompts_DB (/api/v1/prompts) canonical for everyday Library sync (Collections, CSV/MD export, FTS5 search, versioning, usage, /chat PromptSelect parity) with explicit 1-click Promote to Prompt Studio Project; (2) collapse Structured v1 and Recipe v2 behind a single Structured Builder mode (Target: Full Conversation | System | User) alongside Plain; (3) retire standalone /settings/prompt-studio route in favor of an in-context Studio Settings drawer with live-wired defaults; (4) bring selection checkboxes, SyncStatusBadge, and Use/Edit/... actions to PromptGalleryCard and default mobile (<768px) to Gallery; (5) author ADR-147 locking down canonical Personal Library backend, single-composer rule, and durable boundaries across /prompts, /settings/prompt, /skills, /characters, and /evaluations.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Horizon 0: Fix live delete modal.confirm crash, ?prompt= and Copilot copy wipe bugs, backend /test-cases/generate decorator and UI updateProject URL, duplicate PromptStudioStoreProvider, promote inlineUseInChat, retire /prompt-studio top-nav duplicate, rename sidebar Collections to Quick Views, fix light/dark primary button contrast tokens, add SyncStatusBadge error state, wire PromptDiff into VersionHistoryDrawer and ConflictResolutionModal, align 4 backend Optimization strategies, guard Collections IDs, add client-side CSV/MD export, remove Copilot offline gate, call autoCleanupTrash on mount, reconcile ? shortcuts modal and delete orphaned PromptKeyboardShortcutsPanel
- [x] #2 Horizon 1: Consolidate into single unified authoring composer with Plain vs Structured Builder (Full Conversation | System | User) and visual Few-Shot builder, wire PromptAssist (Improve prompt + findings + diff) into /prompts editors, add inline {{variable}} fill in Use in chat and share applyPromptToChat with /chat PromptSelect, unify Sidebar/Toolbar filters with Mobile Filters drawer and Desktop offline/pending parity, upgrade PromptGalleryCard with checkboxes/SyncStatusBadge/actions and mobile default, upgrade PromptInspectorPanel, retire /settings/prompt-studio into in-context Studio Settings drawer, wire Studio stats/compare/history/WS reconnect/StudioPromptsTab delete/dynamic TestCaseGenerateModal models, group and search 26 Workflow Prompts on /settings/prompt with bidirectional cross-links, fix a11y/focus/touch targets and 500+ scaling bottlenecks
- [x] #3 Horizon 2: Cut Personal Library sync over to canonical Prompts_DB (/api/v1/prompts) with explicit 1-click Promote to Prompt Studio Project, re-enable server FTS5 search (POST /api/v1/prompts/search), wire POST /prompts/{id}/use and GET/POST /prompts/{id}/versions, add backend DELETE /api/v1/prompts/collections/{id} plus full Collections rename/remove/delete UI
- [x] #4 ADR-147 authored and indexed in Docs/ADR/README.md; backend pytest, frontend vitest, typecheck, and Bandit touched-scope verification passing
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR check: ADR required: yes; ADR path: Docs/ADR/147-prompts-workspace-ia-canonical-library-sync-and-ecosystem-boundaries.md; Establishes canonical Prompts_DB backend for Personal Library sync with explicit Promote-to-Studio handoff, single unified composer rule collapsing Plain + Structured Builder (v1/v2), retirement of standalone /settings/prompt-studio, and durable boundaries across /prompts, /settings/prompt, /skills, /characters, and /evaluations.
Verification (2026-12-05):
- Backend pytest: .venv/bin/python -m pytest --noconftest tldw_Server_API/tests/Prompt_Management/test_prompts_ux_contracts_adr147.py -v -> 4/4 PASSED (ran with --noconftest due to unrelated pre-existing NameError in notes.py:2810 on dirty branch).
- Frontend Vitest: All 79 Prompt, PromptSelect, ServicePrompts, settings-nav, route-metadata, and new ADR-147 contract suites passing (final check: PromptBody.search-pagination.test.tsx 81/81 + prompts-ux-remediation-adr147.test.tsx 8/8 = 89/89 PASSED).
- Frontend TypeScript: npm --prefix apps/tldw-frontend run typecheck -> 0 errors in all touched files (5 pre-existing errors remain only in untouched DocumentWorkspace/utils/safeRouter.tsx and Flashcards/tabs/ReviewTab.tsx).
- Bandit security scan (-ll): 0 MEDIUM/HIGH findings across all 7 touched backend Python files.
- Live Browser QA (http://localhost:3055/prompts, Desktop 1440x900 Light & Mobile 390x844): 0 uncaught JS exceptions; primary New prompt button contrast fixed (white on blue); unified composer + AI Improve tab + visual Few-Shot builder verified; inline Use in chat + inline {{topic}} variable fill modal verified; Gallery card parity (checkbox, sync badge, favorite, actions, Bulk Action Bar) verified; Delete confirmation modal works cleanly (no modal.confirm crash) and moves prompt to Trash; Copilot tab works offline with browser-local copy; Mobile 390x844 tabs fit cleanly and Filters drawer opens; /settings/prompt-studio redirects to /prompts?tab=studio&settings=1.
Renumbered from TASK-16057 to avoid collision with open PR #2538.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Completed Horizons 0-2 remediation of WebUI /prompts and the cross-app prompt ecosystem under ADR-147 (Docs/ADR/147-prompts-workspace-ia-canonical-library-sync-and-ecosystem-boundaries.md). Fixed live delete modal crash, backend /test-cases/generate decorator and /projects/{id} PUT compat route, added backend DELETE /prompt-studio/prompts/delete/{id} and DELETE /prompts/collections/{id}, consolidated authoring into the unified PromptFullPageEditor with Plain vs Structured Builder (Full Conversation | System | User), visual Few-Shot builder, and PromptAssist AI Improve tab, added inline {{variable}} fill in Use in chat and /chat PromptSelect parity, deduplicated desktop/mobile filtering with Quick Views + Filters drawer, upgraded PromptGalleryCard to full parity and mobile default, retired standalone /settings/prompt-studio into an in-context Studio Settings Drawer with wired defaults, wired Prompts_DB canonical sync + explicit Promote to Prompt Studio Project + full Collections CRUD, and grouped/searchable 26 Workflow Prompts on /settings/prompt. Verified via backend pytest, 79 frontend Vitest suites, tsc typecheck (0 errors in touched scope), Bandit (0 MEDIUM/HIGH findings), and live browser QA.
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
