# `/prompts` & Cross-App Prompt Ecosystem UX Remediation Plan (`TASK-16057` / `ADR-147`)

**Task:** `TASK-16057`  
**Governing ADR:** `Docs/ADR/147-prompts-workspace-ia-canonical-library-sync-and-ecosystem-boundaries.md`  
**Audit Baseline:** Consultant UX Audit Report (`prompts_ux_audit_2026_12.md`) + Owner Product Decisions 1–5

---

## Stage 1: Horizon 0 — P0 Bugfixes, Backend Route Fixes, Contrast & Core Discoverability
**Goal**: Eliminate live crashes, data-loss bugs, hard backend/UI route breakages, contrast failures, and quick-win UX friction.
**Success Criteria**:
- `confirm-danger.tsx` / `useAntdModal.ts` never crashes with `modal.confirm is not a function` across workspace/webpack boundaries.
- `?prompt=` deep-links and Copilot `"Copy to Custom"` route cleanly into `PromptFullPageEditor` (zero field wipe / false create mode).
- Backend `POST /api/v1/prompt-studio/test-cases/generate` decorates `generate_test_cases` (not `_rl_generate`); `PUT /api/v1/prompt-studio/projects/update/{id}` and `PUT /{id}` align with UI `updateProject`.
- Duplicate inner `<PromptStudioStoreProvider>` in `StudioTabContainer` removed so synced Quick Test handoff works.
- `inlineUseInChat={true}` promoted on `PromptActionsMenu`; duplicate `/prompt-studio` removed from `header-shortcut-items.ts`; Sidebar `"Collections"` renamed to `"Quick Views"`.
- Light/dark primary button contrast fixed (`--color-primary-foreground` + remove hardcoded `bg-primary text-white` / low-contrast Trash muted opacity).
- `SyncStatusBadge` handles `'error'` state; `SYNC_OPTIONS` and `buildSyncBatchPlan` include `'error'`.
- `PromptDiff.tsx` wired into `VersionHistoryDrawer` and `ConflictResolutionModal` (including structured/few-shot diffs).
- Optimization strategy union/metadata/labels aligned to backend's 4 accepted strategies (`mipro`, `bootstrap`, `iterative`, `mcts`).
- Collections guarded against passing Prompt Studio `serverId`; CSV/Markdown export runs client-side from Dexie so local & synced prompts always export.
- Copilot tab unblocked offline (honest local `safeStorage` copy); `autoCleanupTrash()` called on mount; Trash search covers content/keywords + Clear selection + Bulk permanent delete + responsive `scroll={{ x }}`.
- Orphaned `PromptKeyboardShortcutsPanel.tsx` deleted; `?` modal lists all real shortcuts; `PromptListTable` and `PromptGalleryCard` keydown bubbling fixed; global `Esc` no longer bypasses dirty checks.
**Tests**: Backend pytest for `/test-cases/generate` + `/projects/update` + `DELETE /prompts/collections/{id}`; Vitest unit/component tests for `PromptActionsMenu`, `SyncStatusBadge`, `VersionHistoryDrawer`, `ConflictResolutionModal`, `PromptListTable`, `PromptFullPageEditor`, `confirm-danger`, `strategyMetadata`.
**Status**: Complete

## Stage 2: Horizon 1A — Unified Authoring Composer, `PromptAssist` Parity & `PromptSelect` Unification
**Goal**: Collapse all 3 editors behind one unified progressive-disclosure composer with Plain vs. Structured Builder (v1 + v2), integrate `PromptAssist` ("Improve prompt" + findings + diff), and unify `/prompts` & `/chat` `PromptSelect` application logic.
**Success Criteria**:
- Single unified composer (`PromptFullPageEditor`) supports **Plain** and **Structured Builder** (`Target: Full Conversation | System | User`, unifying v1 multi-role blocks and v2 single-field XML/Markdown/Freeform recipes) with non-destructive mode toggle (`projectedLegacySnapshotRef`), visual Few-Shot `Form.List` builder, collapsible compatibility preview, `role="dialog" aria-modal="true"` focus trap/return, unified 3-way AntD dirty-close modal (`Cancel` / `Discard` / `Save`), header actions (`Improve`, `Test`, `History`), and mobile sticky `[Edit | Preview | AI]` tabs (replacing obstructive FABs).
- `PromptDrawer` retired from active flows (`openEditDrawer` removed); Studio `PromptEditorDrawer` adopts visual Few-Shot builder, variable syntax validation, dirty-close guard, and integrated `PromptAssist` (sharing unified authoring subcomponents).
- `PromptAssistMenu` + `PromptAssistPanel` (`POST /api/v1/prompts/improve`) wired into `/prompts` composer (System & User targets) with live findings + `PromptDiff` + single-step undo.
- `"Use in chat"` modal provides inline `{{variable}}` fill inputs (substituting without mutating saved template).
- Shared `applyPromptToChat()` helper unifies `/prompts` and `/chat` `PromptSelect` (unresolved `{{var}}` handling, dual `system`+`user` prompt support, and preserving `prompt_definition`/`prompt_schema_version` on server pull).
**Tests**: Vitest tests for unified composer modes (Plain / Structured Full / System / User), Few-Shot builder, `PromptAssist` integration, inline `{{var}}` fill, `PromptSelect` preservation & dual-prompt handling.
**Status**: Complete

## Stage 3: Horizon 1B — Single-Source Filters, Mobile/Gallery Parity, Studio Polish & Ecosystem Links
**Goal**: Remove duplicate filters, achieve Desktop/Mobile/Gallery parity, retire `/settings/prompt-studio` into an in-context Studio Settings drawer, wire unused Studio endpoints, and organize the 26 Workflow Prompts with cross-ecosystem signposts.
**Success Criteria**:
- Single-source filtering: Desktop `PromptSidebar` owns all facets (`Quick Views`, `Folders`, `Type`, `Sync Status` incl. `Error`, `Usage`, `Tags`, `Filter Presets` with keyboard-accessible delete); Main Toolbar collapses to 1 clean row with fluid workspace width; Mobile (`<768px`) gets a `"Filters (N)"` drawer with full parity and non-clipping workspace tabs.
- Desktop `PromptSidebar` receives `isOnline`, `hasStudio`, and `pendingSyncCount` badge.
- `PromptGalleryCard` gains selection checkbox, `SyncStatusBadge`, tags/meta, and `Use`/`Edit`/`...` actions; Bulk Bar works in both Table and Gallery; Mobile (`<768px`) defaults to Gallery view.
- `PromptInspectorPanel` localized, responsive full-width on mobile, with Favorite, Quick Test, Share, Version History, interactive `SyncStatusBadge`, and focus return on close.
- `/settings/prompt-studio` retired (redirects to `/prompts?tab=studio&settings=1`, removed from settings nav) and replaced by an in-context **Studio Settings Drawer** whose defaults (`defaultProjectId`, `autoSyncWorkspacePrompts`, execute/eval provider/model/temperature/maxTokens, `pageSize`, `warnSeconds`) are consumed by `ExecutePlayground`, `CreateEvaluationWizard`, and Studio tables.
- Studio polish: `getProjectStats()` surfaced on `ProjectsTab` & breadcrumb; `compareStrategies()` wired in `CompareStrategiesModal`; `GET /optimizations/history/{id}` wired in `OptimizationProgressPanel`; WS exponential-backoff reconnect + query invalidation; `TestCaseGenerateModal` uses `StudioModelTargetFields`; `ExecutePlayground` scans `system_prompt` & structured blocks; `StudioPromptsTab` adds Delete action; wizard step state isolated per wizard.
- `/settings/prompt` (`ServicePromptsSettings.tsx`) groups all 26 Workflow Prompts into 6 domain categories with search + `"Customized (N)"` filter; bidirectional cross-links added between `/prompts`, `/settings/prompt`, `/evaluations`, `/skills`, and `/characters`.
- `CommandPaletteHost` enables `includePromptCommands={true}` routing all hits to `/prompts?edit=<id>`; orphaned files (`PromptStudioPlaygroundPage.tsx`, `PromptBodyContainer.tsx`, `usePromptWorkspaceState.ts`, `workspace-v1.ts`) removed; scaling fixes (`Map` lookup, memoized `bulk` effect, single recipe classification, lazy `useContextualHints`, active `#prompts-status-announcer`, WCAG touch targets).
**Tests**: Vitest suites for filtering/presets, Gallery parity & mobile default, Studio Settings drawer + Studio tabs, `ServicePromptsSettings` grouping/search, `CommandPaletteHost` prompt hits.
**Status**: Complete

## Stage 4: Horizon 2 — Canonical `Prompts_DB` Sync Cutover, Promote to Studio, FTS5 & Full Collections CRUD
**Goal**: Cut Personal Library sync over to canonical `/api/v1/prompts` (`Prompts_DB`) with explicit 1-click `"Promote to Prompt Studio Project"`, re-enable server FTS5 search, wire `/use` and `/versions`, and complete Collections CRUD (including backend `DELETE`).
**Success Criteria**:
- Backend `Prompts_DB` + `prompts.py` exposes `DELETE /api/v1/prompts/collections/{collection_id}` with owner-scoped DB deletion and tests.
- Personal Library sync (`services/prompt-sync.ts` & `usePromptSync.tsx`) syncs to canonical `/api/v1/prompts` (`serverLibraryId` / `serverLibraryUuid`), syncing tags/keywords, author, details, structured definitions, and deletes cleanly while keeping existing Studio `serverId` / `studioProjectId` links intact.
- Explicit 1-click **"Promote to Prompt Studio Project"** action in `PromptActionsMenu` / `PromptInspectorPanel` pushes a Library prompt into a chosen Studio project and displays a Studio link badge.
- Server-side FTS5 search (`POST /api/v1/prompts/search`) re-enabled cleanly for online `/prompts` search matching `serverLibraryId` / `serverLibraryUuid` (zero Studio ID collision).
- `POST /api/v1/prompts/{id}/use` called on prompt usage; `VersionHistoryDrawer` supports both `Prompts_DB` (`/prompts/{id}/versions` & `/restore`) and Prompt Studio version history.
- Collections bar / Sidebar Folders supports full Create, Rename, Add/Remove Prompts, and Delete (`DELETE /api/v1/prompts/collections/{id}`).
**Tests**: Backend pytest for `DELETE /api/v1/prompts/collections/{id}` & prompt sync endpoints; Vitest tests for `Prompts_DB` sync, Promote to Studio, FTS5 search, `/use`, `/versions`, and Collections CRUD.
**Status**: Complete

## Stage 5: Final Verification, Security Gate & Backlog Completion
**Goal**: Prove every backend, frontend, typecheck, Bandit security, and live-browser check passes cleanly.
**Success Criteria**:
- All touched backend `pytest` suites pass.
- All touched frontend `vitest` suites pass and `npm run typecheck` passes cleanly.
- Bandit security scan on touched Python files passes with 0 new findings.
- Live visual/interactive smoke check confirms delete works, `?prompt=` works, contrast passes, mobile fits cleanly, and Unified Composer + `PromptAssist` render cleanly.
- `TASK-16057` updated with verification evidence and final summary.
**Status**: Complete
