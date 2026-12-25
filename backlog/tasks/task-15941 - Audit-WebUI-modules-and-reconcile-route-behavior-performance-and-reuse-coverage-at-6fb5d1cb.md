---
id: TASK-15941
title: Audit WebUI modules and reconcile route, behavior, performance and reuse coverage
  at 6fb5d1cb
status: Done
created_date: 2026-11-28 05:33
labels:
- webui
- audit
- coverage
priority: high
references:
- TASK-12030
- TASK-12020
- TASK-12446.10
- https://github.com/rmusser01/tldw_server/pull/3732
documentation:
- backlog/docs/webui-audit-6fb5d1cb-continuation.md
- backlog/docs/webui-audit-6fb5d1cb-report.md
- backlog/docs/webui-audit-6fb5d1cb-files.md
- backlog/docs/webui-audit-6fb5d1cb-routes.md
- backlog/docs/webui-audit-6fb5d1cb-verification.md
- backlog/docs/webui-audit-6fb5d1cb-live-admin-orgs.md
updated_date: 2026-11-29 19:54
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Track the module-by-module audit of the committed Next.js WebUI and shared UI at 6fb5d1cbf21f46f78d6bb77609f7bef3f47091b2. The scope includes page wrappers, shell, shims, API routes, transitive runtime sources and relevant extension and backend contracts. Distinguish structural coverage, source traces and directly exercised workflows. Record evidence and work items per batch.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 A deduplicated tracked-file manifest reconciles pages, aliases, dynamic and feature-gated paths against metadata and the effective Playwright inventory.
- [x] #2 Each feature batch identifies inspected paths, interactions, test evidence, exclusions and next unreviewed path.
- [x] #3 Every verified actionable observation maps to an independently reviewable fix or matching existing task; uncertain leads retain their evidence level.
- [x] #4 The final checkpoint records browser workflows, remaining coverage and recommended remediation order.
- [x] #5 Continue from OrgsTeamsPage member-list denial, recovery and focus. Record a disposition and concrete evidence for each remaining workflow named in DOC-5 and link independently verified fixes.
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
Build the commit-pinned inventory. Trace feature interactions and check existing tickets. Reproduce behavior with the feature harness and browser. Reconcile findings, depth of coverage and remaining work in linked Backlog records.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Imported from audit commits `46e2108726` and `43d7acde47`. The source tracker used `TASK-12029`; the WebUI audit uses `TASK-15941` on this branch because the earlier number belongs to the RPG rules pack here. The 156 source finding suffixes are preserved. The original PR assigned the temporary number `TASK-15702`, already allocated to the merge-queue task in PR #3722. The WebUI file manifest was `DOC-4` in the source audit. It is [DOC-10](../docs/webui-audit-6fb5d1cb-files.md) here because the earlier backend audit in PR #3730 uses DOC-4. The four other source documents keep DOC-5 through DOC-8, and DOC-9 records the later live rerun. The source audit opened all 156 findings. Their priority totals and historical checkboxes describe the audited revision. The finding index records separately matched repairs on the dev baseline and links the original Notes evidence to TASK-12446.10. The June roadmap mentioned as `TASK-12019` in the source workspace is historical. TASK-12030 carries its first implementation stage on this branch.

Prior TASK-12019 records a June remediation roadmap and TASK-12020 covers Research Workspace UAT. This tracker covers the full committed frontend. The frontend working source paths matched the SHA when inspected; the browser runs from an isolated git archive. Preserve other pending work in this checkout.
Routing batch. Archived the frontend at 6fb5d1cbf21f46f78d6bb77609f7bef3f47091b2 and resolved static, literal dynamic, translation-template, CSS and browser-shim imports. Enumerated 3,531 unique tracked candidates, 153 Pages Router files (148 UI patterns, three local API handlers, two framework entries). The effective Playwright array has 109 active and 20 skipped routes; 19 patterns are absent. Next also redirects /chat/settings. Direct Chromium checks covered a researcher CTA and its 404 with keyboard/back/forward/reload, the mobile Model Playground sidebar, the real documentation API, locale restoration and a media detail URL. Six UI shells are intentionally debug or preview surfaces. Next batch is the per-file evidence ledger and complete route dispositions.

Feature batches. Auth/operations work items TASK-15941.301–.335 cover origin/principal changes, stale moderation or admin selection, workflow persistence, billing/capability reuse, notification subscriptions and history, paging, and harness regressions. Research and knowledge findings include .201–.216 with scoped tests for overlapping saves/requests, protected shares, highlights fanout and document navigation. Conversations and media include .101–.105 for cold rendering, persona drafts, microphone acquisition, durable audiobook saves and the VN generation request. Notes ownership evidence is appended to existing open TASK-12446.10. The final crosswalk provides all IDs, precise route and test evidence, and exact next lower-depth paths.
Shell and compatibility batch. The archived real Next documentation handlers returned 199 server documents, zero extension documents and an extension-guide 404. Keyboard navigation, Back/Forward/reload, 390 px/2× zoom, Spanish locale persistence and theme toggling were exercised in Chromium. Replacing the active Flashcards wrapper with a null component in a disposable copy left the existing parity guard green. TASK-15941.1 through .13 own the independent shell, route, localization, utility and harness fixes. The permanent file manifest records the exact per-file depth. The next route checks use named fixtures for /auth/magic-link, /admin/billing, /persona and /__debug__/authz.spec. Hardware and private-hosted workflows remain outside the runs.
Knowledge and studio batch. Inspected 369 targeted production, test and backend files. Exercises included out-of-order research detail and slide autosave responses, real EPUB search, workspace DB reconciliation, reading selections, source paging and keyboard/mobile reader controls. TASK-15941.201–.238 and the existing TASK-12446.10 own the outcomes. Resume document recovery in apps/packages/ui/src/components/DocumentWorkspace/DocumentWorkspaceErrorBoundary.tsx. Source paths, counts and secondary leads for each feature are in the file and verification documents.

Conversation and media batch. The targeted list spans 197 source, route, test and contract paths, with structural inspection of 750 feature files. Controlled fixtures covered recording permission after exit, audio storage pressure, selection and draft races, missing VN sessions, batching and comparison costs, plus real browser media links. TASK-15941.101–.127 own the outcomes. All 22 original fixture assertions passed after test-only changes on disposable copies. Resume media-analysis selection in apps/packages/ui/src/components/Media/AnalysisModal.tsx.

Operations and foundation batches. Structural coverage included 585 operational modules and 619 foundation modules with overlap resolved in the file ledger. The 35 operations fixes (.301–.335) and 15 foundation fixes (.401–.415) cover scoped identity, decisions bound to the visible object, partial writes, storage, bulk operations, design-system feedback and shared contracts. Browser keyboard navigation confirmed .409 and computed nested text sizes confirmed .415. A targeted recheck of admin billing reproduced Strict Mode and ordinary server-switch failures (.14). The next deeper administrative action is the member list and its denied/retry path in apps/packages/ui/src/components/Option/Admin/OrgsTeamsPage.tsx:68.

Final reconciliation. The report links all 129 To Do children plus the existing Notes task. The production inventory has 3,531 unique paths, including 766 with focused source inspection. All 148 UI patterns were visited in Chromium. 147 produced a feature heading, status or other readable content across visits. Admin billing returned a shell/loading state and has a focused regression. The Playwright inventory includes 109 active and 20 skipped patterns, with 19 missing. Three existing local-backend workflows passed, including an observed note create with HTTP 201. See verification for unit/browser failures, fixture controls, unsupported external or hosted checks, and resume paths. Bandit has no changed code to scan.
Continuation requested for the same 6fb5d1cbf21f46f78d6bb77609f7bef3f47091b2 frontend. Begin with apps/packages/ui/src/components/Option/Admin/OrgsTeamsPage.tsx and use the remaining-workflow table in DOC-5 as the scope of the follow-up. Run disposable probes and keep repository changes within Backlog records.
Member lists and Watchlists complete. Chromium reproduced both silent membership denials, correct keyboard retries and two separate monitor races. TASK-15941.501 through .511 track these fixes. The scoped workflows also cover capture, ingestion, avatar changes, media, Notes, Collections, Sources, study and authoring. Next reconcile the splash path, the media test fixture and the coverage manifest.
Closed the requested continuation. 32 workflow entries, 7 distinct focused Chromium cases, 157 unique production files traced, 70 newly marked focused. Added records TASK-15941.501, TASK-15941.502, TASK-15941.503, TASK-15941.504, TASK-15941.505, TASK-15941.506, TASK-15941.507, TASK-15941.508, TASK-15941.509, TASK-15941.510, TASK-15941.511, TASK-15941.541, TASK-15941.542, TASK-15941.543, TASK-15941.544, TASK-15941.545, TASK-15941.546, TASK-15941.521, TASK-15941.522, TASK-15941.531, TASK-15941.532, TASK-15941.533, TASK-15941.534, TASK-15941.535, TASK-15941.551, TASK-15941.552, TASK-15941.553. Extended TASK-15941.403, TASK-12446.10, TASK-15941.229, TASK-15941.127. Frontend Vitest, Chromium and contract results are in the linked continuation document. Disposable test files never entered the checkout. Bandit had no changed Python. Next end-to-end verification starts at the canonical organization directory after TASK-15941.332, using a seeded identity and genuine permission transitions.
Completed the requested local /admin/orgs check with API-key and JWT sessions. On the audited WebUI a real nonempty canonical response prevented expansion. Both historical panels retained stale members under the compatibility control. Receiving dev rendered the genuine envelope and cleared both rosters on denial. Keyboard recovery/focus remains open in TASK-15941.501 and canonical directory repair TASK-15941.332 is verified complete. A new driver-specific finding TASK-15941.554 records the PostgreSQL team-list 500. The separate historical org_id and SQLite login issues already have receiving-branch repairs. DOC-9 records all 13 distinct Chromium cases, backend controls, and auth setup boundaries.
Published the audit records and local organization verification in PR #3732 against dev. The reviewed diff contains 165 Backlog Markdown records.

ADR check. This records-only repair requires no new ADR. It follows [ADR-002](../../Docs/ADR/002-backlog-md-task-tracking.md) for tracking the audit, [ADR-059](../../Docs/ADR/059-backlog-py-task-editor-cutover.md) for editing its tasks with the repository’s Python tool, and [ADR-084](../../Docs/ADR/084-backlog-task-ids-unique-checked-on-every-pr.md) for keeping task IDs unique across branches.

The audit was published under TASK-15723 in the original PR. On dev, that ID already belonged to the Watchlists switcher. TASK-15941 owns this audit on dev. All 157 finding suffixes are preserved. The [finding index](../docs/webui-audit-6fb5d1cb-follow-ups.md) links both versions and their merged repair or verification PRs.

All 83 follow-up PRs landed through the dev queue by commit `3aadcb028931`. The organization directory, member denial and keyboard recovery checks in API-key and JWT modes are covered by [#3740](https://github.com/rmusser01/tldw_server/pull/3740) and the PostgreSQL team-list repair by [#3736](https://github.com/rmusser01/tldw_server/pull/3736). All 157 historical findings are closed. Chromium verified the final Server Admin statistics fix on dev at [`c0732c8f3c0b`](https://github.com/rmusser01/tldw_server/commit/c0732c8f3c0bd900d3d71db1d2b5643256ab3336) after [#4046](https://github.com/rmusser01/tldw_server/pull/4046) landed. The independent Notes owner TASK-12446.10 keeps its broader scope after [#3742](https://github.com/rmusser01/tldw_server/pull/3742). Historical acceptance checkboxes record what was exercised at the audited revision. Each finding’s final summary links the later repair or verification and its test boundaries.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Audited production source 6fb5d1cbf21f46f78d6bb77609f7bef3f47091b2. The full audit includes 3,531 enumerated production files, 836 with focused inspection and 148 browser route patterns. The two historical passes filed 156 remediation children and extended existing owners, including the Notes offline-draft record. The local /admin/orgs follow-up added one PostgreSQL team-list finding for 157 audit children in total. Both auth modes reproduced the historical directory blocker and stale rosters. Receiving dev 0cb8fe10 rendered the canonical directory, cleared denied rows, lost focus after inline API-key Retry, and required a reload after restoring a JWT administrator role. DOC-9 contains the browser and backend details. DOC-7 preserves the finding crosswalk and DOC-8 records the 32 continuation workflows. Prioritize offline draft loss, ingest cancellation reaching persistent storage, and actions or results attached to a previous record, account or workspace.

All 83 follow-up PRs landed through the dev queue by commit `3aadcb028931`. The organization directory, member denial and keyboard recovery checks in API-key and JWT modes are covered by [#3740](https://github.com/rmusser01/tldw_server/pull/3740) and the PostgreSQL team-list repair by [#3736](https://github.com/rmusser01/tldw_server/pull/3736). All 157 historical findings are closed. Chromium verified the final Server Admin statistics fix on dev at [`c0732c8f3c0b`](https://github.com/rmusser01/tldw_server/commit/c0732c8f3c0bd900d3d71db1d2b5643256ab3336) after [#4046](https://github.com/rmusser01/tldw_server/pull/4046) landed. The independent Notes owner TASK-12446.10 keeps its broader scope after [#3742](https://github.com/rmusser01/tldw_server/pull/3742). Historical acceptance checkboxes record what was exercised at the audited revision. Each finding’s final summary links the later repair or verification and its test boundaries.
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
