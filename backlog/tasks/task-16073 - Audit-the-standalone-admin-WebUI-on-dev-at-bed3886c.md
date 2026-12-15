---
id: TASK-16073
title: Audit the standalone admin WebUI on dev at bed3886c
status: Done
created_date: 2026-12-03 04:15
labels:
- admin-ui
- audit
priority: high
updated_date: 2026-12-03 16:56
documentation:
- backlog/docs/standalone-admin-bed3886-report.md
- backlog/docs/standalone-admin-bed3886-manifest.md
- backlog/docs/standalone-admin-bed3886-routes.md
- backlog/docs/standalone-admin-bed3886-verification.md
references:
- https://github.com/rmusser01/tldw_server/pull/4170
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Audit the repository-root admin-ui at origin/dev bed3886c14f123f6ce5b30ef760b64337e71225e. Cover operator workflows, permission and organization context, trustworthy operational data, request counts, shared implementations and keyboard/narrow-screen use. Preserve a path manifest, route matrix, test outcomes and actionable per-fix records here in Backlog.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Reconcile every tracked production path with a module, navigation path or runtime purpose.
- [x] #2 Trace operator actions to registered backend contracts and distinguish source evidence from browser or fixture observations by auth mode.
- [x] #3 Record measured or code-derived performance bounds, reuse candidates and verified findings with actual task IDs, impact and acceptance tests.
- [x] #4 Record executed and skipped verification, outstanding gaps and the exact resume point.
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Pin origin/dev, inventory production paths and search prior work.
2. Trace identity and tenants, operations, services and shared shell in independent batches. Record evidence and deduplicate against open and completed Backlog tasks.
3. Exercise Vitest, a11y and Playwright with disposable fixtures. Publish the module/route ledger and link each confirmed finding to a fix.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Scope established at bed3886c. Canonical root is admin-ui; TASK-15941 and its adjacent live admin-orgs report cover apps/tldw-frontend. Reviewed admin-ui/REVIEW.md as historical leads, not current evidence. Normal checkout had unrelated edits. Audit uses sparse branch codex/admin-webui-audit-bed3886. Source batches under way, tests pending. Next shared path: admin-ui/components/OrgContextSwitcher.tsx.
Batch 1, identity and organizations. Traced login/onboarding/security, users and per-user keys/registration, organization/team collections and details, invitations, roles/compare/matrix, the proxy, RBAC and directory handlers. Captured 24 distinct source-backed fixes as TASK-16073.1–24 and updated the existing account-lock TASK-15699. Compared JWT/MFA and opt-in single-user code paths for list, role save, per-target key changes, org selection and bulk actions. Production build succeeded. The complete Vitest suite and test:a11y ran; browser results are recorded separately below. Next unreviewed batch at checkpoint: admin-ui/app/jobs/page.tsx and operations contracts.
Batch 2, operations. Followed the dashboard, audit and system logs, jobs, monitoring, data operations, compliance, incidents, dependencies, debug and Resource Governor from operator controls to proxy, FastAPI and relevant storage. Recorded TASK-16073.25–49. Examined targeted confirmation, async backups and schedules, partial data, current-versus-lifetime totals, audit export bounds and per-user fan-out. Both auth paths were traced in source. Runtime checkpoint: optimized build succeeded, 795/835 Vitest tests passed; 44/46 in test:a11y using jsdom storage. Mocked Chromium at 390 px measured 4 reads for two roles and 14 for twelve. Next batch: admin-ui/app/acp-agents/page.tsx and adjacent service/billing modules.
Batch 3, agents, providers, billing, configuration, flags and integrations. Traced standalone ACP configuration/session writes and readback, provider inventory and key handling, router usage, budgets, billing feature gates, MCP/voice and webhook controls. Filed TASK-16073.50–71; consolidated the shared BYOK route mismatch in TASK-16073.17. JWT browser confirmed /users limit 200 -> 422 vs limit 100 -> 200 and /admin/orgs returned a pagination envelope. Browser matrix ran at R=2 and R=12 with two permissions. Next checkpoint: shared navigation, dialog focus, response lifetimes, route/file coverage and real-browser outcome reconciliation.
Batch 4, shell, runtime configuration and verification. Reviewed middleware, seven Next route handlers, session lifecycle, permissions/org context, navigation, layout/breadcrumbs, dialogs, reusable hooks, tables, scoped storage, download/format utilities, manifest and build/runtime inputs. Filed TASK-16073.72–84. Two authenticated real-browser sweeps visited all 46 pages, plus a third JWT role comparison. Focused matrix counts were 4 and 14 at R=2 and R=12. Role-change partial failure, pending identity and resource loads, scope-bound erasure, pause behavior and Jobs fan-out were reproduced with isolated component fixtures. Reconciled TASK-16073.1–84 plus existing TASK-15699. No unreviewed standalone production path remains in the manifest. The first deeper environment-dependent check is admin-ui/app/onboarding/page.tsx in a hosted billing test tenant. Full list of gaps in DOC-15. Pinned origin/dev was fetched again and still resolved to bed3886c14f123f6ce5b30ef760b64337e71225e.
Pre-merge review of PR #4170 compared the Git tree, the recorded Playwright sweeps and the full Vitest result. Both standard sessions hit the Registration page guard without a failed proxy read. TASK-16073.77 and TASK-16073.83 now distinguish the page guard from server authorization. The elevated-label session recorded 67 directory denials on one Invitations visit, traced to the error toast retriggering the fetch. TASK-16073.85 records that distinct fix. DOC-13 distinguishes mode-specific auth handlers from the two public health probes, DOC-15 gives reproduction steps for the custom probes, and duplicate criteria were removed from six operations tickets. This audit was run at bed3886c14f123f6ce5b30ef760b64337e71225e. The audit branch was brought current with dev for review.
Reconciled PR #4170 after rebasing onto origin/dev: restored completed TASK-15699 (which already landed /users list Locked badge and Unlock account on dev; follow-up minors tracked in TASK-15976) and filed TASK-16073.86 strictly for the remaining /users/[id] UserProfileCard/UserSecurityCard gap. Narrowed TASK-16073.81 to /dependencies real-browser verification across both auth modes because commit 499c573a61 (completed TASK-13950.226) already landed the admin_ops.py embeddings health-check fix on dev. Updated DOC-13 and DOC-14 to match.
Renumbered from TASK-15942 (and child tasks .1-.86) to TASK-16073 after TASK-15942 landed on origin/dev for PR #4272.
Post-audit remediation in https://github.com/rmusser01/tldw_server/pull/4497 closed TASK-16073.1 through TASK-16073.86, TASK-16172 for the 40 pre-existing Vitest failures, and TASK-16173 for the webhook browser fixtures. Each record has checked acceptance criteria and a final summary. The complete standalone suite passed 1,112 of 1,112 tests in 174 files, including all 71 accessibility checks. The targeted backend regressions passed 498 distinct cases across SQLite and PostgreSQL. The full Chromium projects passed 33 applicable JWT scenarios, 9 applicable single-user API-key scenarios and 10 mocked scenarios. The other 1 JWT and 25 API-key cases are specific to the other auth mode. TypeScript and the production build passed. Verification used local disposable services. See the PR for deployment-specific verification limits.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Audited the standalone admin app against origin/dev at bed3886c14f123f6ce5b30ef760b64337e71225e and verified the remote remained at that commit; subsequently reconciled backlog records after rebasing onto origin/dev. Reconciled 445 tracked files, including 233 production or runtime files, 46 pages and seven route handlers. The finding index maps 86 child tasks (TASK-16073.1-86; 42 high, 40 medium, four low): completed TASK-15699 already landed /users list lock/unlock on dev (follow-ups in TASK-15976), leaving TASK-16073.86 for /users/[id], and completed TASK-13950.226 (499c573a61) already landed the admin_ops.py embeddings dependency-probe fix on dev, narrowing TASK-16073.81 to real-browser verification. Prioritize scope-preserving ACP edits and erasure confirmations, then directory/organization contracts and recoverable privileged writes. DOC-14 links the full index, manifest (DOC-12), route ledger (DOC-13) and verification (DOC-15). The report links and all four tracker document references were checked. The production build passed. Vitest returned 795 passes and 40 baseline failures in 16 files. The overlapping accessibility selection passed 44 and failed two. Playwright returned 27 passes and one skip on real JWT and two passes and 26 mode-specific skips on real API-key. All 46 pages opened in standard JWT and opt-in key sweeps. Data requests failed on 13 and 14 pages respectively. A third fixture sweep covered the same 46 pages. Bandit found zero Python lines in the changed Backlog records. No production files were changed. Remaining runtime checks include hosted billing, external credentials and delivery, enrolled live MFA, cross-organization races and production-scale latency/memory. Resume at admin-ui/app/onboarding/page.tsx on a hosted billing fixture.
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
