---
id: TASK-16066
title: Remediate WebUI /research-workspace UX audit findings across Horizons 0-2
status: Done
labels:
- webui
- research-workspace
- ux
- claims
- adr
- backend
references:
- Docs/ADR/145-research-workspace-calm-ia-evidence-integrity-and-server-first-persistence.md
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Implement ADR-145 and address all HCI/UX, evidence-integrity, and backend-to-UI audit findings for /research-workspace, SharedResearchWorkspace, ClaimsEngine verdict integrity, and adjacent routes across Horizons 0, 1, and 2: fix P0 keyboard/tablet/404/storage/dead-RAG bugs, strip roleplay/telemetry/rollout chrome leaks, collapse WorkspaceHeader to 48px + max-1-banner + mobile bottom tabs, reorganize Studio into Outputs|Notes with contextual config and outbound handoffs, add chunk-level Evidence Drawer and honest Claims verification badges + per-claim inspector, fix all 8 ClaimsEngine verdict-rule and scope-leak bugs with workspace-level Strict/Fast grounding mode, wire academic paper discovery (research_discovery.py + paper_search.py) and Zotero connector into AddSourceModal, add Sources/Chat Deep Research launch and source-staging import, move to server-authoritative connected persistence with silent offline fallback (superseding ADR-008), promote /research-workspace to commandPalette show + default_self_hosted/primary nav upon H0+H1 gates, retire /prototype-workspaces, and add Save as Research Workspace graduation on /knowledge.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 ADR-145 created and indexed in Docs/ADR/README.md (superseding ADR-008); implementation plan tracked
- [x] #2 Horizon 0 complete: P0 keyboard shortcut collision, tablet 768-1023px drawers, SharedResearchWorkspace 404/model-settings/canSubmit/revocation, unconfirmed localStorage delete, dead Studio RAG settings, domain leaks (Lorebook, Avatar, Telemetry/Rollout), truthful Search Server->Web Search + favicon privacy, Retrieval match fallback, Full source text/General mode conflict, Quick URL Paste RAG ingest, Simple Chat route, migration deletion eligibility, and commandPalette show
- [x] #3 Horizon 1 complete: 8 ClaimsEngine verdict-rule & corpus-scope bugs fixed with pytest coverage, workspace Strict vs Fast grounded chat mode + 1-click Verify, single-row 48px header + Sync Pill + max-1-banner + mobile bottom tabs, Studio Outputs|Notes tabs + contextual config (Flashcard Deck moved out of Audio) + outbound handoffs + version grouping + active review states, slide-over Evidence Drawer with passage/chunk locators, honest Claim-checked vs Source-draft badges + per-claim Evidence Inspector, upgraded BibTeX export, WCAG 2.2 AA & @tanstack/react-virtual fixes, and default_self_hosted/primary nav promotion
- [x] #4 Horizon 2 complete: Discover Papers tab (research_discovery.py + paper_search.py OA PDF/DOI ingest) and Zotero library integration in AddSourceModal, Deep Research launch from Sources/Chat & source-staging bundle import, server-authoritative connected persistence UX (DELETE workspace, PUT sources/reorder, anchored server annotations, hidden quota/migration internals), /prototype-workspaces retired with PublicShare migration, and /knowledge Save as Research Workspace graduation
- [x] #5 Backend pytest, frontend vitest, TypeScript typecheck, and Bandit touched-scope checks pass
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR check: ADR required: yes; ADR path: Docs/ADR/145-research-workspace-calm-ia-evidence-integrity-and-server-first-persistence.md; establishes durable /research-workspace calm IA, ClaimsEngine verdict integrity & Strict/Fast workspace grounding mode, server-authoritative connected persistence (superseding ADR-008), Agent & Runtime submenu boundary, default_self_hosted/primary nav promotion gates, and /prototype-workspaces retirement.
Verification results: Backend pytest 62/62 passed (Claims verdict integrity ADR-145, ClaimsEngine modes/config/fallback, PostGenerationVerifier); Bandit touched-scope scan 0 findings across 2,476 LOC (/tmp/bandit_task_16055.json); Frontend tsc --noEmit 0 errors in ResearchWorkspace/KnowledgeQA/PublicShare/routes scope (13 pre-existing errors in untouched sibling Flashcards/Media/Review/Prompt files); Frontend Vitest passed across all 81 ResearchWorkspace+StudioPane test files (including WorkspaceHeader 80/80, ChatPane stage1-3 100/100, ADR-145 regressions 5/5), PublicShare + route-registry + CommandPaletteHost (12/12), and KnowledgeQA (38/38).
Final unified verification pass: replaced AntD Alert with ProductStateAlert in DiscoverPapersTab.tsx -> verify:design-system-state 0 findings in scope; check-ui-import-cycles.mjs 6,378 files / 0 failures; task normalize --check TASK-16055 OK; unified Vitest run across all 81 ResearchWorkspace + StudioPane test files passed 1,472/1,472 tests (0 failed).
Live browser UAT (2026-12-06, clean origin/dev worktree at 2207bf91ee, http://127.0.0.1:3098): PASS across Desktop 1440x900 (48px single-row header, visible bg-danger Sync Pill dot, collapsed Agent & Runtime / Export & Import / Start from Template submenus, Telemetry summary hidden by default, 6-tab AddSourceModal fitting cleanly at 740px with Discover Papers + Web Search ADR-090 notice, ChatPane without Lorebook/SillyTavern chrome, Cmd+K search & ? Alt+Shift+1/2/3 shortcuts, StudioPane Outputs|Notes without dead RAG Settings), Tablet 900x768 (header Sources/Studio toggles & masked drawers), Mobile 390x844 (sticky bottom tab bar, WorkspaceStatusBar hidden, zero overflow), and /prototype-workspaces (HTTP 404). Post-polish re-verification: Vitest 85/85 passed, full-repo tsc --noEmit 0 errors.
PR #4407 rebase & review remediation (2026-12-06): rebased cleanly onto origin/dev (604c41fb87) and verified + fixed all 15 qodo-code-review findings (Zotero auth_url, StatusBar clear-cache without deleteWorkspace, DiscoverPapersTab schema normalization + query-param ingest, ChatPane Strict grounding RAG option sync + answer_override end-to-end verification + claimsVerified separation from generic confidence, PublicShare retired prototype notice, TraceableArtifactDetail VerificationReport claim_text/counts normalization, SourcesPane virtualizer scrollToIndex, ClaimsEngine NLI numeric-precision precedence, and Claims test typing/naming/markers/public-API checks). Verification: Pytest 38/38 passed, Vitest 9/9 files (144/144 tests) passed, full-repo tsc --noEmit 0 errors.
Renumbered from TASK-16055 to TASK-16066 to avoid Backlog ID collision with open PR #2538.
PR #4407 review on 2026-12-12. Rebased the workspace changes with dev’s draft isolation, exact historical citation binding, ordered selection writes, source organizer and measured list focus. Explicit answer checks skip pre-extracted document claims. Updated cancellation tests to assert failure accounting before credential release, matching TASK-15721.2426. ADR assessment: ADR-145 governs, no new durable rule. Regression test failed before the answer fix and now passes. 1537 workspace Vitest tests and 277 focused backend tests passed. Scoped Bandit returned zero findings. Broader run stopped at an existing verifier timeout also reproduced on unmodified dev. The focused tests include that timeout case.
On dev 549e564dd6 regenerated the API fingerprint and confirmed the fingerprint and path union. Fixed #4407 Save as Research Workspace to bind the answered question and active owner. New handoff regression failed first. 773 knowledge, route and sharing tests passed alongside 1537 research workspace tests. Shared UI lint passed on changed files. Backend rerun 288 passed, both size ratchets failed with the same violations on dev. Isolated UI type check showed 53 diagnostics vs 54 on dev, none in changed files. Bandit clean on six application modules. ADR-145 remains governing.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Completed ADR-145 remediation across Horizons 0, 1, and 2 for /research-workspace, SharedResearchWorkspace, backend ClaimsEngine & PostGenerationVerifier, /prototype-workspaces retirement, and /knowledge graduation. All 8 ClaimsEngine verdict/scope bugs and PostGenerationVerifier empty-recheck defects are fixed and regression-tested; /research-workspace now features a calm 48px single-row header with Sync Pill Popover, collapsed Agent & Runtime submenu, max-1-banner priority slot, sticky 48px mobile bottom tabs, masked tablet drawers with visible header toggles, EvidenceDrawer with chunk-level locators & server-backed anchored highlights, Workspace Grounding Mode (Strict/Fast) + 1-click Verify claims, Studio Outputs|Notes tabs with truthful Claim-checked vs Source-draft badges, Discover Papers (research_discovery.py + paper_search.py) & Zotero integration, 80k-char Deep Research bundle import with source staging, upgraded BibTeX export, promotion to default_self_hosted/primary nav, /prototype-workspaces retirement, and Save as Research Workspace graduation from /knowledge.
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
