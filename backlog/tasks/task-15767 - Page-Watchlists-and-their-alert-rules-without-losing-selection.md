---
id: TASK-15767
title: Page Watchlists and their alert rules without losing selection
status: Done
labels:
- webui
- watchlists
- pagination
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
The /watchlists workspace selector, the Alerts rules manager and its rule filter stop after page one despite larger server totals. A saved workspace past the first 100 is silently replaced on entry. Page these catalogs on demand, resolve the saved workspace when it is not on the current page, and preserve the selected workspace and rule while browsing.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 A workspace saved on page two of a 101-entry catalog is preserved through initial load and refresh. Users can deliberately browse and select later workspaces, the heading and children follow the selection, each request is bounded, and the screen does not fetch every page on mount.
- [x] #2 Only an actually unavailable saved workspace can fall back to another workspace. A transient lookup or list failure can be retried without sending actions to another workspace.
- [x] #3 The 101st alert rule can be edited and used as an inbox filter in its own workspace. Rule identity and filter selection survive catalog pagination. Later-page failures can be retried; empty and exactly-full catalogs terminate cleanly.
- [x] #4 Catalog requests do not repeat as alert search text changes. Verify 0, 100 and 101 results and replay the existing Watchlists accessibility, scale and workspace behavior suites plus a browser workflow.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Read-only mounted React Query replays on 99bb66c1ae confirmed both audit defects: the persisted ID 1100 of 101 workspaces was replaced by 1000; page 2 was never requested. Rules management and filtering both omitted rule 101 despite the 101 total and only requested page 1/size 100. Original findings TASK-15723.506 and TASK-15723.507 in #3732. Checked 123 open PRs including complete inventories: #2869 and #3269 retain first-page-only container reads; #3764 only changes Alerts debounce, and no PR supplied rule pagination. ADR review: bounded browsing uses existing Watchlists Query ownership and existing server endpoints; no new durable contract or ADR is needed. Plan: failing mounted catalog and recovery cases; shared bounded paging controls and scoped lookup; test both routes and record verification.
The previously-open rule editor and selected rule filter also survived a workspace switch. A mounted save from workspace 42 kept a Save rule action under workspace 43. The final editor binds the form and filter to the originating workspace and discards stale save UI completion. This is separate from the already-repaired reordered rule-list response in TASK-15723.511. Typing into the rule name also exposed a null event.currentTarget during the deferred React state update. The rule editor now reads name, pattern and source tags during the input event. The regression renames and changes the pattern/tags of rule 101 and verifies the exact provider payload and retained label.
The current focused UI suites pass 32/32, including named-rule edits, selected workspace/rule labels across pages, 503 and explicit retry, a confirmed 404 fallback, delayed replies, alert badge continuity, and authoritatively growing/shrinking catalogs. Three native Chromium cases passed on the shipped /watchlists route using controlled HTTP responses. SQLite FastAPI tests passed 8/8 existing and a separate 101-workspace/101-rule request probe returned exact 100/1/0 pages, 101 distinct IDs per catalog, matching metadata, an off-page workspace GET and a 404 on a cross-workspace rule update. Browser and SQLite fixtures used disposable data. File-level TypeScript passed and ESLint reported the same 108 pre-existing warnings and zero errors as the base. Bandit found no Python files in the changed UI directories. No server contract or migration changed.
Final source: all 1,104 Watchlists tests passed across 151 suites with zero failures or skips. The separately invoked repository accessibility and scale commands passed 120/120 and 57/57 respectively. The 32 focused mounted workspace and Alerts cases, 3 Chromium cases, 8 existing FastAPI tests and the real SQLite 101-entry paging probe also passed. Checks reused the independently based origin/dev checkout; the separate monitor-preview patch and its two extra accessibility tests are on TASK-15766.
Submitted to dev in PR #3776 (https://github.com/rmusser01/tldw_server/pull/3776). The monitor-preview repair is PR #3773. Both branches were also integrated locally without conflicts in the shared Alerts screen.
When selected for the dev merge queue, integrated dev 2d84910f7410 and verified the generated OpenAPI fingerprint 5254d834abd2 and its committed path list. Integrated the paginated workspace selector with the All watchlists overview and per-workspace summaries. Paging keeps the active workspace available, requests summaries for each visible page, and lets users open a workspace from the last page. The switcher shows combined counts only when a single page covers the catalog. Two regression cases cover the last page. All 1,310 tests in 175 Watchlists suites passed, with zero skips. The five resolved UI files passed TypeScript and the repository's scoped ESLint check.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Watchlists now requests workspace and alert-rule pages on demand, caps each catalog read at 100 rows and resolves saved off-page workspace IDs directly. Opening a later page preserves the active workspace and selected rule. The rule editor submits typed values for the displayed rule, and an earlier save cannot overwrite another workspace’s form. Missing workspaces retain the normal fallback. Transient errors provide a retry with the same scope. Full Watchlists verification passed 1,104/1,104, plus 3 Chromium workflows and 9 SQLite-backed API checks.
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
