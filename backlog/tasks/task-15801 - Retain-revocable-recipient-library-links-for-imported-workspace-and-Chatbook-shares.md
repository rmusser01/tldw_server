---
id: TASK-15801
title: Retain revocable recipient library links for imported workspace and Chatbook
  shares
status: Done
labels:
- webui
- sharing
- authnz
- high-priority
references:
- https://github.com/rmusser01/tldw_server/pull/3819
- https://github.com/rmusser01/tldw_server/pull/3732
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Owner decision for TASK-15723.207: successful ordinary workspace and Chatbook link imports appear in the authenticated recipient library as links to owner content. Follow the source link permissions, expiry and revocation. Existing workspace team and organization shares keep their own lifecycles.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Two independent authenticated accounts can import an owner workspace and Chatbook, discover and open the owner resource from Shared With Me, and cannot read another account’s links.
- [x] #2 An accepted import and its first use are committed atomically. Same-account retries are idempotent, including after exhausting the last available use, while other accounts consume and respect remaining capacity.
- [x] #3 Expiry, revocation, target deletion or loss of access stops linked content. Explicit team grants and previously authorized independent clones retain their own access rules.
- [x] #4 SQLite, PostgreSQL, API and active WebUI regressions cover ordinary imports, protected/password failure, idempotency, ownership and library activation. Prototype exchange is preserved.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: yes. Docs/ADR/113-revocable-recipient-share-library.md records the owner decision on durable recipient links, use capacity and independent explicit grants and clones. Plan: prove two-account red cases, implement the transaction and authoritative reads on both storage backends, wire the active library to workspace and Chatbook preview, then run migrations, concurrency, library and authenticated release checks. Parent owns PublicShare/password handling in TASK-15800.
SQLite and PostgreSQL upgrades preserve existing IDs and roll back incomplete recipient schema or failed admissions. Only current valid tokens can establish new receipts; historical best-effort audit logs cannot identify past grants. Imported workspace access uses the owner workspace route and clone policy. Chatbook previews read only name, description and counts from the owner manifest. Explicit recipient account changes clear library and preview state.
Release verification on dev c5549047dd: 642 SQLite, sharing, Chatbook and task format tests; 14 PostgreSQL sharing and clone cases using the project PostgreSQL 18 fixture; 46 tests in eight frontend suites. Real local Uvicorn and three independently signed-in standard users verified one use per workspace or Chatbook link, one recipient library row, recipient open 200, other account 404, no copies, zero rows and open 404 after owner revocation. The Python 3.12 locked OpenAPI fingerprint and path contract match. Scoped ESLint is clean. Ruff and Bandit added zero findings compared with the same dev base.
Full packages/ui typecheck reports the two pre-existing Watchlists fixture type errors in pipeline-wizard-sources.test.ts:132 and run-notifications.test.ts:17. It reports no error under Sharing or the new transport.
Joint Chromium receipt, 2026-11-29. A detached integration of #3809 at 3f4e00def4 and #3819 at 4927805c3f passed the signed-in workspace and Chatbook journeys in 54.5 seconds (full fixture 101.26 s). Three standard users logged into the real FastAPI app with PostgreSQL 18 and per-owner SQLite content. For each resource, browser password entry returned 403 then 200, keyboard Import returned 200, exactly one library row appeared and the owner original opened with 200. The recipient retry returned 200 with one total use and the independent account received 404. After the owner revoked via the authenticated API, reopening the workspace URL or the Chatbook preview in Chromium returned 404; refreshing /shared showed zero entries. The Chatbook stale dialog could not redisplay cached manifest text. Both published product branches remained independent.
Resolved the merge conflict against dev at 37c94bba522a by regenerating the OpenAPI fingerprint from the combined backend. The independent export reproduced 6089f7046651 and confirmed the committed path union. The focused checks passed 14 backend cases and 2 mounted UI cases. The backend count includes 4 cases in the PostgreSQL 18 fixture run. The recipient-library decision uses Docs/ADR/113-revocable-recipient-share-library.md. The embeddings decision retains ADR-110 and the recipient-library rationale is unchanged.
When selected for the dev merge queue, integrated dev cd8bea332753 and verified the generated OpenAPI fingerprint 868d146433de and its committed path list.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Implemented in PR #3819 against dev (https://github.com/rmusser01/tldw_server/pull/3819). A successful ordinary or protected workspace or Chatbook import creates a revocable receipt in Shared With Me and atomically consumes one use. The recipient opens the owner resource while the token, source and required permissions remain live. Existing explicit grants and completed clones follow their independent rules. Verification includes 642 SQLite tests, 14 PostgreSQL 18 cases, 46 WebUI tests and the authenticated three-account Uvicorn run. The two pre-existing Watchlists typecheck diagnostics are listed above.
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
