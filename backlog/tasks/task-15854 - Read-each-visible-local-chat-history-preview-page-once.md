---
id: TASK-15854
title: Read each visible local chat history preview page once
status: Done
labels:
- webui
- chat
- performance
references:
- TASK-15723.404
- TASK-15723.408
- TASK-13523
- https://github.com/rmusser01/tldw_server/pull/3815
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
The On this device chat sidebar re-reads all earlier message previews and hides their existing text each time a reader loads another page. The alternate server-only chat drawer also does local IndexedDB history and preview work for rows it never displays. Restore bounded preview reads while retaining search, owner/profile checks, actionability on preview errors, and the current server chat experience.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Loading or retrying a second page requests metadata for its eligible histories only. Earlier excerpts remain visible, including while the new request is pending or fails.
- [x] #2 Database and profile changes refresh eligible pages. Excerpts remain scoped to the active account, profile and visible rows, including search and duplicate page boundaries.
- [x] #3 Opening the server-only legacy drawer never reads local histories or messages, while the server history remains available.
- [x] #4 Record measured Dexie reads, both exact terminal page adapters and the scope of the current server chat mirror behavior for audit TASK-15723.404/.408.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Related audit TASK-15723.404 and TASK-15723.408, PR #3732. ADR required: no. This changes query granularity in the existing React Query and Dexie surfaces without changing the storage schema, owner contract, or API. Plan: reproduce with mounted consumers and real Dexie fixtures, scope preview queries by page, then verify failure recovery, mutations, paging boundaries and current mirror behavior.
The full paginated open-PR file inventory has existing records through TASK-15853. Moved this record above that high-water mark before implementation.
Current dev c5549047dd retains the local history sources from 99bb66c1ae. f7ecb43582 already delivered indexed counts and exact terminal pages, including offsets and keyset search. d3ff0a2040 removed the count-only mirror preflight. The hydrated loader short-circuits before storage; deliberate reloads reconcile actual owned transcript rows, including unsynced local messages. This change preserves that contract.
Red controls: the owned list requested [first,second] again after [first], the server-only drawer executed an invisible local page query, and an equal-timestamp preview read two full rows. The page-keyed query test also verifies retained excerpts on failure, keyboard retry, duplicate IDs, cross-profile late completions, and refreshed excerpts after a real Dexie mutation notification.
Native Chromium + production Dexie IndexedDB: seeded 30 histories × 50 messages × 2,048 characters each. Dev materialized 60 message objects (122,880 chars) for 30 correct summaries and 62 objects (126,976 chars) to append the 31st chat. The replacement reads 30 (61,440 chars) then 1 (2,048 chars). Correct results for 0/29/30/31/60/61 across both adapters, scoped history, title search, equal timestamps, empty histories, public rename/delete/undo and 52 restored messages. Search of known content and server mirror ownership covered by neighboring tests.
Verification: 854 shared UI and 77 WebUI layout tests passed on the receiving dev base; scoped TypeScript, package ESLint, git diff --check and duplicate Backlog ID check passed. Source and tests are TypeScript/TSX; Bandit has no changed Python input. This fixes internal reads, so user/API documentation is unaffected.
Review opened against dev: https://github.com/rmusser01/tldw_server/pull/3815. Implementation commit 8e1b42599a9af32d9c79f13256e7bb8a90b56ab9.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
The on-device sidebar reads previews independently per page and retries only failed pages. A single compound-index key seek finds the latest timestamp without loading a second copy of the message body. The legacy server-only drawer skips local reads even with a warm cache. Native IndexedDB, mounted components and loader controls verified the original audit and remaining repair.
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
