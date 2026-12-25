---
id: TASK-15736
title: Keep Persona state edits and replies with the selected profile
status: Done
labels:
- webui
- persona
- data-integrity
references:
- TASK-15723.102
- https://github.com/rmusser01/tldw_server/pull/3732
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
High-priority follow-up to TASK-15723.102 from audit PR #3732. On dev 0cb8fe10f7 a PUT response resets later edits and marks them saved, and a late GET for A can replace the selected B documents. Keep the acknowledged baseline distinct from edits and scope documents, history, busy flags, notices and errors to the selected persona and operation.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Edits to soul.md, identity.md or heartbeat.md after a PUT begins survive its acknowledgement, remain dirty and are sent by the next Save. Clean fields follow the acknowledged server response.
- [x] #2 A → B and A → B → A out-of-order document or history loads leave the selected persona and newest request in control, including errors and loading state.
- [x] #3 Restore and archive updates, history refreshes and notifications apply only to their selected persona. Existing load, restore, archive and discard prompts still work, including cancelled discards.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. This repair keeps the existing per-persona state and history REST contracts and the existing navigation/discard policy. ADR-045 and ADR-046 govern separate Live session handoff/runtime work. The two historical deferred hook cases failed on freshly fetched origin/dev. None of 97 open PRs changes the state hook.
The full file lists of 97 open PRs included 14 PRs over 100 files and no implementation of the historical finding. PRs #2869 and #3269 also edit sidepanel-persona.tsx, but their state editor controls match dev and their hooks apply an unguarded save response. Package-route tests use controlled authenticated-API and WebSocket fixtures.
Implementation and verification are available in PR https://github.com/rmusser01/tldw_server/pull/3749 against dev.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
The /persona state editor now accepts each acknowledged field from the server while preserving any text typed into that field after the request began. The next Save sends those edits. Changing or reopening a persona clears its previous documents, history and busy state, retires pending requests and ignores late replies, errors and notifications. The editor permits one state mutation at a time for the selected profile while its text fields remain editable. A history read that overlaps a successful write refreshes in either completion order. Existing reload, restore, archive and navigation discard confirmations remain effective.

Before the fix, ten deferred hook cases and the actual session editor control reproduced lost text or stale persona state on dev 0cb8fe10f7. Four additional red cases guided request cancellation, overlapping mutation and history handling. The final WebUI run passed 198 tests across nine Persona route and hook suites, including 14 permanent state-ownership cases and the enhanced full-route save/retype/save regression. The shared-package runner passed its 16 hook and router-blocker tests. A separate route control exercised the fallback persona selected from the catalog. Scoped TypeScript, ESLint, the new test formatting check and git diff --check passed. Combining restore and archive removed one existing raw-endpoint lint suppression. The changed application source is TypeScript; scoped Bandit reported zero Python lines.

The existing HTTP, per-persona persistence and discard contracts remain in place. This local client behavior requires no new ADR. The historical audit evidence is in [PR #3732](https://github.com/rmusser01/tldw_server/pull/3732) under TASK-15723.102.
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
