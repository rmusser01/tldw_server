---
id: TASK-15939
title: Isolate ACP session history and transcripts by verified owner
status: Done
labels:
- webui
- acp
- privacy
references:
- https://github.com/rmusser01/tldw_server/pull/3799
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
A mounted synthetic ACP selector on dev 99bb66c1ae still shows the earlier account’s session after normal logout and an empty second account list. The current singleton restores and persists one browser-wide session map including 50 recent transcript updates. Address TASK-15723.304 (#3732) without exposing the unowned legacy key to a signed-in user.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Switch or log out between accounts and servers using colliding session IDs. Only the current owner can see sessions, selection and transcript, immediately and after reload.
- [x] #2 A retired list, detail or WebSocket callback cannot mutate another owner or a later visit to its original owner. Previously owned local sessions survive an empty server list.
- [x] #3 Ignore unowned legacy data; retain the existing 50-update limit, TTL and sensitive/transient redaction. Verified owner storage contains no raw credential. Exercise mounted components and local synthetic fixtures.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Plan: reproduce on receiving dev, bind the existing session store and asynchronous views to verified account/server ownership, then verify account and offline lifecycle, compatibility and backlog checks. ADR assessment: use the existing verified chat ownership and secure browser persistence convention. No additional cross-service contract or ADR is required.
Reproduced on dev 99bb66c1ae using the real logout and Zustand selector. The old account label survived an empty response for the next user. Mounted red tests also showed a stale transcript and a same-ID replacement after returning to the first account. The new tests use the public playground and real ACP transcript rendering, real authority resolution, and controlled session and identity transports.
Verified 336 passing Vitest checks across 26 suites with Vitest 4.0.18 and jsdom 28.1.0. Tests cover rejected identity and successful retry, manual JWT/profile mismatch, hosted and Quickstart cookie principals, effective single-user keys, two servers and accounts, late REST and socket results across a return visit, empty/offline list recovery, the last 50 updates, selection, 24-hour expiry, and transient-field redaction. Scoped production and test TypeScript passed. ESLint reported the same three pre-existing warnings as dev. Bandit scanned the changed TypeScript directories and reported zero Python lines and no findings. Backlog task IDs and whitespace verified.
Chromium 145.0.7632.6 mounted the public playground with its real session list, transcript and browser localStorage. Two synthetic users selected the same backend ID, logged out, reloaded, changed server and returned to an empty session-list response. Only the verified original owner recovered its transcript. The initial signed-out state refuses restoration. A fully unavailable ACP service retains the existing health recovery screen. Old unowned cache contents are left untouched and are never attributed to a new login.
ADR assessment: Docs/ADR/016-acp-session-and-orchestration-persistence.md governs backend storage. This repair qualifies the browser cache by the existing verified connection identity and changes no server contract.
Submitted for review in https://github.com/rmusser01/tldw_server/pull/3799 against dev. Implementation commit 15b110a9d3.
PR #3799 was originally filed as TASK-15791. Renumbered to TASK-15939 during integration because dev already uses TASK-15791 for a separate merge-queue CI task.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Bound ACP session lists, local selections and transcripts to each verified visit and rejected writes from retired visits. Existing server sessions can hydrate normally. The browser preserves the owner’s eligible local sessions on reload and ignores the old unowned cache.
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
