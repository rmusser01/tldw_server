---
id: TASK-15904
title: Explain Chat request setting changes in recovery messages
status: Done
labels:
- frontend
- accessibility
- chat
references:
- https://github.com/rmusser01/tldw_server/issues/3132
- Docs/Design/2026-10-02-notes-chat-ux-review.md
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Implement the request_config_scope_changed presentation slice of GitHub #3132 (Q14). Reuse the same translated explanation in Chat reply recovery and send-preflight notifications in both clients.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Explain a recognized account or server change and how to resume in both Chat error presenters.
- [x] #2 Keep the machine code in recovery Details and preserve the transport classifier and existing action-specific guidance.
- [x] #3 Cover the structured, wrapped and legacy error forms plus unrelated failures with focused tests.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Plan: Verify missing copy in the two existing Chat presenters, add a shared translation helper, and check that current transport fencing and recovery choices stay intact. ADR required: no. This applies existing request classification to presentation and changes no API, authority, or persistence rules.
Verified on remote dev at 13f7874214. All 737 focused Vitest tests passed, including WebUI and side panel send coverage, native recovery, scope fencing, the reply preview, and the technical details reveal. Scoped ESLint, WebUI typecheck, locale generator parity, and diff checks passed. The shared UI typecheck exactly matched the six existing test diagnostics on clean dev. Scoped Bandit completed with zero Python files. Review confirmed that HTTP 413 retains size guidance, unrelated HTTP errors retain their existing recovery, and the new wording applies to drafts and saved chats.
Combined review PR: https://github.com/rmusser01/tldw_server/pull/3994
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Shared the connection-change summary and recovery instruction across Chat and send-preflight notifications. Technical details retains the diagnostic code, and ordinary message actions use the recovery copy.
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
